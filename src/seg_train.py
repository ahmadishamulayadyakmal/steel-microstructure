"""U-Net segmentation on the Zenodo UHCS masks (official train/val/test folders).

Stage 1 (compare): one seed per encoder, trained on train, scored on val only.
Stage 2 (final):   best encoder by val mIoU, seeds 0,1,2, best epoch chosen on val,
                   test set scored once per seed. Majority-class baseline on test.

mIoU = mean over classes of TP/(TP+FP+FN), counts summed over the whole split.
Config via environment variables (the Colab CLI kernel has no usable argv):
  UHCS_DATA (default /content/uhcs/data/UHCS), UHCS_OUT (default /content/out),
  UHCS_CKPT (default /content/ckpt), UHCS_ENCODERS (default resnet34,efficientnet-b0,resnet50),
  UHCS_EPOCHS (default 40), UHCS_SEEDS (default 0,1,2)
"""
from __future__ import annotations

import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

DATA = os.environ.get("UHCS_DATA", "/content/uhcs/data/UHCS")
OUT = os.environ.get("UHCS_OUT", "/content/out")
CKPT = os.environ.get("UHCS_CKPT", "/content/ckpt")
ENCODERS = os.environ.get("UHCS_ENCODERS", "resnet34,efficientnet-b0,resnet50").split(",")
EPOCHS = int(os.environ.get("UHCS_EPOCHS", "40"))
SEEDS = [int(s) for s in os.environ.get("UHCS_SEEDS", "0,1,2").split(",")]
NC = 7  # mask values 0..6 (meaning not documented in the record)
CROP, BS, LR = 384, 8, 3e-4
MIN_TEST_IMAGES = 10  # a class in fewer test images is reported as not estimable
dev = "cuda"
os.makedirs(OUT, exist_ok=True)
os.makedirs(CKPT, exist_ok=True)


def load_split(split):
    ips = sorted(glob.glob(f"{DATA}/{split}/images/*"))
    X, Y, names = [], [], []
    for p in ips:
        stem = os.path.splitext(os.path.basename(p))[0]
        mp = glob.glob(f"{DATA}/{split}/masks/{stem}.*")
        assert len(mp) == 1, stem
        X.append(np.array(Image.open(p).convert("RGB")))
        Y.append(np.array(Image.open(mp[0])))
        assert X[-1].shape[:2] == Y[-1].shape
        names.append(stem)
    return np.stack(X), np.stack(Y), names


MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def to_t(x):  # uint8 NHWC -> normalised NCHW float on GPU
    t = torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).float() / 255.0
    return (t - MEAN) / STD


def batch_aug(X, Y, idx, rng):
    xs, ys = [], []
    H, W = X.shape[1:3]
    for i in idx:
        y0, x0 = rng.integers(0, H - CROP + 1), rng.integers(0, W - CROP + 1)
        x, y = X[i, y0:y0 + CROP, x0:x0 + CROP], Y[i, y0:y0 + CROP, x0:x0 + CROP]
        k = rng.integers(0, 4)
        x, y = np.rot90(x, k), np.rot90(y, k)
        if rng.random() < 0.5:
            x, y = x[:, ::-1], y[:, ::-1]
        xs.append(np.ascontiguousarray(x))
        ys.append(np.ascontiguousarray(y))
    xt = to_t(np.stack(xs))
    a = torch.from_numpy(rng.uniform(0.8, 1.2, (len(idx), 1, 1, 1))).float().to(dev)  # contrast
    b = torch.from_numpy(rng.uniform(-0.2, 0.2, (len(idx), 1, 1, 1))).float().to(dev)  # brightness
    xt = xt * a + b
    yt = torch.from_numpy(np.stack(ys)).long().to(dev)
    return xt, yt


@torch.no_grad()
def predict_conf(model, X, Y):
    """Confusion matrix (rows=true, cols=pred) summed over all images; full-image inference."""
    model.eval()
    conf = np.zeros((NC, NC), dtype=np.int64)
    H, W = X.shape[1:3]
    ph, pw = (-H) % 32, (-W) % 32
    for i in range(0, len(X), 4):
        xb = to_t(X[i:i + 4])
        xb = F.pad(xb, (0, pw, 0, ph), mode="reflect")
        with torch.autocast("cuda", dtype=torch.float16):
            lo = model(xb)
            lo = lo + model(torch.flip(xb, dims=[3])).flip(3)  # flip TTA
        pred = lo[:, :, :H, :W].argmax(1).cpu().numpy()
        t = Y[i:i + 4]
        conf += np.bincount((t * NC + pred).ravel(), minlength=NC * NC).reshape(NC, NC)
    return conf


def iou_from_conf(conf):
    tp = np.diag(conf).astype(float)
    den = conf.sum(0) + conf.sum(1) - np.diag(conf)
    return np.where(den > 0, tp / np.maximum(den, 1), np.nan)


def build(enc):
    import segmentation_models_pytorch as smp
    return smp.Unet(enc, encoder_weights="imagenet", in_channels=3, classes=NC).to(dev)


def train_run(enc, seed, Xtr, Ytr, Xva, Yva, tag):
    import segmentation_models_pytorch as smp
    done = f"{OUT}/{tag}_val.json"
    if os.path.exists(done):
        return json.load(open(done))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build(enc)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    steps = EPOCHS * (len(Xtr) // BS)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1)
    scaler = torch.cuda.amp.GradScaler()
    dice = smp.losses.DiceLoss("multiclass")
    ep0, best, hist = 0, (-1.0, -1), []
    last = f"{CKPT}/{tag}_last.pt"
    if os.path.exists(last):
        s = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(s["m"]); opt.load_state_dict(s["o"]); sched.load_state_dict(s["s"])
        ep0, best, hist = s["ep"], tuple(s["best"]), s["hist"]
        rng = np.random.default_rng(seed * 1000 + ep0)
        print("resumed", tag, "at epoch", ep0, flush=True)
    for ep in range(ep0, EPOCHS):
        model.train()
        perm = rng.permutation(len(Xtr))
        tl = 0.0
        t0 = time.time()
        for j in range(len(Xtr) // BS):
            xb, yb = batch_aug(Xtr, Ytr, perm[j * BS:(j + 1) * BS], rng)
            with torch.autocast("cuda", dtype=torch.float16):
                lo = model(xb)
                loss = F.cross_entropy(lo, yb) + dice(lo, yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item()
        conf = predict_conf(model, Xva, Yva)
        iou = iou_from_conf(conf)
        miou = float(np.nanmean(iou))
        hist.append({"epoch": ep + 1, "train_loss": tl / (len(Xtr) // BS), "val_miou": miou})
        if miou > best[0]:
            best = (miou, ep + 1)
            torch.save(model.state_dict(), f"{CKPT}/{tag}_best.pt")
        torch.save({"m": model.state_dict(), "o": opt.state_dict(), "s": sched.state_dict(),
                    "ep": ep + 1, "best": list(best), "hist": hist}, last)
        print(f"{tag} ep{ep+1} loss {hist[-1]['train_loss']:.3f} val_mIoU {miou:.4f} ({time.time()-t0:.0f}s)", flush=True)
    res = {"encoder": enc, "seed": seed, "best_val_miou": best[0], "best_epoch": best[1], "epochs": EPOCHS, "history": hist}
    json.dump(res, open(done, "w"), indent=1)
    return res


def main():
    Xtr, Ytr, _ = load_split("train")
    Xva, Yva, _ = load_split("val")
    Xte, Yte, nte = load_split("test")
    print("loaded", Xtr.shape, Xva.shape, Xte.shape, flush=True)
    # Stage 1: encoder comparison on val (seed 0)
    cmp_res = {}
    for enc in ENCODERS:
        cmp_res[enc] = train_run(enc, 0, Xtr, Ytr, Xva, Yva, f"cmp_{enc}")
    json.dump({e: {k: v for k, v in r.items() if k != "history"} for e, r in cmp_res.items()},
              open(f"{OUT}/encoder_comparison_val.json", "w"), indent=1)
    best_enc = max(cmp_res, key=lambda e: cmp_res[e]["best_val_miou"])
    print("best encoder on val:", best_enc, flush=True)
    # Stage 2: 3 seeds, test once each
    rows = []
    for seed in SEEDS:
        tag = f"final_{best_enc}_s{seed}"
        r = train_run(best_enc, seed, Xtr, Ytr, Xva, Yva, tag)
        model = build(best_enc)
        model.load_state_dict(torch.load(f"{CKPT}/{tag}_best.pt", map_location=dev))
        conf = predict_conf(model, Xte, Yte)
        iou = iou_from_conf(conf)
        np.save(f"{OUT}/{tag}_test_confusion.npy", conf)
        rows.append({"seed": seed, "encoder": best_enc, "best_epoch": r["best_epoch"],
                     "val_miou": r["best_val_miou"], "test_miou_all7": float(np.nanmean(iou)),
                     **{f"iou_c{c}": float(iou[c]) for c in range(NC)}})
        print("TEST", rows[-1], flush=True)
    # Baseline: predict class 0 (majority class in train) for every pixel
    ytr_counts = np.bincount(Ytr.ravel(), minlength=NC)
    maj = int(ytr_counts.argmax())
    conf = np.zeros((NC, NC), dtype=np.int64)
    conf[:, maj] = np.bincount(Yte.ravel(), minlength=NC)
    biou = iou_from_conf(conf)
    n_img = {c: int(sum((y == c).any() for y in Yte)) for c in range(NC)}
    est = [c for c in range(NC) if n_img[c] >= MIN_TEST_IMAGES]
    for r in rows:
        r["test_miou_estimable"] = float(np.mean([r[f"iou_c{c}"] for c in est]))
    summ = {
        "encoder": best_enc, "epochs": EPOCHS, "seeds": SEEDS, "n_test_images": len(Xte),
        "majority_class": maj, "baseline_iou": [float(v) for v in biou],
        "baseline_miou_all7": float(np.nanmean(biou)),
        "baseline_miou_estimable": float(np.mean([biou[c] for c in est])),
        "test_images_containing_class": n_img, "estimable_classes": est,
        "not_estimable_classes": [c for c in range(NC) if c not in est],
    }
    for key in ["test_miou_all7", "test_miou_estimable"] + [f"iou_c{c}" for c in range(NC)]:
        v = np.array([r[key] for r in rows])
        summ[key] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else None}
    json.dump(summ, open(f"{OUT}/test_summary.json", "w"), indent=1)
    import csv
    with open(f"{OUT}/test_per_seed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    open(f"{OUT}/ALL_DONE", "w").write("ok")
    print(json.dumps(summ, indent=1), flush=True)


if __name__ == "__main__":
    main()
