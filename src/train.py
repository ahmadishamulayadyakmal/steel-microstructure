"""Train the UHCSDB microstructure classifier (transfer learning).

Canonical training script for notebook 03. Trains a pretrained ResNet18
(timm) on 224x224 micrographs, with class-weighted loss for the imbalanced
7-class problem and flip/rotation augmentation (micrographs are
orientation-invariant, so these transforms are physically valid).

Usage (on the Colab T4 VM, from the repo root after uploading data/):
    python src/train.py --epochs 12 --out outputs/run1
    python src/train.py --epochs 12 --split grouped --out outputs/run_grouped

Checkpoints and history are flushed every epoch so a terminated session
loses at most one epoch (lesson from the P4 T4 termination). The best
checkpoint (by val macro-F1) is saved as best_model.pt, together with
history.csv and test predictions for notebook 04.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.load_data import CLASS_ORDER, grouped_split, load_labels, make_splits

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class MicrographDataset(Dataset):
    def __init__(self, df, image_dir, size=224, augment=False):
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.size = size
        self.augment = augment
        self.label_to_idx = {c: i for i, c in enumerate(CLASS_ORDER)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(self.image_dir / row["path"]).convert("RGB")
        img = img.resize((self.size, self.size), Image.BILINEAR)
        x = np.asarray(img, dtype=np.float32) / 255.0
        if self.augment:
            if random.random() < 0.5:
                x = np.flip(x, axis=1).copy()
            if random.random() < 0.5:
                x = np.flip(x, axis=0).copy()
            k = random.randint(0, 3)
            if k:
                x = np.rot90(x, k).copy()
        # ImageNet normalization (pretrained backbone expects it)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = (x - mean) / std
        x = torch.from_numpy(x.transpose(2, 0, 1))
        return x, self.label_to_idx[row["label"]]


def build_model(num_classes=7):
    import timm

    model = timm.create_model("resnet18", pretrained=True, num_classes=num_classes)
    return model


def evaluate(model, loader):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(DEVICE))
            preds.extend(logits.argmax(1).cpu().tolist())
            targets.extend(y.tolist())
    return {
        "accuracy": accuracy_score(targets, preds),
        "macro_f1": f1_score(targets, preds, average="macro", zero_division=0),
        "preds": preds,
        "targets": targets,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--split", choices=["stratified", "grouped"], default="stratified")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="outputs/run1")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load_labels(Path(args.data) / "microstructures.sqlite")
    if args.split == "stratified":
        df = make_splits(df, seed=args.seed)
        train_df = df[df["split"] == "train"]
        val_df = df[df["split"] == "val"]
        test_df = df[df["split"] == "test"]
    else:
        df = grouped_split(df, seed=args.seed)
        train_df = df[df["group_split"] == "train"]
        val_df = df[df["group_split"] == "train"].sample(
            frac=0.15, random_state=args.seed
        )
        test_df = df[df["group_split"] == "test"]
        train_df = train_df.drop(val_df.index)

    print(f"split={args.split} train={len(train_df)} val={len(val_df)} test={len(test_df)}")
    print(train_df["label"].value_counts().to_dict())

    image_dir = Path(args.data) / "micrographs"
    train_ds = MicrographDataset(train_df, image_dir, augment=True)
    val_ds = MicrographDataset(val_df, image_dir)
    test_ds = MicrographDataset(test_df, image_dir)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, num_workers=2)

    # Class-weighted loss: inverse-frequency weights on the training split.
    counts = train_df["label"].value_counts()
    weights = torch.tensor(
        [len(train_df) / (len(CLASS_ORDER) * counts[c]) for c in CLASS_ORDER],
        dtype=torch.float32,
    ).to(DEVICE)
    print("class weights:", {c: round(float(w), 2) for c, w in zip(CLASS_ORDER, weights)})

    model = build_model().to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history_path = out / "history.csv"
    best_f1, best_path = -1.0, out / "best_model.pt"
    with open(history_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["epoch", "train_loss", "val_accuracy", "val_macro_f1"]
        )
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            model.train()
            losses = []
            for x, y in train_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                optimizer.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            scheduler.step()
            val = evaluate(model, val_loader)
            row = {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "val_accuracy": val["accuracy"],
                "val_macro_f1": val["macro_f1"],
            }
            writer.writerow(row)
            f.flush()
            print(f"epoch {epoch}/{args.epochs} loss={row['train_loss']:.4f} "
                  f"val_acc={row['val_accuracy']:.3f} val_macroF1={row['val_macro_f1']:.3f}",
                  flush=True)
            if val["macro_f1"] > best_f1:
                best_f1 = val["macro_f1"]
                torch.save(
                    {"state_dict": model.state_dict(), "epoch": epoch,
                     "val_macro_f1": best_f1, "args": vars(args)},
                    best_path,
                )
                print(f"  new best (macro-F1 {best_f1:.3f}) -> {best_path}", flush=True)

    # Final test evaluation with the best checkpoint.
    ckpt = torch.load(best_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    test = evaluate(model, test_loader)
    print(f"TEST (best epoch {ckpt['epoch']}): accuracy={test['accuracy']:.3f} "
          f"macro-F1={test['macro_f1']:.3f}")

    test_df = test_df.reset_index(drop=True)
    test_df["pred_idx"] = test["preds"]
    test_df["pred_label"] = test_df["pred_idx"].map(lambda i: CLASS_ORDER[i])
    test_df["correct"] = test_df["pred_label"] == test_df["label"]
    test_df[["micrograph_id", "path", "label", "pred_label", "correct"]].to_csv(
        out / "test_predictions.csv", index=False
    )
    with open(out / "summary.json", "w") as f:
        json.dump(
            {
                "split": args.split,
                "epochs": args.epochs,
                "best_epoch": ckpt["epoch"],
                "best_val_macro_f1": best_f1,
                "test_accuracy": test["accuracy"],
                "test_macro_f1": test["macro_f1"],
                "n_train": len(train_df),
                "n_val": len(val_df),
                "n_test": len(test_df),
            },
            f,
            indent=2,
        )
    print(f"wrote {out / 'test_predictions.csv'} and {out / 'summary.json'}")


if __name__ == "__main__":
    main()
