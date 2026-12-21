"""Recompute the segmentation test numbers from the saved confusion matrices.

    python src/seg_verify.py

Reads results/segmentation/final_*_test_confusion.npy (rows = true value,
cols = predicted value, pixels summed over the 112 test images) and checks them
against test_per_seed.csv and test_summary.json.
"""
import csv
import glob
import json

import numpy as np

R = "results/segmentation"
rows = {int(r["seed"]): r for r in csv.DictReader(open(f"{R}/test_per_seed.csv"))}
summ = json.load(open(f"{R}/test_summary.json"))
stats = json.load(open(f"{R}/mask_stats.json"))
mious, ious = [], []
for p in sorted(glob.glob(f"{R}/final_*_test_confusion.npy")):
    seed = int(p.split("_s")[-1].split("_")[0])
    c = np.load(p)
    tp = np.diag(c).astype(float)
    iou = tp / (c.sum(0) + c.sum(1) - tp)
    assert c.sum() == sum(stats["test"]["pixel_counts"].values())
    assert abs(iou.mean() - float(rows[seed]["test_miou_all7"])) < 1e-9
    mious.append(iou.mean())
    print(f"seed {seed}: mIoU {iou.mean():.4f}", " ".join(f"c{k}={v:.3f}" for k, v in enumerate(iou)))
    for k in range(len(iou)):
        assert abs(iou[k] - float(rows[seed][f"iou_c{k}"])) < 1e-9
    ious.append(iou)


def check(key, v):
    exp = summ[key]
    assert abs(v.mean() - exp["mean"]) < 1e-9, key
    assert abs(v.std(ddof=1) - exp["std"]) < 1e-9, key  # sample std, ddof=1


I = np.array(ious)  # seeds x classes
est = summ["estimable_classes"]
check("test_miou_all7", I.mean(1))
check("test_miou_estimable", I[:, est].mean(1))
for k in range(I.shape[1]):
    check(f"iou_c{k}", I[:, k])

# Majority baseline: every test pixel predicted as the majority value
true_px = np.array([stats["test"]["pixel_counts"][str(k)] for k in range(I.shape[1])], dtype=float)
maj = summ["majority_class"]
b = np.zeros(len(true_px))
b[maj] = true_px[maj] / true_px.sum()  # TP / (TP + FP); FN = 0 for the majority value
assert np.allclose(b, summ["baseline_iou"], atol=1e-12)
assert abs(b.mean() - summ["baseline_miou_all7"]) < 1e-12
assert abs(b[est].mean() - summ["baseline_miou_estimable"]) < 1e-12

# Not-estimable rule: a class in fewer than 10 test images
n_img = {int(k): v for k, v in stats["test"]["images_containing"].items()}
assert est == [k for k in sorted(n_img) if n_img[k] >= 10]

m = I.mean(1)
print(f"mIoU all7 {m.mean():.4f} +- {m.std(ddof=1):.4f}; estimable {I[:, est].mean(1).mean():.4f}; "
      f"baseline {b.mean():.4f} / {b[est].mean():.4f}")
print("per-class:", " ".join(f"c{k}={I[:, k].mean():.4f}+-{I[:, k].std(ddof=1):.4f}" for k in range(I.shape[1])))
print("all checks match test_summary.json, test_per_seed.csv and mask_stats.json")
