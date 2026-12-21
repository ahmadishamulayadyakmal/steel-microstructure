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
mious = []
for p in sorted(glob.glob(f"{R}/final_*_test_confusion.npy")):
    seed = int(p.split("_s")[-1].split("_")[0])
    c = np.load(p)
    tp = np.diag(c).astype(float)
    iou = tp / (c.sum(0) + c.sum(1) - tp)
    assert c.sum() == sum(stats["test"]["pixel_counts"].values())
    assert abs(iou.mean() - float(rows[seed]["test_miou_all7"])) < 1e-9
    mious.append(iou.mean())
    print(f"seed {seed}: mIoU {iou.mean():.4f}", " ".join(f"c{k}={v:.3f}" for k, v in enumerate(iou)))
m = np.array(mious)
assert abs(m.mean() - summ["test_miou_all7"]["mean"]) < 1e-9
print(f"mean {m.mean():.4f} std {m.std(ddof=1):.4f}  (matches test_summary.json)")
