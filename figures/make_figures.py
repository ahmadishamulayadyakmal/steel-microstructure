"""Springer-style figures for steel-microstructure, drawn from committed results only.

Inputs: outputs/run1 (stratified) and outputs/run_grouped: summary.json, history.csv,
test_predictions.csv. Class counts are the UHCSDB table printed in README.md (the images
are not in the repo). Every plotted number is asserted against the README / summary.json.
Run from the repo root:  python figures/make_figures.py
Output: figures/png/*.png (600 dpi) and figures/pdf/*.pdf (vector).
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from style import DOUBLE, OI, SINGLE, new_fig, save  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ORDER = ["spheroidite", "carbide network", "pearlite", "pearlite + spheroidite",
         "widmanstätten", "pearlite + widmanstätten", "martensite / bainite"]
NICE = ["Spheroidite", "Carbide network", "Pearlite", "Pearlite + spheroidite",
        "Widmanstätten", "Pearlite + Widmanstätten", "Martensite / bainite"]


def near(a, b, tol):
    assert abs(a - b) <= tol, (a, b)


def load(run):
    d = pd.read_csv(os.path.join(ROOT, "outputs", run, "test_predictions.csv"))
    s = json.load(open(os.path.join(ROOT, "outputs", run, "summary.json")))
    h = pd.read_csv(os.path.join(ROOT, "outputs", run, "history.csv"))
    near(accuracy_score(d.label, d.pred_label), s["test_accuracy"], 1e-9)
    near(f1_score(d.label, d.pred_label, average="macro"), s["test_macro_f1"], 1e-9)
    assert len(d) == s["n_test"]
    return d, s, h


ds, ss, hs = load("run1")
dg, sg, hg = load("run_grouped")
assert len(ds) == 145 and len(dg) == 108
near(ss["test_accuracy"], 0.834, 0.0006); near(ss["test_macro_f1"], 0.769, 0.0006)
near(sg["test_accuracy"], 0.870, 0.0006); near(sg["test_macro_f1"], 0.630, 0.0006)


def cm_fig(d, name, width_mm_h):
    cm = confusion_matrix(d.label, d.pred_label, labels=ORDER)
    assert cm.sum() == len(d)
    rows = cm.sum(1, keepdims=True)
    frac = np.divide(cm, rows, out=np.zeros(cm.shape), where=rows > 0)
    fig, ax = new_fig(DOUBLE, width_mm_h)
    im = ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
    for i in range(7):
        for j in range(7):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if frac[i, j] > 0.5 else "black")
    ax.set_xticks(range(7)); ax.set_xticklabels(NICE, rotation=30, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(7)); ax.set_yticklabels([f"{n} (n = {r})" for n, r in zip(NICE, rows[:, 0])])
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    for sp in ax.spines.values():
        sp.set_visible(True)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("Fraction of true class (–)".replace("–", "\u2013")); cb.outline.set_linewidth(0.5)
    save(fig, HERE, name)
    return cm


# ---- fig01 / fig02: confusion matrices -------------------------------------
cm_s = cm_fig(ds, "fig01_confusion_stratified", 85)
cm_g = cm_fig(dg, "fig02_confusion_grouped", 85)
assert cm_s.sum() - np.trace(cm_s) == 24  # README: 24 test errors, 7 of them sph<->widm

# ---- fig03: per-class F1, stratified vs grouped --------------------------------
readme_f1 = [0.86, 0.93, 0.89, 0.76, 0.64, 0.50, 0.80]
_, _, f_s, sup_s = precision_recall_fscore_support(ds.label, ds.pred_label, labels=ORDER, zero_division=0)
_, _, f_g, sup_g = precision_recall_fscore_support(dg.label, dg.pred_label, labels=ORDER, zero_division=0)
for a, b in zip(f_s, readme_f1):
    near(a, b, 0.0051)
near(f_g[4], 0.40, 0.0051)  # README: Widmanstatten falls 0.64 -> 0.40
fig, ax = new_fig(DOUBLE, 58)
x = np.arange(7); w = 0.38
ax.bar(x - w / 2, f_s, w, color=OI["blue"], label=f"Stratified split (n = {len(ds)})")
gvals = [f_g[i] if sup_g[i] > 0 else np.nan for i in range(7)]
ax.bar(x + w / 2, gvals, w, color=OI["orange"], label=f"Grouped split (n = {len(dg)})")
for i in range(7):
    ax.text(x[i] - w / 2, f_s[i] + 0.012, f"{f_s[i]:.2f}", ha="center", va="bottom", fontsize=6)
    if sup_g[i] > 0:
        ax.text(x[i] + w / 2, f_g[i] + 0.012, f"{f_g[i]:.2f}", ha="center", va="bottom", fontsize=6)
    else:
        ax.text(x[i] + w * 1.0, 0.02, "not in\ntest set", ha="right", va="bottom", fontsize=5.5, color=OI["grey"])
ax.set_xticks(x); ax.set_xticklabels([n.replace(" + ", "\n+ ").replace(" / ", " /\n") for n in NICE])
ax.set_ylabel("F1 score (\u2013)"); ax.set_ylim(0, 1.22); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
save(fig, HERE, "fig03_f1_per_class")

# ---- fig04: class counts (README table) ----------------------------------------
counts = [374, 212, 124, 107, 81, 27, 36]
assert sum(counts) == 961
fig, ax = new_fig(SINGLE, 52)
y = np.arange(7)
ax.barh(y, counts, color=OI["blue"], height=0.62)
for i, c in enumerate(counts):
    ax.text(c + 6, i, str(c), va="center")
ax.set_yticks(y); ax.set_yticklabels(NICE); ax.invert_yaxis()
ax.set_xlabel("Micrographs in UHCSDB (count)"); ax.set_xlim(0, 440)
save(fig, HERE, "fig04_class_counts")

# ---- fig05: validation macro-F1 per epoch --------------------------------------
near(hs.val_macro_f1.max(), ss["best_val_macro_f1"], 1e-9)
near(hg.val_macro_f1.max(), sg["best_val_macro_f1"], 1e-9)
fig, ax = new_fig(SINGLE, 50)
ax.plot(hs.epoch, hs.val_macro_f1, color=OI["blue"], marker="o", ms=2.2, label=f"Stratified (val n = {ss['n_val']})")
ax.plot(hg.epoch, hg.val_macro_f1, color=OI["orange"], marker="s", ms=2.2, label=f"Grouped (val n = {sg['n_val']})")
ax.set_xlabel("Training epoch"); ax.set_ylabel("Validation macro-F1 (\u2013)")
ax.set_xticks(range(1, 13)); ax.set_ylim(0.4, 1.0)
ax.legend(loc="lower right")
save(fig, HERE, "fig05_validation_curve")

# ---- fig06: headline metrics, both protocols ------------------------------------
fig, ax = new_fig(SINGLE, 50)
m = [("Accuracy", ss["test_accuracy"], sg["test_accuracy"]), ("Macro-F1", ss["test_macro_f1"], sg["test_macro_f1"])]
for i, (_, a, b) in enumerate(m):
    ax.bar(i - 0.19, a, 0.36, color=OI["blue"], label=f"Stratified (n = {ss['n_test']})" if i == 0 else None)
    ax.bar(i + 0.19, b, 0.36, color=OI["orange"], label=f"Grouped (n = {sg['n_test']})" if i == 0 else None)
    ax.text(i - 0.19, a + 0.012, f"{a:.3f}", ha="center", va="bottom")
    ax.text(i + 0.19, b + 0.012, f"{b:.3f}", ha="center", va="bottom")
ax.set_xticks([0, 1]); ax.set_xticklabels([k for k, _, _ in m])
ax.set_ylabel("Test score (\u2013)"); ax.set_ylim(0, 1.2); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.legend(loc="upper center", ncol=2, columnspacing=0.8, handlelength=1.2, bbox_to_anchor=(0.5, 1.03))
save(fig, HERE, "fig06_headline_metrics")
print("ok", [round(v, 3) for v in f_g])
