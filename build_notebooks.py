"""Build notebooks 01-04 for steel-microstructure (UHCSDB).

Run:  python build_notebooks.py
Writes: notebooks/01_eda.ipynb, 02_baseline.ipynb,
        03_cnn_transfer_learning.ipynb, 04_honest_evaluation.ipynb
"""

import nbformat as nbf

NB_DIR = "notebooks"


def nb(cells):
    notebook = nbf.v4.new_notebook()
    notebook.cells = cells
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    return notebook


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


# ---------------------------------------------------------------- NB01: EDA
nb01 = nb([
    md("""# 01 — Exploratory data analysis: UHCSDB microstructures

**Case:** identify the type of steel microstructure from an SEM image.
**Data:** UHCSDB (Ultrahigh Carbon Steel Micrograph DataBase), NIST Materials
Data Repository, handle 11256/940 — 961 SEM micrographs of a single commercial
ultrahigh-carbon steel under varied heat treatments. License CC BY 3.0 US.
Labels live in `microstructures.sqlite`, not in the filenames.

This notebook checks the data end to end: class balance, image format,
detector/magnification mix, annealing-metadata coverage, and the split design
used by every later notebook."""),
    code("""import sys
sys.path.insert(0, '..')

import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.load_data import CLASS_ORDER, load_labels

DATA = Path('../data')
labels = load_labels(DATA / 'microstructures.sqlite')
print(f'{len(labels)} micrographs')
labels.head()"""),
    code("""# Class distribution — the 7 primary microconstituents
counts = labels['label'].value_counts().reindex(CLASS_ORDER)
print(counts.to_string())
print(f'\\nImbalance ratio (largest / smallest class): {counts.max() / counts.min():.1f}x')

fig, ax = plt.subplots(figsize=(8, 4))
colors = ['#1f4e79', '#2e75b6', '#5b9bd5', '#70ad47', '#ffc000', '#ed7d31', '#a5a5a5']
ax.bar(counts.index, counts.values, color=colors)
ax.set_ylabel('Images')
ax.set_title('UHCSDB class distribution (n = 961)')
for i, v in enumerate(counts.values):
    ax.text(i, v + 8, str(v), ha='center', fontsize=10)
plt.xticks(rotation=25, ha='right')
plt.tight_layout()
plt.show()"""),
    code("""# Image format: all files readable? sizes? modes?
from collections import Counter
sizes, modes = Counter(), Counter()
for p in sorted((DATA / 'micrographs').glob('*')):
    with Image.open(p) as im:
        sizes[im.size] += 1
        modes[im.mode] += 1
print('sizes:', dict(sizes))
print('modes:', dict(modes), ' (L = grayscale, P = paletted grayscale)')
print('files on disk:', len(list((DATA / 'micrographs').glob('*'))))"""),
    code("""# One example per class
fig, axes = plt.subplots(1, 7, figsize=(14, 3))
for ax, cls in zip(axes, CLASS_ORDER):
    row = labels[labels['label'] == cls].iloc[0]
    with Image.open(DATA / 'micrographs' / row['path']) as im:
        ax.imshow(im, cmap='gray')
    ax.set_title(cls, fontsize=9)
    ax.axis('off')
fig.suptitle('One micrograph per class (first image of each class)', fontsize=12)
plt.tight_layout()
plt.show()"""),
    code("""# Detector and magnification mix
print('detector:'); print(labels['detector'].value_counts(dropna=False).to_string())
print('\\nmagnification (top 10 raw values — the field is free text):')
print(labels['magnification'].value_counts(dropna=False).head(10).to_string())"""),
    code("""# Annealing-metadata coverage: which images have a heat-treatment schedule?
print('images with a sample_key:', labels['sample_key'].notna().sum(), 'of', len(labels))
print('images with temperature AND time:', labels['has_annealing'].sum())
print('\\nby class:')
print(labels.groupby('label')['has_annealing'].agg(['sum', 'count']).to_string())
print('\\nanneal temperature range (C):',
      labels['anneal_temperature'].min(), '-', labels['anneal_temperature'].max())
print('quench media:', labels['cool_method'].value_counts(dropna=False).head(8).to_dict())"""),
    md("""## Split design

- **Main split (stratified, seed 42):** 70% train / 15% val / 15% test, stratified
  by class so the small classes keep test rows. This is the headline split.
- **Honest check (grouped, seed 42):** whole *samples* (annealing conditions)
  held out as the test set. Images from one sample share a heat treatment, so a
  random split leaks processing information; the grouped split is the stricter
  test and is reported alongside the headline in notebook 04."""),
    code("""from src.load_data import grouped_split, make_splits

split_df = make_splits(labels, seed=42)
grouped_df = grouped_split(labels, seed=42)
print('stratified split counts:')
print(pd.crosstab(split_df['label'], split_df['split']).reindex(CLASS_ORDER).to_string())
print('\\ngrouped split counts (test = held-out samples):')
print(pd.crosstab(grouped_df['label'], grouped_df['group_split']).reindex(CLASS_ORDER).to_string())
print('\\ngrouped test samples:', grouped_df[grouped_df['group_split'] == 'test']['sample_key'].nunique(),
      'of', grouped_df['sample_key'].nunique(), 'samples')"""),
])

# ------------------------------------------------------------- NB02: baseline
nb02 = nb([
    md("""# 02 — Baseline: classical features + linear model

Before any deep learning, establish the floor: downsampled grayscale pixels
(64×64) with a multinomial logistic regression and a random forest, plus the
majority-class floor. If the CNN in notebook 03 cannot beat this clearly, the
extra complexity is not justified."""),
    code("""import sys
sys.path.insert(0, '..')

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.preprocessing import StandardScaler

from src.load_data import CLASS_ORDER, load_labels, make_splits

DATA = Path('../data')
df = make_splits(load_labels(DATA / 'microstructures.sqlite'), seed=42)
print(df['split'].value_counts().to_dict())"""),
    code("""# Features: 64x64 grayscale pixels, flattened (4,096 features)
def features(sub, size=64):
    X = []
    for p in sub['path']:
        with Image.open(DATA / 'micrographs' / p) as im:
            im = im.convert('L').resize((size, size), Image.BILINEAR)
            X.append(np.asarray(im, dtype=np.float32).ravel() / 255.0)
    return np.stack(X)

train = df[df['split'] == 'train']
val = df[df['split'] == 'val']
X_train, y_train = features(train), train['label'].values
X_val, y_val = features(val), val['label'].values
print('X_train:', X_train.shape, 'X_val:', X_val.shape)"""),
    code("""# Floor 1: majority class (always predict spheroidite)
majority = train['label'].value_counts().idxmax()
pred_floor = np.full_like(y_val, majority)
print(f'majority-class floor: accuracy={accuracy_score(y_val, pred_floor):.3f}, '
      f'macro-F1={f1_score(y_val, pred_floor, average="macro"):.3f}')"""),
    code("""# Floor 2: logistic regression on pixels
scaler = StandardScaler()
lr = LogisticRegression(max_iter=1000, C=1.0)  # multinomial is the default for lbfgs in sklearn >= 1.5
lr.fit(scaler.fit_transform(X_train), y_train)
pred_lr = lr.predict(scaler.transform(X_val))
print(f'logistic regression: accuracy={accuracy_score(y_val, pred_lr):.3f}, '
      f'macro-F1={f1_score(y_val, pred_lr, average="macro"):.3f}')
print(classification_report(y_val, pred_lr, labels=CLASS_ORDER, zero_division=0))"""),
    code("""# Floor 3: random forest on pixels
rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_val)
print(f'random forest: accuracy={accuracy_score(y_val, pred_rf):.3f}, '
      f'macro-F1={f1_score(y_val, pred_rf, average="macro"):.3f}')
print(classification_report(y_val, pred_rf, labels=CLASS_ORDER, zero_division=0))"""),
    md("""## Baseline verdict

Record the best classical val macro-F1 here after running the cells above.
Notebook 03 (ResNet18 transfer learning) must beat it by a clear margin to
justify the GPU run."""),
])

# ------------------------------------------------- NB03: CNN transfer learning
nb03 = nb([
    md("""# 03 — CNN transfer learning: pretrained ResNet18

**Model:** ResNet18 pretrained on ImageNet (`timm`), fine-tuned end to end on
224×224 micrographs. **Loss:** cross-entropy with inverse-frequency class
weights (spheroidite has 374 images, pearlite+widmanstätten only 27).
**Augmentation:** horizontal/vertical flips and 90° rotations — micrographs
are orientation-invariant, so these are physically valid. **Schedule:**
AdamW (lr 1e-3) + cosine annealing, 12 epochs, batch 32.

The canonical run is on a Colab T4. The training loop flushes `history.csv`
and the best checkpoint after every epoch, so a terminated session loses at
most one epoch."""),
    code("""import sys
sys.path.insert(0, '..')

try:
    import timm
except ImportError:
    %pip install -q timm
    import timm

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from src.load_data import CLASS_ORDER, load_labels, make_splits
from src.train import MicrographDataset, build_model, evaluate

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', DEVICE, '| torch:', torch.__version__)
if DEVICE == 'cuda':
    print('GPU:', torch.cuda.get_device_name(0))"""),
    code("""SEED = 42
torch.manual_seed(SEED); random.seed(SEED); np.random.seed(SEED)

DATA = Path('../data')
OUT = Path('../outputs/run1'); OUT.mkdir(parents=True, exist_ok=True)
df = make_splits(load_labels(DATA / 'microstructures.sqlite'), seed=SEED)
train_df = df[df['split'] == 'train']
val_df = df[df['split'] == 'val']
test_df = df[df['split'] == 'test']
print(f'train={len(train_df)} val={len(val_df)} test={len(test_df)}')

train_ds = MicrographDataset(train_df, DATA / 'micrographs', augment=True)
val_ds = MicrographDataset(val_df, DATA / 'micrographs')
test_ds = MicrographDataset(test_df, DATA / 'micrographs')
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=2)
val_loader = DataLoader(val_ds, batch_size=32, num_workers=2)
test_loader = DataLoader(test_ds, batch_size=32, num_workers=2)"""),
    code("""# Class-weighted loss (inverse frequency on the training split)
counts = train_df['label'].value_counts()
weights = torch.tensor([len(train_df) / (len(CLASS_ORDER) * counts[c])
                        for c in CLASS_ORDER], dtype=torch.float32).to(DEVICE)
print({c: round(float(w), 2) for c, w in zip(CLASS_ORDER, weights)})

model = build_model().to(DEVICE)
criterion = nn.CrossEntropyLoss(weight=weights)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
EPOCHS = 12
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)"""),
    code("""# Training loop — history.csv and best checkpoint flushed every epoch
import csv
history_path = OUT / 'history.csv'
best_f1, best_path = -1.0, OUT / 'best_model.pt'
with open(history_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['epoch', 'train_loss', 'val_accuracy', 'val_macro_f1'])
    writer.writeheader()
    for epoch in range(1, EPOCHS + 1):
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
        row = {'epoch': epoch, 'train_loss': float(np.mean(losses)),
               'val_accuracy': val['accuracy'], 'val_macro_f1': val['macro_f1']}
        writer.writerow(row); f.flush()
        print(f"epoch {epoch}/{EPOCHS} loss={row['train_loss']:.4f} "
              f"val_acc={row['val_accuracy']:.3f} val_macroF1={row['val_macro_f1']:.3f}", flush=True)
        if val['macro_f1'] > best_f1:
            best_f1 = val['macro_f1']
            torch.save({'state_dict': model.state_dict(), 'epoch': epoch,
                        'val_macro_f1': best_f1}, best_path)
            print(f'  new best (macro-F1 {best_f1:.3f}) -> {best_path}', flush=True)
print(f'best val macro-F1: {best_f1:.3f}')"""),
    code("""# Test evaluation with the best checkpoint
import json
ckpt = torch.load(best_path, map_location=DEVICE, weights_only=False)
model.load_state_dict(ckpt['state_dict'])
test = evaluate(model, test_loader)
print(f"TEST (best epoch {ckpt['epoch']}): accuracy={test['accuracy']:.3f} "
      f"macro-F1={test['macro_f1']:.3f}")

test_df = test_df.reset_index(drop=True)
test_df['pred_idx'] = test['preds']
test_df['pred_label'] = test_df['pred_idx'].map(lambda i: CLASS_ORDER[i])
test_df['correct'] = test_df['pred_label'] == test_df['label']
test_df[['micrograph_id', 'path', 'label', 'pred_label', 'correct']].to_csv(
    OUT / 'test_predictions.csv', index=False)
summary = {'split': 'stratified', 'epochs': EPOCHS, 'best_epoch': ckpt['epoch'],
           'best_val_macro_f1': best_f1, 'test_accuracy': test['accuracy'],
           'test_macro_f1': test['macro_f1'], 'n_train': len(train_df),
           'n_val': len(val_df), 'n_test': len(test_df)}
(OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
print(summary)"""),
    code("""# Learning curve
import matplotlib.pyplot as plt
import pandas as pd
hist = pd.read_csv(history_path)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(hist['epoch'], hist['val_macro_f1'], marker='o', label='val macro-F1')
ax.plot(hist['epoch'], hist['val_accuracy'], marker='s', label='val accuracy')
ax.set_xlabel('Epoch'); ax.set_ylabel('Score'); ax.set_title('ResNet18 — validation curve')
ax.set_xticks(hist['epoch']); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()"""),
])

# ------------------------------------------------ NB04: honest evaluation
nb04 = nb([
    md("""# 04 — Honest evaluation

Headline metric: the **stratified test split** (images never used for training
or model selection). Two extra checks keep it honest:

1. **Per-class precision / recall / F1 and the confusion matrix** — the mean
   hides the small classes (pearlite+widmanstätten has only 27 images).
2. **Grouped split (whole samples held out)** — images from one annealing
   condition share a heat treatment, so the grouped run in
   `outputs/run_grouped` is the stricter test of generalisation to new
   processing conditions."""),
    code("""import sys
sys.path.insert(0, '..')

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from src.load_data import CLASS_ORDER

OUT = Path('../outputs/run1')
summary = json.loads((OUT / 'summary.json').read_text())
preds = pd.read_csv(OUT / 'test_predictions.csv')
print(summary)
print(f"test rows: {len(preds)}")"""),
    code("""# Per-class metrics on the stratified test split
print(classification_report(preds['label'], preds['pred_label'],
                            labels=CLASS_ORDER, zero_division=0))
cm = confusion_matrix(preds['label'], preds['pred_label'], labels=CLASS_ORDER)
fig, ax = plt.subplots(figsize=(8, 7))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASS_ORDER,
            yticklabels=CLASS_ORDER, ax=ax)
ax.set_xlabel('Predicted'); ax.set_ylabel('True')
ax.set_title('Confusion matrix — stratified test split')
plt.xticks(rotation=25, ha='right'); plt.tight_layout(); plt.show()"""),
    code("""# Failure examples: what does the model confuse?
from PIL import Image
wrong = preds[~preds['correct']]
print(f'{len(wrong)} / {len(preds)} test images misclassified '
      f'({len(wrong) / len(preds):.1%} error rate)')
print('\\nmost common confusions (true -> predicted):')
print(wrong.groupby(['label', 'pred_label']).size().sort_values(ascending=False).head(8).to_string())"""),
    code("""# Show a few failures (up to 6)
n_show = min(6, len(wrong))
fig, axes = plt.subplots(1, n_show, figsize=(3 * n_show, 3))
if n_show == 1:
    axes = [axes]
for ax, (_, row) in zip(axes, wrong.head(n_show).iterrows()):
    with Image.open(Path('../data/micrographs') / row['path']) as im:
        ax.imshow(im, cmap='gray')
    ax.set_title(f"true: {row['label']}\\npred: {row['pred_label']}", fontsize=9)
    ax.axis('off')
fig.suptitle('Misclassified test micrographs', fontsize=12)
plt.tight_layout(); plt.show()"""),
    code("""# Grouped-split check: same recipe, whole samples held out
grouped_out = Path('../outputs/run_grouped')
try:
    g_summary = json.loads((grouped_out / 'summary.json').read_text())
    g_preds = pd.read_csv(grouped_out / 'test_predictions.csv')
    print('grouped run:', g_summary)
    print(classification_report(g_preds['label'], g_preds['pred_label'],
                                labels=CLASS_ORDER, zero_division=0))
except FileNotFoundError:
    print('grouped run outputs not found — run src/train.py --split grouped first')"""),
    md("""## Honest headline

Fill in after running: stratified test accuracy / macro-F1, per-class F1 range,
and the grouped-split test macro-F1. The grouped number is the stricter
generalisation claim; if it is far below the stratified number, say so —
the model is partly recognising annealing conditions, not just microstructure."""),
])

if __name__ == "__main__":
    import os

    os.makedirs(NB_DIR, exist_ok=True)
    for name, notebook in [
        ("01_eda.ipynb", nb01),
        ("02_baseline.ipynb", nb02),
        ("03_cnn_transfer_learning.ipynb", nb03),
        ("04_honest_evaluation.ipynb", nb04),
    ]:
        path = os.path.join(NB_DIR, name)
        with open(path, "w") as f:
            nbf.write(notebook, f)
        print("wrote", path)
