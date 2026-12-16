# Steel Microstructure Classification (UHCSDB)

Identify the type of steel microstructure from a scanning electron micrograph.

A metallurgist looking at an SEM image asks one question first: *what
microconstituent is this?* Spheroidite, pearlite, carbide network,
Widmanstätten cementite — the answer constrains what the steel can do and
which heat treatment produced it. This project answers that question with a
convolutional network trained on 961 labelled micrographs, and reports the
honest accuracy, including the stricter test of generalising to heat
treatments the model has never seen.

## Data

**UHCSDB — Ultrahigh Carbon Steel Micrograph DataBase** (Hecht et al. 2017;
DeCost et al., *Integr. Mater. Manuf. Innov.* 6, 197–205, 2017,
DOI 10.1007/s40192-017-0097-0). 961 SEM micrographs (645×522 px, grayscale)
of a single commercial ultrahigh-carbon steel under varied heat treatments,
from the NIST Materials Data Repository
(https://materialsdata.nist.gov/handle/11256/940). **License: CC BY 3.0 US**
— attribution required. The data itself is **not** in this repo; notebook 01
shows how to download it from NIST.

| Class | Images |
|---|---:|
| Spheroidite | 374 |
| Carbide network | 212 |
| Pearlite | 124 |
| Pearlite + spheroidite | 107 |
| Widmanstätten cementite | 81 |
| Pearlite + Widmanstätten | 27 |
| Martensite / bainite | 36 |

598 of the 961 images also carry an annealing schedule (temperature, time,
quench medium), which enables the grouped-split honesty check in notebook 04.

## Results

**Headline (stratified test split, n = 145): accuracy 0.834, macro-F1 0.769.**
ResNet18 pretrained on ImageNet, fine-tuned 12 epochs on a Colab T4 with
class-weighted loss. Best classical baseline (logistic regression on 64×64
pixels): val macro-F1 0.637 — the CNN beats it by +0.13.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Spheroidite | 0.90 | 0.82 | 0.86 |
| Carbide network | 0.89 | 0.97 | 0.93 |
| Pearlite | 0.94 | 0.84 | 0.89 |
| Pearlite + spheroidite | 0.72 | 0.81 | 0.76 |
| Widmanstätten | 0.56 | 0.75 | 0.64 |
| Pearlite + Widmanstätten | 0.50 | 0.50 | 0.50 |
| Martensite / bainite | 1.00 | 0.67 | 0.80 |

**Honest check (grouped split, n = 108, whole annealing conditions held out):
accuracy 0.870, macro-F1 0.630.** Accuracy rises only because the grouped test
set is dominated by the two easy majority classes; macro-F1 falls, with
Widmanstätten dropping 0.64 → 0.40. New heat treatments remain the hard case —
the model partly recognises annealing conditions, not only microstructure.
The grouped test set contains no martensite / bainite images, so its
macro-F1 covers 6 classes. The most common confusion overall is
spheroidite ↔ Widmanstätten (7 of 24 test errors).

## Notebooks

- `01_eda.ipynb` — class balance, image format, detector/magnification mix,
  annealing-metadata coverage, split design.
- `02_baseline.ipynb` — classical floor: majority class, logistic regression
  and random forest on downsampled pixels.
- `03_cnn_transfer_learning.ipynb` — ResNet18 transfer learning on a Colab T4
  (12 epochs, class-weighted loss, flip/rotation augmentation).
- `04_honest_evaluation.ipynb` — per-class metrics, confusion matrix, failure
  examples, and the grouped-split check.

`src/train.py` is the canonical training script (same recipe as notebook 03,
plus a `--split grouped` mode); `src/load_data.py` reads the labels from
`microstructures.sqlite`. See `docs/model-card.md` for the full model card
and `data/README.md` for data provenance. Training curves and the confusion
matrix are in `figures/*.svg` (plotted from `outputs/run1/` and
`outputs/run_grouped/`); per-run tables are in `outputs/`.

> **Checkpoint:** the trained weights (`best_model.pt`, 44.8 MB) are **not
> stored in this repo** — retrain with the command below (seed 42) to
> reproduce the headline numbers.

## Reproduce

```bash
# 1. Download micrographs.zip + microstructures.sqlite from the NIST item
#    page above into data/ and unzip the images to data/micrographs/
# 2. Install dependencies
pip install -r requirements.txt
# 3. Train (CPU works for a smoke run; T4 recommended)
python src/train.py --epochs 12 --out outputs/run1
python src/train.py --epochs 12 --split grouped --out outputs/run_grouped
```

## Limits

- One steel, one lab, one imaging setup (UHCSDB). No claim for other steels or microscopes.
- Single training run (seed 42); no repeats, so no confidence interval is reported.
- Test n = 145 (stratified) and n = 108 (grouped). The two smallest classes
  have only 27 and 36 images in total, so their per-class scores rest on a few
  test images and are noisy.
- The stratified split probably overstates new-condition performance; use the grouped result for that.
- Trained weights are not stored in the repo. Data is not stored either (CC BY 3.0 US, download from NIST).
- Labels come from the dataset authors; they were not re-checked here.

## Citation

If you use the UHCSDB data, cite DeCost et al. 2017 (DOI above) and Hecht et
al. 2017 (NIST Materials Data Repository, handle 11256/940), per the CC BY
3.0 US license.
