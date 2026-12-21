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
DOI 10.1007/s40192-017-0097-0). 961 SEM micrographs (645×522 px, grayscale, as recorded in `data/README.md`; **UNVERIFIED** here: the NIST site was unreachable on 2026-12-21, and the Zenodo masked copies are 645×482 px)
of a single commercial ultrahigh-carbon steel under varied heat treatments,
from the NIST Materials Data Repository
(https://materialsdata.nist.gov/handle/11256/940). **License: CC BY 3.0 US as recorded when the data was downloaded; the exact CC version is UNVERIFIED** (NIST unreachable on 2026-12-21; the dataset authors' GitHub README says only "a Creative Commons license")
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

All 961 images carry a label: `src/load_data.py` reads `micrograph.primary_microconstituent` from `microstructures.sqlite`, asserts every row maps to one of the 7 classes, and the three splits sum to 961 (`outputs/*/summary.json`). 598 of the 961 images also carry an annealing schedule (temperature, time,
quench medium), which enables the grouped-split honesty check in notebook 04.
The public Kaggle mirror `safi842/highcarbon-micrographs` labels only 598 images (its labels file has 6 classes and no martensite); that is a partial copy and is **not** what this project uses.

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
macro-F1 averages over all 7 classes (martensite / bainite scored F1 = 0). The most common confusion overall is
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

## Results at a glance

Journal-style figures (174 mm double column for the matrices and the per-class chart, 84 mm single column for the rest; Times-like serif 7 pt; Okabe-Ito colours), one per file. PNG 600 dpi in `figures/png/`, vector PDF in `figures/pdf/`. Rebuild with `python figures/make_figures.py` (needs numpy, pandas, scikit-learn, matplotlib). The script recomputes accuracy and macro-F1 from `outputs/*/test_predictions.csv` and asserts them against `summary.json` and the numbers in this README.

| Figure | Caption (n, protocol) | Reading |
| --- | --- | --- |
| `fig01_confusion_stratified` | ResNet18, stratified test split, n = 145. Counts in cells, colour = fraction of the true class. | 24 of 145 images are wrong. Spheroidite is mixed most with Widmanstätten (4 + 3). |
| `fig02_confusion_grouped` | Same model recipe, grouped split (annealing conditions held out), n = 108. | Widmanstätten is mostly called spheroidite (3 of 6), and 4 carbide-network images are called spheroidite. There is no martensite / bainite in this test set. |
| `fig03_f1_per_class` | Per-class F1 on both test splits. | Widmanstätten drops from 0.64 to 0.40. Pearlite + Widmanstätten stays at 0.50 (n = 4 and n = 3 images). |
| `fig04_class_counts` | UHCSDB class counts, 961 micrographs (table in this README). | Spheroidite is 39% of the data. Two classes have fewer than 40 images. |
| `fig05_validation_curve` | Validation macro-F1 per epoch, 12 epochs (val n = 144 and 128). | Both runs are noisy until epoch 6 and flat after epoch 9. |
| `fig06_headline_metrics` | Test accuracy and macro-F1 for both protocols. | Accuracy rises (0.834 to 0.870) while macro-F1 falls (0.769 to 0.630). |

Caveats:
- One training run per protocol (seed 42), so there are no confidence intervals and no error bars. Class sizes in the test sets are small (4 to 6 images for the rarest classes).
- Grouped macro-F1 0.630 averages over 7 classes (martensite / bainite scored F1 = 0); the 6 present classes alone give 0.735. `fig03` shows only the 6 present classes.
- `fig04` uses the class table printed above, because the micrographs and the SQLite file are not in the repo.
- No image samples are drawn: the micrographs are not in the repo.
