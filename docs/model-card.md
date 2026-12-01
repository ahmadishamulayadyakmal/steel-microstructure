# Model card — steel-microstructure (UHCSDB)

## Model
ResNet18 pretrained on ImageNet (`timm`, 11.2M parameters), fine-tuned end to
end. Input: 224×224 RGB (grayscale micrograph replicated to 3 channels),
ImageNet normalisation. Output: 7-class softmax over primary
microconstituents.

## Training
- **Data:** UHCSDB, 961 SEM micrographs, NIST Materials Data Repository
  (handle 11256/940), CC BY 3.0 US. Labels from `microstructures.sqlite`.
- **Split (headline):** stratified 70/15/15 by image, seed 42 —
  train 672 / val 144 / test 145.
- **Loss:** cross-entropy with inverse-frequency class weights
  (spheroidite 0.38 … pearlite+widmanstätten 5.18).
- **Augmentation:** horizontal/vertical flips, 90° rotations (micrographs are
  orientation-invariant).
- **Optimiser:** AdamW, lr 1e-3, weight decay 1e-4, cosine annealing, 12
  epochs, batch 32. Hardware: Colab Tesla T4.
- **Checkpoint selection:** best val macro-F1 (epoch 12, 0.807).

## Results (test splits, never used for training or selection)

| Split | n | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Stratified (headline) | 145 | 0.834 | 0.769 |
| Grouped, whole samples held out | 108 | 0.870 | 0.630 |

Per-class test F1 (stratified): spheroidite 0.86, carbide network 0.93,
pearlite 0.89, pearlite+spheroidite 0.76, widmanstätten 0.64,
pearlite+widmanstätten 0.50, martensite/bainite 0.80.
Best classical baseline (logistic regression, val): macro-F1 0.637.

## Limitations — read before reusing
- **Small, single-alloy dataset.** All 961 images are one commercial UHCS
  alloy. Nothing here claims to generalise to other steels.
- **Grouped split is the stricter number.** Holding out whole annealing
  conditions drops macro-F1 to 0.630; widmanstätten falls to 0.40. The model
  partly keys on processing conditions.
- **Grouped test has no martensite / bainite** (all 36 images belong to
  training samples), so grouped macro-F1 covers 6 classes.
- **Martensite / bainite has no annealing metadata at all** (0 of 36 images),
  and the class is small (n = 36) — its 0.80 F1 rests on 6 test images.
- **Magnification varies widely** (98× to 49,102×) and the magnification
  field is free text; the model sees resized 224×224 images with no scale
  information.
- **Class imbalance is real** (374 vs 27). Class weights help, but
  pearlite+widmanstätten (n = 27) stays at F1 0.50.

## Intended use
Research and teaching: microstructure classification benchmarks and
process–structure exploration. Not for production quality control or
safety-critical decisions.
