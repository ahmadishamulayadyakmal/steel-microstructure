# Data — UHCSDB (Ultrahigh Carbon Steel Micrograph DataBase)

**Source:** NIST Materials Data Repository, item "Ultrahigh Carbon Steel
Micrographs" (Hecht et al. 2017), https://materialsdata.nist.gov/handle/11256/940
**License:** CC BY 3.0 US — attribution to Hecht et al. / DeCost et al. required.
**Papers:** DeCost et al., *Integr. Mater. Manuf. Innov.* 6, 197–205 (2017),
DOI 10.1007/s40192-017-0097-0; DeCost, Francis & Holm, arXiv:1702.01117.

## Files in this folder (local download only — NOT committed to git)

Only this README is committed to the repo. The files below exist solely in
a local `data/` folder after you download them (see "How the files were
obtained"); `data/` is gitignored, so none of them appear on GitHub. If you
clone this repo, `data/` starts empty except for this README.

- `micrographs.zip` (269,726,289 bytes) — the 961 SEM micrograph files,
  extracted to `micrographs/` (915 TIF + 46 PNG, all 645×522 px, grayscale).
- `microstructures.sqlite` (118,784 bytes) — labels and processing metadata.
  The 7-class label is `micrograph.primary_microconstituent`; the annealing
  schedule is in the `sample` table, joined on `sample_key`.
- `models.py` — the SQLAlchemy model from the original project (reference only).
- `README_nist.md`, `download.sh`, `nist_archived.html`, `item.html`,
  `item_full.html` — the item's own documentation and download pages, kept
  for provenance. `download.sh` is the item's original download script
  (targets the old NIST DSpace URLs); the files actually in this folder
  were fetched from the Internet Archive snapshot instead, as described
  below. `nist_archived.html` is the archived item page.

## How the files were obtained

The live NIST repository sits behind Cloudflare and rejects direct downloads
from this machine (HTTP 502 / challenge page), so the files were fetched from
the Internet Archive's snapshot of the exact NIST bitstream URLs
(2025-03-07 snapshot of `materialsdata.nist.gov/bitstream/handle/11256/940/...`):

- `micrographs.zip?sequence=8` (257.2 MB as listed on the item page)
- `microstructures.sqlite?sequence=6` (116 KB as listed)

The archive serves byte-identical copies of the NIST files. Verified locally:
961 files in the zip match the 961 `path` values in the database exactly
(0 missing, 0 extra), and the class counts from the database match DeCost et
al. 2017 Table 1 (spheroidite 374, carbide network 212, pearlite 124,
pearlite+spheroidite 107, Widmanstätten 81, pearlite+Widmanstätten 27,
martensite/bainite 36).

## To reproduce

Download the two files from the NIST item page above ("View/Open" list) or
from the archived URLs, then run `python -m src.load_data` from the repo root
to confirm the label table loads.

## Review note (2026-12-21)

The image size (645x522), the CC BY 3.0 US version and the class counts above were recorded from the local NIST download. They were NOT re-checked on 2026-12-21 because NIST was unreachable: treat them as UNVERIFIED there. Other copies disagree on size: the Kaggle mirror safi842/highcarbon-micrographs has cropped 645x481 files and labels only 598 images; the Zenodo masked set (10.5281/zenodo.24402746) has 645x482 images.
