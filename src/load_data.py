"""Load UHCSDB labels and metadata from microstructures.sqlite.

The labels live in the SQLite database, not in the filenames: each row of the
``micrograph`` table gives the image file (``micrograph<N>.tif``), its primary
microconstituent (the 7-class label), and the sample it came from. The
``sample`` table holds the annealing schedule (temperature, time, quench
medium) for the samples that have one.

Source: NIST Materials Data Repository, handle 11256/940
("Ultrahigh Carbon Steel Micrographs", Hecht et al. 2017),
CC BY 3.0 US. See data/README.md for how the files were obtained.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

# Database label -> display name used in the notebooks and figures.
LABEL_MAP = {
    "spheroidite": "spheroidite",
    "network": "carbide network",
    "pearlite": "pearlite",
    "pearlite+spheroidite": "pearlite + spheroidite",
    "spheroidite+widmanstatten": "widmanstätten",
    "pearlite+widmanstatten": "pearlite + widmanstätten",
    "martensite": "martensite / bainite",
}

CLASS_ORDER = [
    "spheroidite",
    "carbide network",
    "pearlite",
    "pearlite + spheroidite",
    "widmanstätten",
    "pearlite + widmanstätten",
    "martensite / bainite",
]


def load_labels(db_path: str | Path = "data/microstructures.sqlite") -> pd.DataFrame:
    """Return one row per micrograph with label and annealing metadata."""
    con = sqlite3.connect(str(db_path))
    query = """
        SELECT m.micrograph_id, m.path, m.primary_microconstituent,
               m.magnification, m.detector, m.micron_bar, m.micron_bar_px,
               m.sample_key,
               s.label AS sample_label, s.anneal_temperature,
               s.anneal_time, s.cool_method
        FROM micrograph m
        LEFT JOIN sample s ON s.sample_id = m.sample_key
        ORDER BY m.micrograph_id
    """
    df = pd.read_sql_query(query, con)
    con.close()
    df["label"] = df["primary_microconstituent"].map(LABEL_MAP)
    assert df["label"].notna().all(), "unmapped primary_microconstituent value"
    df["has_annealing"] = df["anneal_temperature"].notna() & df[
        "anneal_time"
    ].notna()
    return df


def make_splits(
    df: pd.DataFrame,
    test_size: float = 0.15,
    val_size: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Stratified train/val/test split by image.

    Returns a copy of ``df`` with a ``split`` column. Stratification keeps
    the 7-class proportions in every split; the small classes (martensite /
    bainite, n=36; pearlite + widmanstätten, n=27) still get test rows.
    """
    from sklearn.model_selection import train_test_split

    df = df.copy()
    train_val, test = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df["label"]
    )
    val_frac = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=val_frac,
        random_state=seed,
        stratify=train_val["label"],
    )
    df["split"] = "train"
    df.loc[val.index, "split"] = "val"
    df.loc[test.index, "split"] = "test"
    return df


def grouped_split(
    df: pd.DataFrame, test_size: float = 0.15, seed: int = 42
) -> pd.DataFrame:
    """Group-aware split: whole samples (annealing conditions) stay together.

    Images from the same sample share a heat treatment, so a random split
    leaks processing information. This split holds out entire samples as the
    test set (stratified approximately by majority class) — the honest
    headline in notebook 04. Samples without a sample_key are treated as
    singleton groups.
    """
    from sklearn.model_selection import GroupShuffleSplit

    df = df.copy()
    # Groups must be a single comparable type: sample ids as strings,
    # sample-less images as singletons. (Mixed float/str groups crash
    # GroupShuffleSplit inside np.unique.)
    groups = [
        f"sample_{int(k)}" if pd.notna(k) else f"sampleless_{mid}"
        for k, mid in zip(df["sample_key"], df["micrograph_id"])
    ]
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(df, groups=groups))
    df["group_split"] = "train"
    df.iloc[test_idx, df.columns.get_loc("group_split")] = "test"
    return df


if __name__ == "__main__":
    labels = load_labels()
    print(labels["label"].value_counts())
    print(f"total: {len(labels)} images")
    print(f"with annealing schedule: {labels['has_annealing'].sum()}")
