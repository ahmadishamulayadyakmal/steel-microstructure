"""Shared helpers: image loading, splits, metrics, plotting style."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

IMAGE_DIR = Path("data/micrographs")


def load_image(path: str | Path, size: tuple[int, int] = (224, 224)) -> np.ndarray:
    """Load one micrograph as a float32 RGB array in [0, 1], resized."""
    img = Image.open(path).convert("RGB")
    if size is not None:
        img = img.resize(size, Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def class_counts(df: pd.DataFrame) -> pd.Series:
    return df["label"].value_counts()
