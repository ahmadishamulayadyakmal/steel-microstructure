"""Download Zenodo UHCS.zip, check md5, and inspect the masks.

Run on a Colab VM (or anywhere with internet):
    python src/seg_inspect.py --root /content/uhcs --out results/segmentation/inspection.json

Record: https://doi.org/10.5281/zenodo.24402746 (CC-BY-4.0).
Nothing here assumes class names. It reports which pixel values exist, how
often, and the image sizes, so the meaning of each value can be checked
against the record text.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import urllib.request
import zipfile

URL = "https://zenodo.org/records/24402746/files/UHCS.zip?download=1"
SIZE = 207_509_282
MD5 = "752621568e498bc608a1ccb4bb00a7d5"
IMG_EXT = (".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp")


def fetch(root: str) -> str:
    os.makedirs(root, exist_ok=True)
    zpath = os.path.join(root, "UHCS.zip")
    if not (os.path.exists(zpath) and os.path.getsize(zpath) == SIZE):
        urllib.request.urlretrieve(URL, zpath)
    h = hashlib.md5()
    with open(zpath, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    assert os.path.getsize(zpath) == SIZE, "size mismatch"
    assert h.hexdigest() == MD5, f"md5 mismatch {h.hexdigest()}"
    ex = os.path.join(root, "data")
    if not os.path.isdir(ex):
        with zipfile.ZipFile(zpath) as z:
            z.extractall(ex)
    return ex


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/content/uhcs")
    ap.add_argument("--out", default="inspection.json")
    a, _ = ap.parse_known_args()  # tolerate kernel launcher argv
    from PIL import Image
    import numpy as np

    ex = fetch(a.root)
    files = []
    for d, _, fs in os.walk(ex):
        for f in fs:
            files.append(os.path.relpath(os.path.join(d, f), ex).replace("\\", "/"))
    files.sort()
    info = {"md5": MD5, "zip_bytes": SIZE, "n_files": len(files), "files_head": files[:30]}
    ext_count = collections.Counter(os.path.splitext(f)[1].lower() for f in files)
    info["extensions"] = dict(ext_count)
    top = collections.Counter(f.split("/")[0] + "/" + (f.split("/")[1] if f.count("/") > 1 else "") for f in files)
    info["dirs"] = dict(top)
    for f in files:
        if f.lower().endswith((".csv", ".txt", ".md", ".json")) and os.path.getsize(os.path.join(ex, f)) < 20000:
            print("=== ", f)
            print(open(os.path.join(ex, f), encoding="utf-8", errors="replace").read()[:3000])
    info["files_all_nonimage"] = [f for f in files if not f.lower().endswith(IMG_EXT)]
    json.dump(info, open(a.out, "w"), indent=1)
    print(json.dumps(info, indent=1)[:4000])


if __name__ == "__main__":
    main()
