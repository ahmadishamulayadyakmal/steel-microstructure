"""Mask statistics for the extracted Zenodo UHCS set (run after seg_inspect.py).

    python src/seg_stats.py --data /content/uhcs/data/UHCS --out results/segmentation/mask_stats.json
"""
import argparse
import collections
import glob
import json
import os

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/content/uhcs/data/UHCS")
ap.add_argument("--out", default="mask_stats.json")
a, _ = ap.parse_known_args()

res = {"subdirs": sorted(os.path.relpath(d, a.data) for d in glob.glob(a.data + "/*/*"))}
for split in ["train", "val", "test"]:
    imgs = sorted(glob.glob(f"{a.data}/{split}/images/*"))
    masks = sorted(glob.glob(f"{a.data}/{split}/masks/*"))
    r = {"n_images": len(imgs), "n_masks": len(masks)}
    stems_i = {os.path.splitext(os.path.basename(p))[0] for p in imgs}
    stems_m = {os.path.splitext(os.path.basename(p))[0] for p in masks}
    r["stems_equal"] = stems_i == stems_m
    r["only_in_images"] = sorted(stems_i - stems_m)[:5]
    r["only_in_masks"] = sorted(stems_m - stems_i)[:5]
    px = collections.Counter()
    img_with = collections.Counter()
    sizes = collections.Counter()
    modes = collections.Counter()
    for p in masks:
        im = Image.open(p)
        modes[im.mode] += 1
        m = np.array(im)
        sizes[str(m.shape)] += 1
        u, c = np.unique(m, return_counts=True)
        for v, n in zip(u.tolist(), c.tolist()):
            px[v] += n
            img_with[v] += 1
    isz = collections.Counter()
    for p in imgs:
        im = Image.open(p)
        isz[f"{im.size}|{im.mode}"] += 1
    r.update(mask_modes=dict(modes), mask_shapes=dict(sizes), image_size_mode=dict(isz),
             pixel_counts={str(k): v for k, v in sorted(px.items())},
             images_containing={str(k): v for k, v in sorted(img_with.items())})
    tot = sum(px.values())
    r["pixel_fraction"] = {str(k): round(v / tot, 5) for k, v in sorted(px.items())}
    res[split] = r
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps(res, indent=1))
