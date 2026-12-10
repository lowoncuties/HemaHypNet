#!/usr/bin/env python3
"""Optional image cache for train.py --cache-dir (faster data loading).

Decodes every manifest image once, applies the deterministic Resize(257) of the training and evaluation
pipelines (PIL, shorter side -> 257, same interpolation as torchvision), and stores the uint8 RGB arrays in one
flat file (pixels.npy) plus an index of (offset, height, width) per manifest row (index.npy). Downstream
transforms (random resized crop / center crop, flip, normalisation) are unchanged, so model inputs are identical
to decoding from disk. The cache of the full dataset takes 25.6 GB (and as much RAM while it is built).

Usage: python code/build_cache.py --cache-dir /dev/shm/hemahypnet_cache [--data-root DIR] [--workers N]
"""
import argparse
import csv
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA_ROOT, MANIFEST  # noqa: E402

RESIZE = transforms.Resize(int(224 * 1.15))


def load(rel, root):
    with Image.open(root / rel) as im:
        return np.asarray(RESIZE(im.convert("RGB")), dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True, help="output directory (fast local storage, e.g. a RAM disk)")
    ap.add_argument("--data-root", default=str(DATA_ROOT), help="dataset root (default: $WBC_DATA_ROOT)")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    out = Path(args.cache_dir)
    rows = list(csv.DictReader(open(MANIFEST)))
    with Pool(args.workers) as pool:
        arrs = pool.map(partial(load, root=Path(args.data_root)), [r["relpath"] for r in rows], chunksize=64)
    shapes = np.array([a.shape[:2] for a in arrs], dtype=np.int64)
    sizes = shapes[:, 0] * shapes[:, 1] * 3
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    out.mkdir(parents=True, exist_ok=True)
    buf = np.lib.format.open_memmap(out / "pixels.npy", mode="w+", dtype=np.uint8, shape=(int(sizes.sum()),))
    for a, o, s in zip(arrs, offsets, sizes):
        buf[o:o + s] = a.reshape(-1)
    buf.flush()
    np.save(out / "index.npy", np.column_stack([offsets, shapes]))
    print("cached", len(arrs), "images,", round(sizes.sum() / 1e9, 1), "GB ->", out)


if __name__ == "__main__":
    main()
