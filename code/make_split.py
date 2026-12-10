#!/usr/bin/env python3
"""Build the image manifest and the specimen-aware grouped split.

Manifest: one row per image, in ImageFolder order (sorted class folders, sorted file
names), with source dataset, cell id and specimen group id.

Groups that must stay within one subset:
  multi-focus : all stacks of one slide (slide_number.csv of the original release)
  Raabin-WBC  : all cells of one smear (file-name prefix 95-m-d-n), or of one
                acquisition date for the 2019 basophil images (yyyymmdd_hhmmss_k)
  AML-Cytomorphology_LMU and Raabin-WBC Test-B images: one image = one cell = one group
Groups are assigned greedily (largest first) to train/val/test so that the number of
unique cells of every (class, source) stratum matches 70/15/15 as closely as possible.

Also writes an image-level random split (control experiment only).
Needs the merged dataset (--root) and slide_number.csv and labels.csv of the original
multi-focus WBC release (--mf-root). Writes <out>/data/manifest.csv and <out>/splits/.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA_ROOT, ROOT  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
SUBSETS = ("train", "val", "test")
FRACS = (0.70, 0.15, 0.15)


def source_of(fname: str) -> str:
    stem, ext = os.path.splitext(fname)
    if re.fullmatch(r"\d+_\d", stem):
        return "multifocus"
    if ext.lower() == ".tiff" and re.fullmatch(r"[A-Z]{3}_\d+", stem):
        return "matek"
    if re.fullmatch(r"\d{2}-\d+-\d+-\d+_\d+_\d+", stem) or re.fullmatch(r"\d{8}_\d{6}_\d+", stem):
        return "raabin"
    # Numeric names (e.g. 1004.jpg): Raabin-WBC Test-B subset (2,119 images, verified byte-identical by
    # MD5 against the Raabin release). Kept under the label "other" (one cell = one group) so that the
    # specimen_v1 split stays exactly reproducible; downstream code maps "other" -> Raabin-WBC.
    return "other"


def build_manifest(root: Path, mf_root: Path) -> list[dict]:
    slide = {r["img_num"]: r["slide_num"] for r in csv.DictReader(open(mf_root / "slide_number.csv"))}
    mf_label = {r["img_num"]: r["label"] for r in csv.DictReader(open(mf_root / "labels.csv"))}
    classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    rows = []
    for label, cls in enumerate(classes):
        for dirpath, dirnames, filenames in os.walk(root / cls, followlinks=True):
            dirnames.sort()
            for f in sorted(filenames):
                if os.path.splitext(f)[1].lower() not in EXTS:
                    continue
                stem = os.path.splitext(f)[0]
                src = source_of(f)
                if src == "multifocus":
                    num = stem.split("_")[0]
                    assert num in slide and num in mf_label, f
                    cell, group = f"mf:{num}", f"mf_slide:{slide[num]}"
                elif src == "raabin":
                    m = re.fullmatch(r"(\d{2}-\d+-\d+-\d+)_\d+_\d+", stem)
                    group = f"raabin_smear:{m.group(1)}" if m else f"raabin_date:{stem[:8]}"
                    cell = f"raabin:{cls}:{stem}"
                else:
                    cell = f"{src}:{cls}:{stem}"
                    group = cell
                rel = os.path.relpath(os.path.join(dirpath, f), root)
                rows.append(dict(idx=len(rows), relpath=rel, cls=cls, label=label,
                                 source=src, cell_id=cell, group_id=group))
    return rows


def grouped_split(rows: list[dict], seed: int) -> dict[str, list[int]]:
    cells_by_group = defaultdict(set)
    stratum_of_cell = {}
    for r in rows:
        cells_by_group[r["group_id"]].add(r["cell_id"])
        stratum_of_cell[r["cell_id"]] = (r["cls"], r["source"])
    gvec = {g: Counter(stratum_of_cell[c] for c in cs) for g, cs in cells_by_group.items()}
    total = Counter()
    for v in gvec.values():
        total.update(v)
    target = {s: {k: f * n for k, n in total.items()} for s, f in zip(SUBSETS, FRACS)}
    count = {s: Counter() for s in SUBSETS}

    order = sorted(gvec)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda g: -sum(gvec[g].values()))  # stable: largest groups first

    assign = {}
    for g in order:
        best = None
        for s in SUBSETS:
            cost = 0.0
            for k, n in gvec[g].items():
                before = count[s][k] - target[s][k]
                cost += ((before + n) ** 2 - before ** 2) / total[k]
            deficit = sum(target[s][k] - count[s][k] for k in gvec[g])
            key = (cost, -deficit)
            if best is None or key < best[0]:
                best = (key, s)
        s = best[1]
        assign[g] = s
        count[s].update(gvec[g])
    split = {s: [] for s in SUBSETS}
    for r in rows:
        split[assign[r["group_id"]]].append(r["idx"])
    return split


def random_image_split(rows: list[dict], seed: int) -> dict[str, list[int]]:
    by_cls = defaultdict(list)
    for r in rows:
        by_cls[r["cls"]].append(r["idx"])
    rng = random.Random(seed)
    split = {s: [] for s in SUBSETS}
    for cls in sorted(by_cls):
        idx = by_cls[cls][:]
        rng.shuffle(idx)
        n_tr = round(FRACS[0] * len(idx)); n_va = round(FRACS[1] * len(idx))
        split["train"] += idx[:n_tr]; split["val"] += idx[n_tr:n_tr + n_va]; split["test"] += idx[n_tr + n_va:]
    return {s: sorted(v) for s, v in split.items()}


def summarize(rows, split):
    sub_of = {i: s for s, ids in split.items() for i in ids}
    # leakage checks
    for key in ("group_id", "cell_id"):
        seen = defaultdict(set)
        for r in rows:
            seen[r[key]].add(sub_of[r["idx"]])
        leaks = sum(1 for v in seen.values() if len(v) > 1)
        assert leaks == 0, f"{leaks} {key}s span subsets"
    img = defaultdict(Counter); cells = defaultdict(lambda: defaultdict(set)); strat = defaultdict(lambda: defaultdict(set))
    for r in rows:
        s = sub_of[r["idx"]]
        img[r["cls"]][s] += 1
        cells[r["cls"]][s].add(r["cell_id"])
        strat[(r["cls"], r["source"])][s].add(r["cell_id"])
    table = []
    for cls in sorted(img):
        table.append({"class": cls, **{f"{s}_images": img[cls][s] for s in SUBSETS},
                      **{f"{s}_cells": len(cells[cls][s]) for s in SUBSETS}})
    dev = []
    for k, d in strat.items():
        n = sum(len(v) for v in d.values())
        if n >= 20:
            dev.append((abs(len(d["test"]) / n - FRACS[2]), k, {s: len(d[s]) for s in SUBSETS}))
    dev.sort(reverse=True)
    return table, dev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(DATA_ROOT), help="merged dataset (default: $WBC_DATA_ROOT)")
    ap.add_argument("--mf-root", default=str(ROOT / "datasets" / "multi-focus-wbc-dataset"),
                    help="original multi-focus WBC release (slide_number.csv, labels.csv)")
    ap.add_argument("--out", default=str(ROOT))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "splits").mkdir(parents=True, exist_ok=True)
    rows = build_manifest(Path(args.root), Path(args.mf_root))
    with open(out / "data" / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    meta = {"n_images": len(rows), "n_cells": len({r["cell_id"] for r in rows}),
            "n_groups": len({r["group_id"] for r in rows}),
            "groups_by_kind": Counter(r["group_id"].split(":")[0] for r in {r["group_id"]: r for r in rows}.values()),
            "classes": sorted({r["cls"] for r in rows}), "seed": args.seed, "fractions": FRACS}
    for name, split in (("specimen_v1", grouped_split(rows, args.seed)),
                        ("random_image_v1", random_image_split(rows, args.seed))):
        if name == "specimen_v1":
            table, dev = summarize(rows, split)
            with open(out / "splits" / f"{name}_counts.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
            print(f"{name}: sizes", {s: len(v) for s, v in split.items()})
            print("  largest test-fraction deviations (class, source):")
            for d in dev[:8]:
                print("   ", round(d[0], 3), d[1], d[2])
            for t in table:
                print("   ", t)
        json.dump({**split, "meta": {**meta, "name": name}}, open(out / "splits" / f"{name}.json", "w"))
    print(json.dumps(meta, indent=1, default=str))


if __name__ == "__main__":
    main()
