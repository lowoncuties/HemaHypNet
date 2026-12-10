#!/usr/bin/env python3
"""Paired bootstrap confidence intervals for differences in rho_tree (centroid-based) between models.

rho_tree of a run is the Spearman correlation between inter-class distances of the class centroids of the test
embeddings and the lineage-tree distances, exactly as in analyze.py (centroids over test images; hyperbolic
centroids taken in the tangent space at the origin and compared with geodesic distances at the learned curvature).
For each resample, test cells are drawn with replacement within each class (class sizes fixed, so every class keeps
a centroid), rho_tree is computed for every seed of both models with the same resample and averaged over seeds,
and the difference is recorded. 10,000 resamples; 95% percentile intervals. Pairs as in the main table.
Writes <out>/rho_deltas.csv (CPU only, reads <runs-dir>/<run>/test.npz).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as A  # noqa: E402
from common import ABLATION, ARMS, N_SEEDS, RESULTS, RUNS  # noqa: E402

B = 10_000
RNG = np.random.default_rng(20261207)
PAIRS = [("b", "a"), ("d", "a"), ("d", "b"), ("d", "c"), ("g", "d"), ("g", "c"), ("f", "e")]
IU = np.triu_indices(A.K, 1)
TREE_RANK = rankdata(A.D_MAIN[IU])


def spearman_to_tree(D):
    r = rankdata(D[IU])
    return float(np.corrcoef(r, TREE_RANK)[0, 1])


def pairwise(cent, c):
    """Euclidean distances, or Poincare-ball geodesic distances (curvature -c) between exp-mapped centroids."""
    if c is None:
        return np.linalg.norm(cent[:, None] - cent[None], axis=-1)
    n = np.linalg.norm(cent, axis=1, keepdims=True).clip(1e-12)
    x = np.tanh(np.sqrt(c) * n) * cent / (np.sqrt(c) * n)
    xx = (x ** 2).sum(1)
    d2 = ((x[:, None] - x[None]) ** 2).sum(-1)
    return np.arccosh(1 + 2 * c * d2 / ((1 - c * xx)[:, None] * (1 - c * xx)[None])) / np.sqrt(c)


def prepare(runs_dir, arm):
    """Per run: per-cell embedding sums and image counts, aligned to a common cell order."""
    out = []
    net = ABLATION.get(arm, arm)  # the ablation variants train the network of model (d)
    for run in A.runs_of(runs_dir, "final_main", arm, N_SEEDS[net]):
        cells = A.load_cells(run)
        keys, emb = cells["keys"], cells["emb"]
        cell_of_img = _cell_index(run, keys, len(emb))
        sums = np.zeros((len(keys), emb.shape[1]))
        np.add.at(sums, cell_of_img, emb)
        counts = np.bincount(cell_of_img, minlength=len(keys)).astype(float)
        c = json.load(open(run / "summary.json"))["c"] if ARMS[net][1] == "hyperbolic" else None
        out.append(dict(keys=keys, y=cells["y"], sums=sums, counts=counts, c=c))
    return out


def _cell_index(run, keys, n_img):
    z = np.load(run / "test.npz")
    cell = np.array([A.rows[i]["cell_id"] for i in z["idx"]])
    cell = np.sort(cell, kind="stable")  # same order as load_cells
    pos = np.searchsorted(keys, cell)
    assert len(pos) == n_img and (keys[pos] == cell).all()
    return pos


def rho_run(r, w):
    """rho_tree of one run with test cells weighted by w (bootstrap multiplicities)."""
    m = np.zeros((A.K, len(w)))
    m[r["y"], np.arange(len(w))] = w
    return spearman_to_tree(pairwise((m @ r["sums"]) / (m @ r["counts"])[:, None], r["c"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(RUNS))
    ap.add_argument("--out", default=str(RESULTS))
    args = ap.parse_args()
    data = {arm: prepare(args.runs_dir, arm) for arm in "abcdefg"}  # the models of PAIRS
    keys0, y0 = data["a"][0]["keys"], data["a"][0]["y"]
    for arm, rs in data.items():  # all runs share the same test cells in the same order
        for r in rs:
            assert (r["keys"] == keys0).all() and (r["y"] == y0).all(), arm
    point = {arm: np.mean([rho_run(r, np.ones(len(keys0))) for r in rs]) for arm, rs in data.items()}
    by_class = [np.where(y0 == k)[0] for k in range(A.K)]
    boot = {arm: np.empty(B) for arm in data}
    for b in range(B):
        w = np.zeros(len(keys0))
        for idx in by_class:
            np.add.at(w, RNG.choice(idx, size=len(idx), replace=True), 1.0)
        for arm, rs in data.items():
            boot[arm][b] = np.mean([rho_run(r, w) for r in rs])
    recs = []
    for x, y in PAIRS:
        d = boot[x] - boot[y]
        lo, hi = np.percentile(d, [2.5, 97.5])
        recs.append({"pair": f"{x}-{y}", "rho_x": round(float(point[x]), 4), "rho_y": round(float(point[y]), 4),
                     "delta": round(float(point[x] - point[y]), 4), "ci_lo": round(float(lo), 4),
                     "ci_hi": round(float(hi), 4)})
        print(recs[-1], flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "rho_deltas.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(recs[0]))
        wr.writeheader()
        wr.writerows(recs)


if __name__ == "__main__":
    main()
