#!/usr/bin/env python3
"""Figures 3 and 4 of the manuscript, regenerated from the saved test outputs.

Fig. 3  test embeddings of seed 1 (fixed in advance, not selected on results), each panel drawn at its printed size
        (half the text width) so that fonts appear at their nominal size:
        (a) Euclidean baseline: 2-D PCA of the cell-mean penultimate features, class centroids marked;
        (b) hyperbolic model: 2-D PCA of the cell-mean tangent vectors (log_0 of the ball points), mapped to
            the Poincare disk with the exponential map at the learned curvature (disk radius 1, whole disk shown);
            learned prototypes projected and mapped the same way; shading = nearest projected prototype
            (approximate decision regions of the 2-D projection). All test tangent vectors lie at the clipping
            radius (norm 2), so a norm-preserving projection would place every point on one circle.
        Class labels sit on a ring around the data, pushed apart until they neither overlap nor cross.
Fig. 4  row-normalised cell-level confusion matrices of (a) and (d), summed over the five seeds
        (results/confusion_a.csv, results/confusion_d.csv written by analyze.py).

Fig. 3 needs <runs-dir>/final_main_{a,d}_s1/test.npz (Zenodo); Fig. 4 needs only results/confusion_{a,d}.csv.
Output: PDFs in --out. Up to 200 cells per class are drawn (RNG seed 0) for legibility;
PCA is fitted on all test cells.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, ROOT, RUNS, display, load_manifest  # noqa: E402

SEED = 1
MAX_PER_CLASS = 200

rows = load_manifest()
CLASSES = sorted({r["cls"] for r in rows}, key=lambda c: int(next(r["label"] for r in rows if r["cls"] == c)))
NAME = [display(c) for c in CLASSES]
COLORS = plt.get_cmap("tab20")(np.linspace(0, 1, 20))[[0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 1, 3, 5, 9]]
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})


def cell_means(run):
    z = np.load(run / "test.npz")
    cell = np.array([rows[i]["cell_id"] for i in z["idx"]])
    keys, inv = np.unique(cell, return_inverse=True)
    emb = z["emb"].astype(np.float64)
    sums = np.zeros((len(keys), emb.shape[1]))
    np.add.at(sums, inv, emb)
    counts = np.bincount(inv)
    y = np.zeros(len(keys), int)
    y[inv] = z["labels"]
    return sums / counts[:, None], y


def subsample(y):
    rng = np.random.default_rng(0)
    keep = [rng.permutation(np.where(y == k)[0])[:MAX_PER_CLASS] for k in range(len(CLASSES))]
    return np.sort(np.concatenate(keep))


W, H = 3.39, 3.25  # inches; printed size of each panel (0.49 of the 17.6 cm text width)
FS = 7.5           # label font size in points at printed size
WRAP = {"Atypical lymphocyte": "Atypical\nlymphocyte", "Band neutrophil": "Band\nneutrophil",
        "Immature WBC": "Immature\nWBC"}


def ring_labels(fig, ax, pts, center, R):
    """Class labels on a ring of radius R (data units) around center, each pointing away from the center, with
    leader lines to the markers. Labels are pushed apart along the ring until their boxes do not overlap, and
    labels whose leader lines cross swap places. Returns the names of labels that do not fit in the figure."""
    names = [WRAP.get(n, n) for n in NAME]
    renderer = fig.canvas.get_renderer()
    size = []
    for n in names:  # label boxes in display units, measured once
        t = ax.text(0, 0, n, fontsize=FS, linespacing=0.95)
        b = t.get_window_extent(renderer)
        size.append((b.width * 1.08 + 3, b.height * 1.10 + 2))
        t.remove()
    size = np.array(size)
    T = ax.transData

    def layout(ang):
        c, s = np.cos(ang), np.sin(ang)
        anchor = np.stack([center[0] + R * c, center[1] + R * s], 1)
        px = T.transform(anchor)
        x0 = px[:, 0] + np.where(c > 0.3, 0.0, np.where(c < -0.3, -1.0, -0.5)) * size[:, 0]
        y0 = px[:, 1] + np.where(s > 0.3, 0.0, np.where(s < -0.3, -1.0, -0.5)) * size[:, 1]
        return anchor, c, s, np.stack([x0, y0, x0 + size[:, 0], y0 + size[:, 1]], 1)

    def resolve(ang):
        ang = ang.copy()
        for _ in range(20000):
            B = layout(ang)[3]
            ov = ((B[:, None, 0] < B[None, :, 2]) & (B[None, :, 0] < B[:, None, 2]) &
                  (B[:, None, 1] < B[None, :, 3]) & (B[None, :, 1] < B[:, None, 3]))
            np.fill_diagonal(ov, False)
            if not ov.any():
                return ang, True
            d = (ang[None, :] - ang[:, None] + np.pi) % (2 * np.pi) - np.pi  # d[i, j] = ang_j - ang_i
            ang = ang + 0.002 * np.sign(np.where(ov, np.where(d >= 0, -1.0, 1.0), 0.0).sum(1))
        return ang, False

    def crossings(ang):
        P, Q = T.transform(pts), T.transform(layout(ang)[0])
        side = lambda a, b, c: np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        return [(i, j) for i in range(len(P)) for j in range(i + 1, len(P))
                if side(P[i], Q[i], P[j]) != side(P[i], Q[i], Q[j]) and side(P[j], Q[j], P[i]) != side(P[j], Q[j], Q[i])]

    ang, ok = resolve(np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0]))
    assert ok, "labels still overlap"
    improved = True
    while improved:
        improved = False
        for i, j in crossings(ang):
            trial = ang.copy()
            trial[[i, j]] = ang[[j, i]]
            trial, ok = resolve(trial)
            if ok and len(crossings(trial)) < len(crossings(ang)):
                ang, improved = trial, True
                break
    anchor, c, s, B = layout(ang)
    outside = (B[:, 0] < 0) | (B[:, 1] < 0) | (B[:, 2] > fig.bbox.width) | (B[:, 3] > fig.bbox.height)
    if outside.any():
        return [NAME[k] for k in np.where(outside)[0]]
    for k in range(len(pts)):
        ax.annotate(names[k], pts[k], xytext=anchor[k], fontsize=FS, linespacing=0.95,
                    ha="left" if c[k] > 0.3 else "right" if c[k] < -0.3 else "center",
                    va="bottom" if s[k] > 0.3 else "top" if s[k] < -0.3 else "center",
                    arrowprops=dict(arrowstyle="-", lw=0.45, color="0.3", shrinkA=1.5, shrinkB=3.5))
    return []


def fig_euclid(runs, out):
    emb, y = cell_means(runs / f"final_main_a_s{SEED}")
    pca = PCA(2, random_state=0).fit(emb)
    xy = pca.transform(emb)
    cent = np.array([xy[y == k].mean(0) for k in range(len(CLASSES))])
    sel = subsample(y)
    center = (np.percentile(xy[sel], 0.5, axis=0) + np.percentile(xy[sel], 99.5, axis=0)) / 2
    rad = np.percentile(np.linalg.norm(xy[sel] - center, axis=1), 99)
    ev = pca.explained_variance_ratio_ * 100
    half_y = 1.4 * rad
    while True:  # widen the view until all labels fit
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([0.06, 0.06, 0.93, 0.93])
        ax.scatter(xy[sel, 0], xy[sel, 1], c=COLORS[y[sel]], s=4, alpha=0.55, linewidths=0, rasterized=True)
        ax.scatter(cent[:, 0], cent[:, 1], c=COLORS, s=55, marker="X", edgecolors="black", linewidths=0.6, zorder=3)
        half_x = half_y * W / H
        ax.set_xlim(center[0] - half_x, center[0] + half_x)
        ax.set_ylim(center[1] - half_y, center[1] + half_y)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(f"PC 1 ({ev[0]:.0f}% of variance)", fontsize=FS, labelpad=2)
        ax.set_ylabel(f"PC 2 ({ev[1]:.0f}% of variance)", fontsize=FS, labelpad=2)
        if not ring_labels(fig, ax, cent, center, 1.08 * rad):
            break
        plt.close(fig)
        half_y *= 1.03
    fig.savefig(out / "fig3a_euclidean_pca.pdf", dpi=400)
    plt.close(fig)
    return ev.sum()


def to_disk(v2, sqrt_c):
    """Exponential map at the origin of 2-D tangent vectors, in disk units (boundary at radius 1)."""
    n = np.clip(np.linalg.norm(v2, axis=1, keepdims=True), 1e-12, None)
    return v2 / n * np.tanh(sqrt_c * n)


def poincare_dist(x, p):
    """Distance on the unit Poincare disk (curvature -1), x: (n,2), p: (m,2) -> (n,m)."""
    xx, pp = (x ** 2).sum(1)[:, None], (p ** 2).sum(1)[None]
    d2 = ((x[:, None] - p[None]) ** 2).sum(-1)
    return np.arccosh(1 + 2 * d2 / np.clip((1 - xx) * (1 - pp), 1e-12, None))


def fig_hyper(runs, out):
    run = runs / f"final_main_d_s{SEED}"
    emb, y = cell_means(run)
    s = json.load(open(run / "summary.json"))
    proto, sqrt_c = np.array(s["prototypes"], float), np.sqrt(s["c"])
    pca = PCA(2, random_state=0).fit(emb)
    xy = to_disk(pca.transform(emb), sqrt_c)
    pxy = to_disk(pca.transform(proto), sqrt_c)
    g = np.linspace(-1, 1, 600)
    gx, gy = np.meshgrid(g, g)
    grid = np.stack([gx.ravel(), gy.ravel()], 1)
    inside = (grid ** 2).sum(1) < 1
    region = np.full(len(grid), -1)
    region[inside] = poincare_dist(grid[inside], pxy).argmin(1)
    img = np.ones((len(grid), 4))
    img[inside] = COLORS[region[inside]]
    img[inside, 3] = 0.10
    img[~inside, 3] = 0
    sel = subsample(y)
    rad = np.linalg.norm(np.concatenate([xy[sel], pxy]), axis=1).max()
    half_y = 1.02
    while True:  # whole disk; widen the view until all labels fit
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.imshow(img.reshape(600, 600, 4), extent=(-1, 1, -1, 1), origin="lower", interpolation="nearest")
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, lw=0.8, color="black"))
        ax.scatter(xy[sel, 0], xy[sel, 1], c=COLORS[y[sel]], s=4, alpha=0.55, linewidths=0, rasterized=True)
        ax.scatter(pxy[:, 0], pxy[:, 1], c=COLORS, s=55, marker="X", edgecolors="black", linewidths=0.6, zorder=3)
        ax.set_xlim(-half_y * W / H, half_y * W / H)
        ax.set_ylim(-half_y, half_y)
        ax.set_aspect("equal")
        ax.axis("off")
        if not ring_labels(fig, ax, pxy, (0.0, 0.0), rad + 0.06):
            break
        plt.close(fig)
        half_y *= 1.02
    fig.savefig(out / "fig3b_hyperbolic_disk.pdf", dpi=400)
    plt.close(fig)
    return s["c"], pca.explained_variance_ratio_.sum() * 100


def read_confusion(results, arm):
    lines = open(results / f"confusion_{arm}.csv").read().splitlines()
    assert lines[0].lstrip("# ").split(",") == CLASSES, "class order of the confusion matrix"
    return np.array([[float(v) for v in l.split(",")] for l in lines if not l.startswith("#")])


def fig_confusion(results, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.6))
    for ax, arm, title in zip(axes, "ad", ("Model (a): Euclidean, linear head", "Model (d): hyperbolic, prototype head")):
        m = read_confusion(results, arm)
        m = m / m.sum(1, keepdims=True)
        ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(m)):
            for j in range(len(m)):
                if m[i, j] >= 0.01:
                    ax.text(j, i, f"{m[i, j]:.2f}"[1:] if m[i, j] < 1 else "1", ha="center", va="center",
                            fontsize=4.6, color="white" if m[i, j] > 0.55 else "black")
        ax.set_xticks(range(len(m)), NAME, rotation=90, fontsize=5.5)
        ax.set_yticks(range(len(m)), NAME if arm == "a" else [], fontsize=5.5)
        ax.set_xlabel("Predicted class", fontsize=7)
        if arm == "a":
            ax.set_ylabel("True class", fontsize=7)
        ax.set_title(title, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out / "fig4_confusion.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(RUNS))
    ap.add_argument("--results-dir", default=str(RESULTS))
    ap.add_argument("--out", default=str(ROOT / "figures"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = Path(args.runs_dir)
    fig_confusion(Path(args.results_dir), out)
    if not all((runs / f"final_main_{arm}_s{SEED}" / "test.npz").exists() for arm in "ad"):
        raise SystemExit(f"Fig. 4 written to {out}; Fig. 3 needs final_main_a_s{SEED} and final_main_d_s{SEED} "
                         f"(test.npz, summary.json) in {runs}")
    ev_a = fig_euclid(runs, out)
    c, ev_d = fig_hyper(runs, out)
    print(f"seed {SEED}; hyperbolic c = {c:.4f}; variance kept by PC 1-2: (a) {ev_a:.0f}%, (d) {ev_d:.0f}%; "
          f"written to {out}")


if __name__ == "__main__":
    main()
