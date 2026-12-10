#!/usr/bin/env python3
"""Ablations (Supplementary Table S7).

Group 1, optimiser of the hyperbolic prototype classifier (d): dt = (d) with the temperature fixed at its initial
value 1; dl = (d) with one learning rate for all parameters. Compared with (d).
Group 2, projection versus classifier head between the linear baseline (a) and the Euclidean prototype classifier
(b): h = linear classifier on the projection of the prototype heads (one linear layer + feature clipping), trained
like (a). (h) - (a) isolates the projection, (b) - (h) the prototype head.

All variants were tuned on four configurations (seed 100, validation cell macro-F1) and retrained with seeds 1-5
(code/plan.py). Metrics and statistics are those of analyze.py and rho_bootstrap.py: cell-level macro-F1, accuracy,
mistake severity and centroid-based rho_tree with the Mantel test (mean +- SD over seeds); differences with the
paired bootstrap over test cells (10,000 resamples, metric averaged over seeds) and, for rho_tree, the
class-stratified bootstrap. Each group has its own random generator, so the other analysis outputs and the group-1
rows do not depend on group 2.

Writes ablation.csv and ablation_deltas.csv.
Usage: python code/ablation.py [--runs-dir runs] [--out results]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as A  # noqa: E402
import rho_bootstrap as R  # noqa: E402
from common import ABLATION, ARMS, N_SEEDS, RESULTS, RUNS  # noqa: E402

GROUPS = [  # (models, reference first; pairs x - z; random seed)
    (("d", "dt", "dl"), (("dt", "d"), ("dl", "d")), 20261208),
    (("a", "h", "b"), (("h", "a"), ("b", "h")), 20261209),
]


def per_run_metrics(runs_dir, arm):
    net = ABLATION.get(arm, arm)  # the optimiser variants train the network of model (d)
    rs = A.runs_of(runs_dir, "final_main", arm, N_SEEDS[net])
    cells = [A.load_cells(r) for r in rs]
    assert all((c["keys"] == cells[0]["keys"]).all() for c in cells), "test cells differ between runs"
    preds = np.stack([c["p"].argmax(1) for c in cells])
    per = {k: [] for k in ("macro_f1", "accuracy", "severity", "rho", "p", "tau", "c", "best_epoch")}
    for r, c, pred in zip(rs, cells, preds):
        f1, acc = A.f1_acc(c["y"], pred)
        rho, p = A.mantel(A.class_distance_matrices(r, c, ARMS[net][1])["centroid"])
        s = json.load(open(r / "summary.json"))
        for k, v in zip(per, (f1, acc, A.severity(c["y"], pred), rho, p, s.get("tau"), s.get("c"), s["best_epoch"])):
            if v is not None:  # the linear and Euclidean models have no curvature (and (a), (h) no temperature)
                per[k].append(v)
    return cells[0]["y"], preds, per


def group(runs_dir, arms, pairs, seed, rows, recs):
    rng = np.random.default_rng(seed)
    ref = arms[0]
    data = {}
    for arm in arms:
        y, preds, per = per_run_metrics(runs_dir, arm)
        data[arm] = (y, preds)
        rows.append({"model": arm, "n_seeds": len(preds), "macro_f1": A.ms(per["macro_f1"]),
                     "accuracy": A.ms(per["accuracy"]), "severity": A.ms(per["severity"]),
                     "rho_centroid": A.ms(per["rho"]), "p_centroid_max": max(per["p"]), "tau": A.ms(per["tau"]),
                     "c": A.ms(per["c"]), "best_epoch": A.ms(per["best_epoch"])})

    # paired bootstrap over test cells (multinomial weights), metric averaged over seeds per resample
    y = data[ref][0]
    n = len(y)
    W = rng.multinomial(n, np.full(n, 1.0 / n), size=A.B).astype(float)

    def stat(arm, metric, w):
        vals = []
        for pred in data[arm][1]:
            if metric == "severity":
                vals.append(A.severity(y, pred, w=w))
            else:
                f1, acc = A.f1_acc(y, pred, w)
                vals.append(f1 if metric == "macro_f1" else acc)
        return np.mean(vals)

    # rho_tree: test cells resampled within each class, rho_tree averaged over seeds per resample
    rho_runs = {arm: R.prepare(runs_dir, arm) for arm in arms}
    y0 = rho_runs[ref][0]["y"]
    for rs in rho_runs.values():
        assert all((r["keys"] == rho_runs[ref][0]["keys"]).all() for r in rs), "test cells differ between runs"
    by_class = [np.where(y0 == k)[0] for k in range(A.K)]
    rho_point = {arm: np.mean([R.rho_run(r, np.ones(len(y0))) for r in rs]) for arm, rs in rho_runs.items()}
    rho_boot = {arm: np.empty(A.B) for arm in arms}
    for b in range(A.B):
        w = np.zeros(len(y0))
        for idx in by_class:
            np.add.at(w, rng.choice(idx, size=len(idx), replace=True), 1.0)
        for arm, rs in rho_runs.items():
            rho_boot[arm][b] = np.mean([R.rho_run(r, w) for r in rs])

    for x, z in pairs:
        rec = {"pair": f"{x}-{z}"}
        for metric in ("macro_f1", "accuracy", "severity"):
            point = stat(x, metric, None) - stat(z, metric, None)
            lo, hi = np.percentile([stat(x, metric, w) - stat(z, metric, w) for w in W], [2.5, 97.5])
            rec.update({f"{metric}_delta": round(float(point), 4), f"{metric}_ci_lo": round(float(lo), 4),
                        f"{metric}_ci_hi": round(float(hi), 4)})
        lo, hi = np.percentile(rho_boot[x] - rho_boot[z], [2.5, 97.5])
        rec.update({"rho_delta": round(float(rho_point[x] - rho_point[z]), 4), "rho_ci_lo": round(float(lo), 4),
                    "rho_ci_hi": round(float(hi), 4)})
        recs.append(rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(RUNS))
    ap.add_argument("--out", default=str(RESULTS))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, recs = [], []
    for arms, pairs, seed in GROUPS:
        group(args.runs_dir, arms, pairs, seed, rows, recs)
    A.write_csv(out, "ablation.csv", rows)
    A.write_csv(out, "ablation_deltas.csv", recs)
    print(f"written: {out / 'ablation.csv'}, {out / 'ablation_deltas.csv'}")


if __name__ == "__main__":
    main()
