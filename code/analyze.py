#!/usr/bin/env python3
"""Frozen analysis of the finished runs (CPU only, reads the saved test outputs <runs-dir>/<run>/test.npz).

Writes to --out:
  main_table.csv        cell-level macro-F1, accuracy, mistake severity, within-lineage errors,
                        rho_tree (centroids, and prototypes where available) per model, mean +- SD
  paired_deltas.csv     paired bootstrap differences over test cells (seed-averaged per resample)
  per_class.csv         per-class recall/F1 with 95% bootstrap CIs, test images and cells
  per_source.csv        pooled models evaluated on the test cells of each source
  cross_source.csv      leave-one-dataset-out (5 shared classes)
  hierarchy_alt_tree.csv sensitivity of severity / rho to the alternative tree
  cost.csv              parameters, epoch time, epochs, peak training memory
  image_level.csv       image-level metrics (supplement)
  control_random_split.csv  image-level random split (control)
  confusion_<arm>.csv   cell-level confusion matrices summed over seeds
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ARM_LABEL, ARMS, BACKBONE_LABEL, N_SEEDS, N_SEEDS_LODO, RESULTS, RUNS, SPLITS,  # noqa: E402
                    dataset_of, load_manifest)
from tree import TREE_ALT, TREE_MAIN, distance_matrix, lineage_lca_is_root  # noqa: E402

B = 10_000            # bootstrap resamples and Mantel permutations
B_PER_CLASS = 2_000   # per-class CIs use the first 2,000 of the B resamples
RNG = np.random.default_rng(20261130)
PAIRS = [("d", "a"), ("d", "b"), ("d", "c"), ("b", "a"), ("c", "a"), ("f", "e"), ("g", "c"), ("g", "d"), ("g", "a")]

rows = load_manifest()
split = json.load(open(SPLITS / "specimen_v1.json"))
CLASSES = sorted({r["cls"] for r in rows})
K = len(CLASSES)
D_MAIN, D_ALT = distance_matrix(CLASSES, TREE_MAIN), distance_matrix(CLASSES, TREE_ALT)
SAME_LINEAGE = np.array([[not lineage_lca_is_root(a, b, TREE_MAIN) for b in CLASSES] for a in CLASSES])
SAME_LINEAGE_ALT = np.array([[not lineage_lca_is_root(a, b, TREE_ALT) for b in CLASSES] for a in CLASSES])
train_idx = set(int(i) for i in split["train"])
src_count = defaultdict(lambda: defaultdict(int))
for r in rows:
    if int(r["idx"]) in train_idx:
        src_count[r["cls"]][dataset_of(r["source"])] += 1
DOMINANT_SRC = [max(src_count[c], key=src_count[c].get) for c in CLASSES]


def runs_of(runs_dir, prefix, arm, n):
    """Run directories <prefix>_<arm>_s1..n; all must be finished (train.py writes summary.json at the end)."""
    out = [Path(runs_dir) / f"{prefix}_{arm}_s{s}" for s in range(1, n + 1)]
    missing = [d.name for d in out if not (d / "summary.json").exists()]
    if missing:
        raise SystemExit(f"missing or unfinished runs in {runs_dir}: {', '.join(missing)}")
    return out


def load_cells(run, name="test"):
    """Cell-level probabilities (mean over a cell's images), labels, cell ids, sources, embeddings."""
    z = np.load(run / f"{name}.npz")
    idx, labels, probs, emb = z["idx"], z["labels"], z["probs"], z["emb"].astype(np.float32)
    cell = np.array([rows[i]["cell_id"] for i in idx])
    order = np.argsort(cell, kind="stable")
    cell, idx, labels, probs, emb = cell[order], idx[order], labels[order], probs[order], emb[order]
    keys, start = np.unique(cell, return_index=True)
    sums = np.add.reduceat(probs, start, axis=0)
    counts = np.diff(np.append(start, len(cell)))
    pc = sums / counts[:, None]
    yc = labels[start]
    srcc = np.array([dataset_of(rows[i]["source"]) for i in idx[start]])
    raw_src = np.array([rows[i]["source"] for i in idx[start]])
    return dict(keys=keys, p=pc, y=yc, src=srcc, raw_src=raw_src, img_probs=probs, emb=emb, img_y=labels)


def f1_acc(y, pred, w=None, k=K, classes=None):
    """Weighted (bootstrap multiplicity) macro-F1 and accuracy."""
    w = np.ones(len(y)) if w is None else w
    tp = np.bincount(y[pred == y], weights=w[pred == y], minlength=k)
    pp = np.bincount(pred, weights=w, minlength=k)
    ap = np.bincount(y, weights=w, minlength=k)
    f1 = np.divide(2 * tp, pp + ap, out=np.zeros(k), where=(pp + ap) > 0)
    cls = np.arange(k) if classes is None else classes
    return f1[cls].mean(), (tp.sum() / w.sum())


def severity(y, pred, D=D_MAIN, w=None):
    w = np.ones(len(y)) if w is None else w
    err = pred != y
    return float((D[y[err], pred[err]] * w[err]).sum() / max(w[err].sum(), 1e-12))


def within_lineage(y, pred, same=None):
    same = SAME_LINEAGE if same is None else same
    err = pred != y
    return float(same[y[err], pred[err]].mean()) if err.any() else float("nan")


def same_source_errors(y, pred, src):
    err = np.where(pred != y)[0]
    return float(np.mean([DOMINANT_SRC[pred[i]] == src[i] for i in err])) if len(err) else float("nan")


def class_distance_matrices(run, cells, head):
    """Inter-class distances: centroids of test embeddings (all models) and prototypes (prototype heads)."""
    s = json.load(open(run / "summary.json"))
    emb, y = cells["emb"], cells["img_y"]
    cent = np.stack([emb[y == k].mean(0) for k in range(K)])
    out = {}
    if head == "hyperbolic":
        import torch
        from geoopt.manifolds.stereographic import math as hm
        kk = torch.tensor(-s["c"], dtype=torch.float64)
        def geo(T):
            P = hm.expmap0(torch.tensor(T, dtype=torch.float64), k=kk)
            return hm.dist(P.unsqueeze(1), P.unsqueeze(0), k=kk).numpy()
        out["centroid"] = geo(cent)  # tangent-space centroid mapped back with exp map
        out["prototype"] = geo(np.array(s["prototypes"]))
    else:
        out["centroid"] = np.linalg.norm(cent[:, None] - cent[None], axis=-1)
        if "prototypes" in s:
            P = np.array(s["prototypes"])
            out["prototype"] = np.linalg.norm(P[:, None] - P[None], axis=-1)
    return out


def mantel(Dm, Dt=D_MAIN, perms=B):
    iu = np.triu_indices(K, 1)
    rho = spearmanr(Dm[iu], Dt[iu])[0]
    null = np.empty(perms)
    for t in range(perms):
        p = RNG.permutation(K)
        null[t] = spearmanr(Dm[np.ix_(p, p)][iu], Dt[iu])[0]
    return float(rho), float((1 + (null >= rho).sum()) / (perms + 1))


def write_csv(out, name, recs):
    keys = list(dict.fromkeys(k for r in recs for k in r))
    with open(out / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(recs)


def ms(v):
    v = np.asarray(v, float)
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else (f"{v.mean():.3f}" if len(v) else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(RUNS))
    ap.add_argument("--out", default=str(RESULTS))
    args = ap.parse_args()
    runs_dir, out = Path(args.runs_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data, main_rec, alt_rec, img_rec, cost_rec = {}, [], [], [], []
    for arm in "abcdefg":
        rs = runs_of(runs_dir, "final_main", arm, N_SEEDS[arm])
        per = defaultdict(list)
        cells_all = [load_cells(r) for r in rs]
        ref = cells_all[0]["keys"]
        assert all((c["keys"] == ref).all() for c in cells_all), "test cells differ between runs"
        preds = np.stack([c["p"].argmax(1) for c in cells_all])
        data[arm] = dict(y=cells_all[0]["y"], preds=preds, src=cells_all[0]["src"], raw_src=cells_all[0]["raw_src"])
        cm = np.zeros((K, K), int)
        for r, c, pred in zip(rs, cells_all, preds):
            f1, acc = f1_acc(c["y"], pred)
            per["macro_f1"].append(f1); per["accuracy"].append(acc)
            per["severity"].append(severity(c["y"], pred)); per["within_lineage"].append(within_lineage(c["y"], pred))
            per["same_source_err"].append(same_source_errors(c["y"], pred, c["src"]))
            per["severity_alt"].append(severity(c["y"], pred, D_ALT))
            per["within_lineage_alt"].append(within_lineage(c["y"], pred, SAME_LINEAGE_ALT))
            np.add.at(cm, (c["y"], pred), 1)
            for kind, Dm in class_distance_matrices(r, c, ARMS[arm][1]).items():
                rho, p = mantel(Dm)
                iu = np.triu_indices(K, 1)
                rho_alt = spearmanr(Dm[iu], D_ALT[iu])[0]
                per[f"rho_{kind}"].append(rho); per[f"p_{kind}"].append(p); per[f"rho_{kind}_alt"].append(rho_alt)
            s = json.load(open(r / "summary.json"))
            img = f1_acc(c["img_y"], c["img_probs"].argmax(1))
            per["image_macro_f1"].append(img[0]); per["image_accuracy"].append(img[1])
            cost_rec.append({"model": arm, "run": r.name, "n_params": s["n_params"], "best_epoch": s["best_epoch"],
                             "epochs_run": s["epochs_run"], "mean_epoch_time_s": round(s["mean_epoch_time_s"], 1),
                             "peak_train_mem_GB": round(s["peak_train_mem_bytes"] / 1e9, 2),  # GB = 10^9 bytes
                             "c": s.get("c"), "tau": s.get("tau")})
        np.savetxt(out / f"confusion_{arm}.csv", cm, fmt="%d", delimiter=",", header=",".join(CLASSES))
        main_rec.append({"model": arm, "name": f"{ARM_LABEL[arm]} ({BACKBONE_LABEL[ARMS[arm][0]]})",
                         "n_seeds": len(rs), "test_cells": len(ref),
                         **{k: ms(per[k]) for k in ("macro_f1", "accuracy", "severity", "within_lineage",
                                                    "same_source_err", "rho_centroid", "rho_prototype")},
                         "p_centroid_max": max(per["p_centroid"]) if per["p_centroid"] else "",
                         "p_prototype_max": max(per["p_prototype"]) if per["p_prototype"] else ""})
        alt_rec.append({"model": arm, "severity_alt": ms(per["severity_alt"]),
                        "within_lineage_alt": ms(per["within_lineage_alt"]), "rho_centroid_alt": ms(per["rho_centroid_alt"]),
                        "rho_prototype_alt": ms(per["rho_prototype_alt"])})
        img_rec.append({"model": arm, "image_macro_f1": ms(per["image_macro_f1"]), "image_accuracy": ms(per["image_accuracy"])})
    write_csv(out, "main_table.csv", main_rec); write_csv(out, "hierarchy_alt_tree.csv", alt_rec)
    write_csv(out, "image_level.csv", img_rec); write_csv(out, "cost.csv", cost_rec)

    # paired bootstrap over test cells (multinomial weights), metric averaged over seeds per resample
    delta_rec = []
    n = len(data["a"]["y"])
    W = RNG.multinomial(n, np.full(n, 1.0 / n), size=B).astype(float)
    for x, z in PAIRS:
        y = data[x]["y"]
        rec = {"pair": f"{x}-{z}"}
        for metric in ("macro_f1", "accuracy", "severity"):
            def stat(arm, w):
                vals = []
                for pred in data[arm]["preds"]:
                    if metric == "severity":
                        vals.append(severity(y, pred, w=w))
                    else:
                        f1, acc = f1_acc(y, pred, w)
                        vals.append(f1 if metric == "macro_f1" else acc)
                return np.mean(vals)
            point = stat(x, None) - stat(z, None)
            boots = np.array([stat(x, w) - stat(z, w) for w in W])
            lo, hi = np.percentile(boots, [2.5, 97.5])
            rec.update({f"{metric}_delta": round(point, 4), f"{metric}_ci_lo": round(lo, 4), f"{metric}_ci_hi": round(hi, 4)})
        delta_rec.append(rec)
    write_csv(out, "paired_deltas.csv", delta_rec)

    # per-class recall / F1 with bootstrap CIs (seed-averaged), models a and d
    pc_rec = []
    test_ids = [int(i) for i in split["test"]]
    n_img = np.bincount([CLASSES.index(rows[i]["cls"]) for i in test_ids], minlength=K)
    y = data["a"]["y"]; n_cell = np.bincount(y, minlength=K)
    def per_class(arm, w):
        w = np.ones(len(y)) if w is None else w
        rec_, f1_ = [], []
        for pred in data[arm]["preds"]:
            tp = np.bincount(y[pred == y], weights=w[pred == y], minlength=K)
            pp = np.bincount(pred, weights=w, minlength=K); ap = np.bincount(y, weights=w, minlength=K)
            rec_.append(np.divide(tp, ap, out=np.zeros(K), where=ap > 0))
            f1_.append(np.divide(2 * tp, pp + ap, out=np.zeros(K), where=(pp + ap) > 0))
        return np.mean(rec_, 0), np.mean(f1_, 0)
    pts = {arm: per_class(arm, None) for arm in "ad"}
    bs = {arm: [per_class(arm, w) for w in W[:B_PER_CLASS]] for arm in "ad"}
    for k, c in enumerate(CLASSES):
        r = {"class": c, "test_images": int(n_img[k]), "test_cells": int(n_cell[k])}
        for arm in "ad":
            rr = np.array([b[0][k] for b in bs[arm]]); ff = np.array([b[1][k] for b in bs[arm]])
            r[f"recall_{arm}"] = round(pts[arm][0][k], 3)
            r[f"recall_{arm}_ci"] = f"{np.percentile(rr, 2.5):.3f}-{np.percentile(rr, 97.5):.3f}"
            r[f"f1_{arm}"] = round(pts[arm][1][k], 3)
            r[f"f1_{arm}_ci"] = f"{np.percentile(ff, 2.5):.3f}-{np.percentile(ff, 97.5):.3f}"
        pc_rec.append(r)
    write_csv(out, "per_class.csv", pc_rec)

    # per-source evaluation of the pooled models
    ps_rec = []
    for arm in "ad":
        y, src = data[arm]["y"], data[arm]["src"]
        for s in ("matek", "raabin", "multifocus", "raabin_testB"):
            m = (data[arm]["raw_src"] == "other") if s == "raabin_testB" else (src == s)
            if not m.any():
                continue
            present = np.unique(y[m])
            vals = [f1_acc(y[m], pred[m], classes=present) for pred in data[arm]["preds"]]
            ps_rec.append({"model": arm, "source": s, "test_cells": int(m.sum()), "classes": len(present),
                           "macro_f1": ms([v[0] for v in vals]), "accuracy": ms([v[1] for v in vals])})
    write_csv(out, "per_source.csv", ps_rec)

    # cross-source (leave-one-dataset-out, 5 classes)
    cs_rec = []
    for task in ("lodo_matek", "lodo_raabin"):
        for arm in "ad":
            rs = runs_of(runs_dir, f"final_{task}", arm, N_SEEDS_LODO)
            for name in ("test_in", "test_cross"):
                vals = []
                for r in rs:
                    s = json.load(open(r / "summary.json"))
                    vals.append((s[name]["cell"]["macro_f1"], s[name]["cell"]["accuracy"], s[name]["cell"]["n"]))
                cs_rec.append({"train_source": task.split("_")[1], "test": name, "model": arm, "n_seeds": len(vals),
                               "test_cells": vals[0][2], "macro_f1": ms([v[0] for v in vals]),
                               "accuracy": ms([v[1] for v in vals])})
    write_csv(out, "cross_source.csv", cs_rec)

    # image-level random split (control, one seed)
    ctl = []
    for arm in "ad":
        r, = runs_of(runs_dir, "control_random_image", arm, 1)
        s = json.load(open(r / "summary.json"))
        ctl.append({"model": arm, "image_macro_f1": s["test"]["image"]["macro_f1"], "cell_macro_f1": s["test"]["cell"]["macro_f1"]})
    write_csv(out, "control_random_split.csv", ctl)
    print((out / "main_table.csv").read_text())
    print("written to", out)


if __name__ == "__main__":
    main()
