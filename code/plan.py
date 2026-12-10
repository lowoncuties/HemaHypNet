#!/usr/bin/env python3
"""Experiment plan: all training jobs in priority order (used by run_all.sh).

`plan.py next`   -> prints "<run_name>|<train.py args>" for the next runnable job, DONE, or BLOCKED
`plan.py status` -> table of all jobs and their state
Hyperparameters of seed runs are selected automatically on validation (best cell-level
validation macro-F1 among the finished tuning runs of that arm). Tuning runs use seed 100;
final runs use seeds 1-5 (cross-source runs: seeds 1-3).
A run is finished when <runs-dir>/<name>/DONE exists; a job that failed twice (FAILED file) is skipped.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ABLATION, GRIDS, N_SEEDS, N_SEEDS_LODO, RUNS, TUNE_SEED, tune_name  # noqa: E402

MAX_FAILS = 2


def state(name):
    d = RUNS / name
    if (d / "DONE").exists():
        return "done"
    fails = len((d / "FAILED").read_text().split()) if (d / "FAILED").exists() else 0
    return "failed" if fails >= MAX_FAILS else ("retry" if fails else "todo")


def selected(arm):
    """Best tuning config of an arm by validation; None if tuning is not finished."""
    names = [tune_name(arm, p) for p in GRIDS[arm]]
    states = [state(n) for n in names]
    if any(s in ("todo", "retry") for s in states):
        return None
    best = None
    for n, p, s in zip(names, GRIDS[arm], states):
        if s != "done":
            continue
        v = json.load(open(RUNS / n / "summary.json"))["best_val_cell_f1"]
        if best is None or v > best[0]:
            best = (v, p, n)
    return best


def full_params(arm, p):
    """Fill dependent hyperparameters (arm c uses lr of selected a; arms f and g use LRs of selected d)."""
    p = dict(p)
    if arm == "c":
        sa = selected("a")
        if sa is None:
            return None
        p["lr"] = sa[1]["lr"]
    if arm == "f":
        sd = selected("d")
        if sd is None:
            return None
        p["lr_head"] = sd[1]["lr_head"]
    if arm == "g":
        sd = selected("d")
        if sd is None:
            return None
        p["lr_backbone"], p["lr_head"] = sd[1]["lr_backbone"], sd[1]["lr_head"]
    if arm == "dt":
        p["lr_temp"] = 0.0  # the temperature keeps its initial value tau = 1
    if arm == "dl":
        v = p.pop("lr_all")
        p.update(lr_backbone=v, lr_head=v, lr_curv=v, lr_temp=v)
    return p


def args_of(arm, p, seed, task="main"):
    s = f"--arm {ABLATION.get(arm, arm)} --seed {seed} --task {task}"
    for k, v in sorted(p.items()):
        s += f" --{k.replace('_', '-')} {v:g}"
    if arm in ("e", "f"):
        s += " --micro-batch 128"
    return s


def jobs():
    """Yield (name, args or None if blocked) in priority order."""
    for arm in ("a", "d", "b", "c"):
        for p in GRIDS[arm]:
            fp = full_params(arm, p)
            yield tune_name(arm, p), None if fp is None else args_of(arm, fp, TUNE_SEED)

    def seeds(arms, n, task="main", prefix="final"):
        for seed in range(1, n + 1):
            for arm in arms:
                sel = selected(arm)
                name = f"{prefix}_{task}_{arm}_s{seed}"
                if sel is None:
                    yield name, None
                else:
                    yield name, args_of(arm, full_params(arm, sel[1]), seed, task)

    yield from seeds(("a", "d"), N_SEEDS["a"])
    yield from seeds(("b", "c"), N_SEEDS["b"])
    yield from seeds(("a", "d"), N_SEEDS_LODO, "lodo_matek")
    yield from seeds(("a", "d"), N_SEEDS_LODO, "lodo_raabin")
    for arm in ("e", "f"):
        for p in GRIDS[arm]:
            fp = full_params(arm, p)
            yield tune_name(arm, p), None if fp is None else args_of(arm, fp, TUNE_SEED)
    yield from seeds(("e", "f"), N_SEEDS["e"])
    for p in GRIDS["g"]:  # (g) hyperbolic + hierarchical soft labels
        fp = full_params("g", p)
        yield tune_name("g", p), None if fp is None else args_of("g", fp, TUNE_SEED)
    yield from seeds(("g",), N_SEEDS["g"])
    yield from seeds(("a", "d"), 1, "random_image", prefix="control")  # image-level random split (control)
    for arm in ("dt", "dl"):  # ablation of model (d)
        for p in GRIDS[arm]:
            yield tune_name(arm, p), args_of(arm, full_params(arm, p), TUNE_SEED)
    yield from seeds(("dt", "dl"), N_SEEDS["d"])
    for p in GRIDS["h"]:  # linear head on the projection of the prototype heads (projection vs head of a and b)
        yield tune_name("h", p), args_of("h", full_params("h", p), TUNE_SEED)
    yield from seeds(("h",), N_SEEDS["h"])


def main():
    global RUNS
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="next", choices=["next", "status"])
    ap.add_argument("--runs-dir", default=str(RUNS))
    args = ap.parse_args()
    RUNS = Path(args.runs_dir)
    all_jobs = list(jobs())
    if args.cmd == "next":
        for name, job_args in all_jobs:
            if state(name) in ("todo", "retry") and job_args is not None:
                print(f"{name}|{job_args}")
                return
        pending = [n for n, _ in all_jobs if state(n) in ("todo", "retry")]
        print("DONE" if not pending else "BLOCKED " + " ".join(pending[:3]))
    else:
        for name, job_args in all_jobs:
            st = state(name)
            extra = ""
            if st == "done":
                s = json.load(open(RUNS / name / "summary.json"))
                t = s.get("test", s.get("test_in", {}))
                extra = f"val {s['best_val_cell_f1']:.4f} test_cell_f1 {t.get('cell', {}).get('macro_f1', float('nan')):.4f} ep {s['best_epoch']}/{s['epochs_run']}"
            print(f"{st:7s} {name:40s} {extra}")
        for arm in GRIDS:
            sel = selected(arm)
            if sel:
                print(f"selected {arm}: {sel[2]} (val {sel[0]:.4f})")


if __name__ == "__main__":
    main()
