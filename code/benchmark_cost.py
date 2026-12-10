#!/usr/bin/env python3
"""Controlled computational-cost benchmark (Supplementary Table S3).

All seven models, one after another, on one otherwise idle GPU, with GPU-resident synthetic input so that the
measurement excludes data loading and is not affected by CPU load from other processes on the server.

Every timed unit is bracketed by CUDA synchronisation and the MEDIAN over units is reported, because the host CPU
is shared and occasional descheduling of the Python thread inflates single measurements (mostly at batch 1).
Training: the training step of train.py (fp16 autocast backbone, fp32 heads, channels_last, AdamW, GradScaler,
batch 256; ConvNeXt-T as two micro-batches of 128), 10 warm-up and 30 timed optimizer steps.
Epoch time = training images / training throughput + validation images / inference throughput (batch 256).
Inference: the seed-1 checkpoint in eval mode with fp16 autocast; batch 256 (5 warm-up, 30 timed batches) and
batch 1 (20 warm-up, 500 timed images). Peak inference memory = torch.cuda.max_memory_allocated during the timed
batch-256 inference, reset after warm-up so that one-off cuDNN autotuning workspaces are excluded.

Needs the seed-1 runs final_main_<arm>_s1 (config.json, best.pt) in --runs-dir. Memory columns are in GiB (2**30 bytes).
Writes <out>/benchmark_cost.csv. Usage: CUDA_VISIBLE_DEVICES=<gpu> python code/benchmark_cost.py [--runs-dir runs]
"""
import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARMS, CLASSES, RESULTS, RUNS  # noqa: E402
from models import Net  # noqa: E402
from tree import TREE_MAIN, distance_matrix  # noqa: E402

K = len(CLASSES)
WARM_TRAIN, STEPS_TRAIN = 10, 30
WARM_256, BATCHES_256 = 5, 30
WARM_1, IMAGES_1 = 20, 500
GB = 1024 ** 3  # the *_mem_GB columns are in GiB (2**30 bytes)


def synced(fn, n):
    """Median wall time (s) of n calls of fn, each bracketed by CUDA synchronisation."""
    times = []
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def bench(arm, dev, runs_dir):
    cfg = json.load(open(runs_dir / f"final_main_{arm}_s1" / "config.json"))
    backbone, head, loss_kind = ARMS[arm]
    n_train, n_val = cfg["sizes"]["train"], cfg["sizes"]["val"]
    micro = cfg.get("micro_batch") or cfg["batch"]
    accum = cfg["batch"] // micro

    # training step
    torch.manual_seed(0)
    model = Net(backbone, head, K).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.param_groups(cfg["lr"], cfg["lr_backbone"], cfg["lr_head"], cfg["lr_curv"],
                                               cfg["lr_temp"], cfg["weight_decay"]))
    scaler = torch.amp.GradScaler()
    soft = None
    if loss_kind == "soft":
        D = torch.tensor(distance_matrix(cfg["classes"], TREE_MAIN), dtype=torch.float32)
        soft = torch.softmax(-cfg["beta"] * D, dim=1).to(dev)
    x = torch.randn(micro, 3, 224, 224, device=dev).contiguous(memory_format=torch.channels_last)
    y = torch.randint(0, K, (micro,), device=dev)
    model.train()

    def step():
        for _ in range(accum):
            with torch.autocast("cuda", dtype=torch.float16):
                logits, _ = model(x)
            loss = F.cross_entropy(logits, y) if soft is None else -(soft[y] * F.log_softmax(logits, 1)).sum(1).mean()
            scaler.scale(loss / accum).backward()
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)

    torch.cuda.reset_peak_memory_stats()
    synced(step, WARM_TRAIN)
    t = synced(step, STEPS_TRAIN)
    train_ips = cfg["batch"] / t
    train_mem = torch.cuda.max_memory_allocated() / GB
    del opt, scaler, x, y
    model.zero_grad(set_to_none=True)

    # inference with the seed-1 checkpoint
    sd = torch.load(runs_dir / f"final_main_{arm}_s1" / "best.pt", map_location=dev, weights_only=False)["state_dict"]  # own checkpoint (contains the run config)
    model.load_state_dict(sd)
    model.eval()
    torch.cuda.empty_cache()
    with torch.no_grad():
        xb = torch.randn(256, 3, 224, 224, device=dev).contiguous(memory_format=torch.channels_last)
        x1 = xb[:1].contiguous(memory_format=torch.channels_last)

        def infer(inp):
            with torch.autocast("cuda", dtype=torch.float16):
                logits, _ = model(inp)
            return F.softmax(logits.float(), 1)

        synced(lambda: infer(xb), WARM_256)
        torch.cuda.reset_peak_memory_stats()
        t256 = synced(lambda: infer(xb), BATCHES_256)
        infer_mem = torch.cuda.max_memory_allocated() / GB
        synced(lambda: infer(x1), WARM_1)
        t1 = synced(lambda: infer(x1), IMAGES_1)
    ms256 = 1000 * t256 / 256
    epoch_min = (n_train / train_ips + n_val * ms256 / 1000) / 60
    del model, sd, xb, x1
    torch.cuda.empty_cache()
    return {"model": arm, "backbone": backbone, "train_img_per_s": f"{train_ips:.1f}", "epoch_min": f"{epoch_min:.3f}",
            "train_peak_mem_GB": f"{train_mem:.3f}", "infer_ms_b256": f"{ms256:.4f}",
            "infer_ms_b1": f"{1000 * t1:.3f}", "infer_mem_GB": f"{infer_mem:.3f}",
            "gpu": torch.cuda.get_device_name(dev), "torch": torch.__version__}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(RUNS))
    ap.add_argument("--out", default=str(RESULTS))
    args = ap.parse_args()
    dev = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True
    out = []
    for arm in "abcdgef":
        r = bench(arm, dev, Path(args.runs_dir))
        print(r, flush=True)
        out.append(r)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with open(Path(args.out) / "benchmark_cost.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
