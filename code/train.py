#!/usr/bin/env python3
"""Unified trainer for all models (identical protocol for every arm).

Protocol: AdamW (weight decay on backbone/projection/linear classifier), batch 256, max 30 epochs; the LR is
halved when the cell-level validation macro-F1 has not improved for 4 consecutive epochs (ReduceLROnPlateau,
patience 3); early stop after 7 epochs without improvement; the best-validation checkpoint is tested.
The backbone runs under float16 autocast with gradient scaling; the classifier heads are computed in float32.

Images are resized to 257 px (shorter side), either on the fly from WBC_DATA_ROOT or read from an image cache
built by build_cache.py (--cache-dir); both give identical pixels.

Outputs in --run-dir: config.json, epochs.csv, best.pt, <test set>.npz (manifest idx, labels, probs,
embeddings), summary.json, DONE.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARMS, DATA_ROOT, SPLITS, dataset_of, load_manifest  # noqa: E402
from models import Net  # noqa: E402
from tree import TREE_MAIN, distance_matrix  # noqa: E402

LODO_CLASSES = ["Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
RESIZE = transforms.Resize(int(224 * 1.15))


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--arm", choices=sorted(ARMS), required=True)
    ap.add_argument("--task", default="main", choices=["main", "lodo_matek", "lodo_raabin", "random_image"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lr", type=float, default=5e-4, help="single LR (linear-head arms)")
    ap.add_argument("--lr-backbone", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=5e-3)
    ap.add_argument("--lr-curv", type=float, default=3e-3)
    ap.add_argument("--lr-temp", type=float, default=3e-3)
    ap.add_argument("--beta", type=float, default=None, help="soft-label sharpness (arms c and g)")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--micro-batch", type=int, default=None, help="gradient accumulation micro-batch")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--plateau-patience", type=int, default=3)
    ap.add_argument("--stop-patience", type=int, default=7)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cache-dir", default=None, help="image cache written by build_cache.py (default: decode from "
                                                      "WBC_DATA_ROOT)")
    return ap.parse_args()


class Images(Dataset):
    def __init__(self, rows, labels, tf, cache_dir=None):
        self.rows, self.labels, self.tf = rows, labels, tf
        self.cache = Path(cache_dir) if cache_dir else None
        self.pixels = None
        if self.cache:
            self.index = np.load(self.cache / "index.npy")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        g = int(self.rows[i]["idx"])
        if self.cache:
            if self.pixels is None:  # open lazily in each worker (shared page cache, no copy)
                self.pixels = np.load(self.cache / "pixels.npy", mmap_mode="r")
            o, h, w = self.index[g]
            im = Image.fromarray(np.asarray(self.pixels[o:o + h * w * 3]).reshape(h, w, 3))
        else:
            with Image.open(DATA_ROOT / self.rows[i]["relpath"]) as f:
                im = RESIZE(f.convert("RGB"))
        return self.tf(im), self.labels[i], i


def build_data(task):
    rows = load_manifest()
    split_name = "random_image_v1" if task == "random_image" else "specimen_v1"
    split = json.load(open(SPLITS / f"{split_name}.json"))
    classes = sorted({r["cls"] for r in rows})
    if task.startswith("lodo"):
        src, other = ("matek", "raabin") if task == "lodo_matek" else ("raabin", "matek")
        classes = LODO_CLASSES
        keep = lambda r, s: r["cls"] in classes and dataset_of(r["source"]) == s  # noqa: E731
        sets = {"train": [int(i) for i in split["train"] if keep(rows[int(i)], src)],
                "val": [int(i) for i in split["val"] if keep(rows[int(i)], src)],
                "test_in": [int(i) for i in split["test"] if keep(rows[int(i)], src)],
                "test_cross": [int(r["idx"]) for r in rows if keep(r, other)]}
    else:
        sets = {k: [int(i) for i in split[k]] for k in ("train", "val", "test")}
    cidx = {c: j for j, c in enumerate(classes)}
    return rows, classes, cidx, sets


def make_loader(rows, idx, cidx, tf, args, shuffle, gen=None):
    sub = [rows[i] for i in idx]
    ds = Images(sub, [cidx[r["cls"]] for r in sub], tf, args.cache_dir)
    return DataLoader(ds, batch_size=args.micro_batch or args.batch, shuffle=shuffle, num_workers=args.workers,
                      pin_memory=True, drop_last=False, persistent_workers=True, prefetch_factor=4,
                      generator=gen, worker_init_fn=lambda w: np.random.seed((args.seed * 1000 + w) % 2**32))


_MEAN_STD = {}


def to_input(x, device):
    """uint8 NCHW -> normalised float32 channels_last (= ToTensor + Normalize)."""
    if device not in _MEAN_STD:
        _MEAN_STD[device] = (torch.tensor(MEAN, device=device).view(1, 3, 1, 1),
                             torch.tensor(STD, device=device).view(1, 3, 1, 1))
    mean, std = _MEAN_STD[device]
    x = x.to(device, non_blocking=True).float().div_(255.0)
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, embs, order = [], [], []
    for x, _, i in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            logits, z = model(to_input(x, device))
        probs.append(F.softmax(logits.float(), 1).cpu()); embs.append(z.float().cpu()); order.append(i)
    return torch.cat(probs).numpy(), torch.cat(embs).numpy(), torch.cat(order).numpy()


def cell_level(probs, labels, cell_ids):
    """Average probabilities over the images of each cell."""
    groups = defaultdict(list)
    for j, c in enumerate(cell_ids):
        groups[c].append(j)
    keys = sorted(groups)
    p = np.stack([probs[groups[c]].mean(0) for c in keys])
    y = np.array([labels[groups[c][0]] for c in keys])
    return p, y


def metrics(probs, y, K):
    pred = probs.argmax(1)
    return {"macro_f1": float(f1_score(y, pred, average="macro", labels=list(range(K)), zero_division=0)),
            "accuracy": float(accuracy_score(y, pred)),
            "macro_recall": float(recall_score(y, pred, average="macro", labels=list(range(K)), zero_division=0)),
            "n": int(len(y))}


def evaluate(model, loader, idx, rows, cidx, device, K):
    probs, embs, order = predict(model, loader, device)
    gidx = np.array(idx)[order]
    labels = np.array([cidx[rows[i]["cls"]] for i in gidx])
    cells = [rows[i]["cell_id"] for i in gidx]
    pc, yc = cell_level(probs, labels, cells)
    return {"image": metrics(probs, labels, K), "cell": metrics(pc, yc, K)}, (gidx, labels, probs, embs)


def main():
    args = parse()
    run = Path(args.run_dir); run.mkdir(parents=True, exist_ok=True)
    for f in ("DONE", "summary.json"):
        (run / f).unlink(missing_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    backbone, head, loss_kind = ARMS[args.arm]
    if loss_kind == "soft" and args.beta is None:
        raise SystemExit("arms c and g need --beta")
    rows, classes, cidx, sets = build_data(args.task)
    K = len(classes)
    # Resize(257) is applied in Images (from the cache or on the fly); the rest of the pipeline follows here.
    # Workers return uint8 tensors; ToTensor (/255) and Normalize are applied on the GPU in to_input().
    tf_train = transforms.Compose([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
                                   transforms.PILToTensor()])
    tf_eval = transforms.Compose([transforms.CenterCrop(224), transforms.PILToTensor()])
    gen = torch.Generator(); gen.manual_seed(args.seed)
    train_loader = make_loader(rows, sets["train"], cidx, tf_train, args, True, gen)
    eval_loaders = {k: make_loader(rows, v, cidx, tf_eval, args, False) for k, v in sets.items() if k != "train"}

    model = Net(backbone, head, K).to(device).to(memory_format=torch.channels_last)
    scaler = torch.amp.GradScaler()
    opt = torch.optim.AdamW(model.param_groups(args.lr, args.lr_backbone, args.lr_head, args.lr_curv,
                                               args.lr_temp, args.weight_decay))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=args.plateau_patience)
    soft_targets = None
    if loss_kind == "soft":
        D = torch.tensor(distance_matrix(classes, TREE_MAIN), dtype=torch.float32)
        soft_targets = torch.softmax(-args.beta * D, dim=1).to(device)  # row y: q_j ∝ exp(-beta d(y, j))
    accum = max(1, args.batch // (args.micro_batch or args.batch))
    n_params = sum(p.numel() for p in model.parameters())
    cfg = {**vars(args), "backbone": backbone, "head": head, "loss": loss_kind, "classes": classes,
           "n_params": n_params, "n_head_params": sum(p.numel() for p in model.head.parameters()),
           "sizes": {k: len(v) for k, v in sets.items()}, "torch": torch.__version__, "accum_steps": accum,
           "gpu": torch.cuda.get_device_name(0)}
    json.dump(cfg, open(run / "config.json", "w"), indent=1)

    best, best_state, bad, log = -1.0, None, 0, []
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); tot, n = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for b, (x, y, _) in enumerate(train_loader):
            x = to_input(x, device)
            y = y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits, _ = model(x)  # heads run in fp32 (see Net.forward)
            if soft_targets is None:
                loss = F.cross_entropy(logits, y)
            else:
                loss = -(soft_targets[y] * F.log_softmax(logits, 1)).sum(1).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch} batch {b}")
            scaler.scale(loss / accum).backward()
            if (b + 1) % accum == 0:
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            tot += loss.item() * len(y); n += len(y)
        train_time = time.time() - t0
        val, _ = evaluate(model, eval_loaders["val"], sets["val"], rows, cidx, device, K)
        vf1 = val["cell"]["macro_f1"]
        sched.step(vf1)
        extra = {}
        if head == "hyperbolic":
            extra["c"] = float(model.head.c())
        if head in ("euclid_proto", "hyperbolic"):
            extra["tau"] = float(model.head.tau())
        row = {"epoch": epoch, "train_loss": tot / max(n, 1), "val_cell_f1": vf1, "val_cell_acc": val["cell"]["accuracy"],
               "val_image_f1": val["image"]["macro_f1"], "lr0": opt.param_groups[0]["lr"],
               "train_time_s": train_time, "epoch_time_s": time.time() - t0, **extra}
        log.append(row); print(json.dumps(row), flush=True)
        with open(run / "epochs.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(log[-1])); w.writeheader(); w.writerows(log)
        if vf1 > best:
            best, bad, best_epoch = vf1, 0, epoch
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= args.stop_patience:
                break
    peak_train_mem = torch.cuda.max_memory_allocated()
    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "config": cfg, "best_epoch": best_epoch}, run / "best.pt")

    summary = {"best_epoch": best_epoch, "epochs_run": len(log), "best_val_cell_f1": best,
               "peak_train_mem_bytes": peak_train_mem, "n_params": n_params,
               "mean_epoch_time_s": float(np.mean([r["epoch_time_s"] for r in log])),
               "mean_train_time_s": float(np.mean([r["train_time_s"] for r in log]))}
    if head == "hyperbolic":
        summary["c"] = float(model.head.c())
    if head in ("euclid_proto", "hyperbolic"):
        summary["tau"] = float(model.head.tau())
    for name in [k for k in sets if k.startswith("test")]:
        res, (gidx, labels, probs, embs) = evaluate(model, eval_loaders[name], sets[name], rows, cidx, device, K)
        summary[name] = res
        np.savez_compressed(run / f"{name}.npz", idx=gidx, labels=labels, probs=probs.astype(np.float32),
                            emb=embs.astype(np.float16))
    if head in ("euclid_proto", "hyperbolic"):
        summary["prototypes"] = model.head.proto_tan.detach().cpu().tolist()
    json.dump(summary, open(run / "summary.json", "w"), indent=1)
    print("SUMMARY", json.dumps({k: v for k, v in summary.items() if k != "prototypes"}), flush=True)
    (run / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))


if __name__ == "__main__":
    main()
