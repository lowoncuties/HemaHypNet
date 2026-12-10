"""Definitions shared by several scripts: paths, classes, models (arms), seeds and tuning grids."""
import csv
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("WBC_DATA_ROOT", ROOT / "datasets" / "WBC_Our_dataset_extended"))
MANIFEST = ROOT / "data" / "manifest.csv"
SPLITS = ROOT / "splits"
RUNS = ROOT / "runs"                 # training outputs (train.py, run_all.sh; checkpoints and test outputs on Zenodo)
RESULTS = ROOT / "results"
RUN_RECORDS = RESULTS / "run_records"  # config.json, summary.json and epochs.csv of every run

# 14 classes = class folders of the dataset in sorted order (= label order of the manifest)
CLASSES = ["Basophil", "Blast", "Eosinophil", "Erythroblast", "Immature_wbc", "Lymphocyte", "Lymphocyte_atypical",
           "Metamyelocyte", "Monocyte", "Myeloblast", "Myelocyte", "Neutrophil", "Neutrophil_band", "Promyelocyte"]
DISPLAY = {"Immature_wbc": "Immature WBC", "Lymphocyte_atypical": "Atypical lymphocyte",
           "Neutrophil_band": "Band neutrophil"}


def display(cls):
    return DISPLAY.get(cls, cls)


def dataset_of(source):
    """Source dataset of a manifest row: "other" (numeric file names) is the Raabin-WBC Test-B subset."""
    return "raabin" if source == "other" else source


def load_manifest():
    return list(csv.DictReader(open(MANIFEST)))


ARMS = {  # model -> (backbone, head, loss)
    "a": ("resnet18", "linear", "ce"),
    "b": ("resnet18", "euclid_proto", "ce"),
    "c": ("resnet18", "linear", "soft"),
    "d": ("resnet18", "hyperbolic", "ce"),
    "e": ("convnext_t", "linear", "ce"),
    "f": ("convnext_t", "hyperbolic", "ce"),
    "g": ("resnet18", "hyperbolic", "soft"),  # hyperbolic head + hierarchical soft labels
    "h": ("resnet18", "linear_clip", "ce"),  # linear head on the projection of the prototype heads
}
ARM_LABEL = {"a": "Euclidean, linear head", "b": "Euclidean, prototype head",
             "c": "Euclidean, hierarchical soft labels", "d": "Hyperbolic, prototype head",
             "e": "Euclidean, linear head", "f": "Hyperbolic, prototype head",
             "g": "Hyperbolic, hierarchical soft labels", "h": "Euclidean, linear head, prototype projection"}
BACKBONE_LABEL = {"resnet18": "ResNet-18", "convnext_t": "ConvNeXt-T"}
PAPER_ORDER = "abcdgef"  # row order of the manuscript tables
ABLATION = {"dt": "d", "dl": "d"}  # optimiser variants of model (d) -> network they train (Supplementary Table S7)

TUNE_SEED = 100
N_SEEDS = {"a": 5, "b": 5, "c": 5, "d": 5, "e": 5, "f": 5, "g": 5, "h": 5}  # final seeds 1..n, main task
N_SEEDS_LODO = 3  # cross-source (leave-one-dataset-out) runs of models a and d

GRIDS = {  # tuning grids (Supplementary Table S2); dependent hyperparameters are filled in plan.py
    "a": [{"lr": v} for v in (1e-4, 2e-4, 5e-4, 1e-3)],
    "b": [{"lr_backbone": b, "lr_head": h} for b in (5e-5, 1e-4) for h in (3e-3, 5e-3)],
    "d": [{"lr_backbone": b, "lr_head": h} for b in (5e-5, 1e-4) for h in (3e-3, 5e-3)],
    "c": [{"beta": v} for v in (1.0, 2.0, 4.0, 8.0)],          # lr taken from selected (a)
    "e": [{"lr": v} for v in (5e-5, 1e-4)],
    "f": [{"lr_backbone": v} for v in (5e-5, 1e-4)],            # lr_head taken from selected (d)
    "g": [{"beta": v} for v in (1.0, 2.0, 4.0, 8.0)],          # lr_backbone, lr_head from selected (d)
    # ablation of the hyperbolic model (d): both variants train the (d) network with changed optimiser settings
    "dt": [{"lr_backbone": b, "lr_head": h} for b in (5e-5, 1e-4) for h in (3e-3, 5e-3)],  # temperature fixed at 1
    "dl": [{"lr_all": v} for v in (1e-4, 2e-4, 5e-4, 1e-3)],   # one learning rate for all parameters
    "h": [{"lr": v} for v in (1e-4, 2e-4, 5e-4, 1e-3)],         # model h: grid of (a)
}


def tune_name(arm, params):
    """Run name of a tuning run, e.g. tune_d_lr_backbone0.0001_lr_head0.005."""
    return f"tune_{arm}_" + "_".join(f"{k}{v:g}" for k, v in sorted(params.items()))
