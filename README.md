# Hyperbolic prototype-based classification of white blood cells and hematopoietic cell states in peripheral blood smears

This repository contains the source code, data split, run records and analysis outputs associated with the manuscript:

Jochymek L., Vašinková M., Gajdoš P.  
**Hyperbolic prototype-based classification of white blood cells and hematopoietic cell states in peripheral blood smears.**  
(2026)

Release v0.2.0 contains the code and results of the revised manuscript; release v0.1.0 contains the code of the original submission.

---

## 1. Overview

The study compares a hyperbolic prototype classifier (Poincaré ball with learnable curvature) with Euclidean classifiers for 14 classes of white blood cells and hematopoietic cell states, using a specimen-aware grouped split in which all images of a cell, slide or smear stay in one subset.

All models are trained with the same protocol and hyperparameters are selected on the validation set:

| Model | Backbone | Classifier | Loss |
| --- | --- | --- | --- |
| (a) | ResNet-18 | Euclidean, linear head | cross-entropy |
| (b) | ResNet-18 | Euclidean, prototype head | cross-entropy |
| (c) | ResNet-18 | Euclidean, linear head | hierarchical soft labels |
| (d) | ResNet-18 | Hyperbolic, prototype head | cross-entropy |
| (g) | ResNet-18 | Hyperbolic, prototype head | hierarchical soft labels |
| (e) | ConvNeXt-Tiny | Euclidean, linear head | cross-entropy |
| (f) | ConvNeXt-Tiny | Hyperbolic, prototype head | cross-entropy |

Two variants of model (d), with the temperature fixed at 1 and with one learning rate for all parameters, ablate the learnable temperature and the separate learning rates. Model (h), a linear classifier on the projection of the prototype heads, separates the projection from the classifier head between models (a) and (b) (Supplementary Table S7).

The repository provides:

- the image manifest and the specimen-aware split used in all experiments, and the script that builds them
- one training script for all models and the experiment plan (tuning grids, seeds, selection on validation)
- the analysis scripts (paired bootstrap, hierarchy analyses, cost benchmark)
- the scripts that generate all tables and Figs. 3 and 4 of the manuscript
- the analysis outputs and the records (configuration, per-epoch log, summary) of all 100 runs

---

## 2. Dataset

The study uses a curated dataset merged from three public sources: AML-Cytomorphology_LMU (Matek et al.), Raabin-WBC (Kouzehkanan et al.) and the multi-focus WBC dataset (Park et al.). It contains 129,173 images of 44,402 unique cells in 14 classes.

**IMPORTANT:**  
The curated dataset is publicly available at Zenodo. The version used in this study: **TBD (DOI of the new version)**. Original version: https://doi.org/10.5281/zenodo.19126698

The dataset is a derived work based on public sources. Users must comply with the original licences and terms of use of the AML-Cytomorphology dataset, the Raabin-WBC dataset and the multi-focus WBC dataset. Image data are not stored in this Git repository.

### Expected dataset layout

```text
datasets/WBC_Our_dataset_extended/
  Basophil/  Blast/  Eosinophil/  Erythroblast/  Immature_wbc/  Lymphocyte/  Lymphocyte_atypical/
  Metamyelocyte/  Monocyte/  Myeloblast/  Myelocyte/  Neutrophil/  Neutrophil_band/  Promyelocyte/
```

This is the default location; set `WBC_DATA_ROOT` to use another one. Images are addressed through `data/manifest.csv` (relative path, class, source dataset, cell and specimen group of every image).

---

## 3. System Requirements

- Python 3.13.7 with PyTorch 2.6.0 (CUDA 11.8), torchvision 0.21.0, Geoopt 0.5.1, NumPy, SciPy, scikit-learn, Pillow and Matplotlib; exact versions in `requirements.txt`
- one NVIDIA GPU for training (all reported runs used one 32 GB NVIDIA V100; peak memory per model in Supplementary Table S3)
- the analysis, table and figure scripts run on CPU
- optional: 25.6 GB of fast storage (e.g. a RAM disk) for the image cache

---

## 4. Repository Structure

- `code/common.py`  
  Shared definitions: paths, classes, models (a)–(g), seeds and tuning grids.

- `code/make_split.py`  
  Builds `data/manifest.csv` and the specimen-aware split files in `splits/`.

- `code/build_cache.py`  
  Optional image cache for faster data loading (identical pixels to decoding from disk).

- `code/models.py`, `code/tree.py`  
  Backbones, linear / Euclidean prototype / hyperbolic prototype heads; lineage trees and tree distances.

- `code/train.py`  
  Training and testing of one run (all models, same protocol).

- `code/plan.py`, `run_all.sh`  
  Experiment plan (all runs in order, hyperparameter selection on validation) and a loop that trains them one after another.

- `code/analyze.py`, `code/rho_bootstrap.py`, `code/ablation.py`, `code/benchmark_cost.py`  
  Analysis of the saved test outputs, the ablations (Supplementary Table S7) and the computational-cost benchmark.

- `code/make_tables.py`, `code/make_figures.py`  
  LaTeX table rows and Figs. 3 and 4 of the manuscript.

- `data/manifest.csv`, `splits/`  
  Image manifest, specimen-aware split (`specimen_v1.json`, counts in `specimen_v1_counts.csv`) and the image-level random split of the control experiment (`random_image_v1.json`).

- `results/`  
  Analysis outputs (CSV) and `run_records/<run>/` with `config.json`, `summary.json` and `epochs.csv` of every run.

- `docs/reproducibility.md`  
  Protocol details, mapping of runs to tables and figures, split checks, determinism, Git vs Zenodo contents.

- `CITATION.cff`, `LICENSE`, `requirements.txt`

---

## 5. Reproducing the Experiments

All commands are run from the repository root.

### Step 1 – Obtain the dataset

Download the curated dataset from Zenodo (Section 2) and place it at `datasets/WBC_Our_dataset_extended/`, or set `WBC_DATA_ROOT`.

### Step 2 – Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 3 – (Optional) Rebuild the split

The split used in the study is included (`data/manifest.csv`, `splits/`). Rebuilding it needs `slide_number.csv` and `labels.csv` of the original multi-focus WBC release:

```bash
python code/make_split.py --mf-root datasets/multi-focus-wbc-dataset --out new_split
```

See `docs/reproducibility.md` (Section 5) for how to compare the result with the included files.

### Step 4 – (Optional) Build the image cache

```bash
python code/build_cache.py --cache-dir /dev/shm/hemahypnet_cache --workers 16
```

### Step 5 – Train all models

```bash
CUDA_VISIBLE_DEVICES=0 bash run_all.sh --cache-dir /dev/shm/hemahypnet_cache
```

`run_all.sh` asks `code/plan.py` for the next run, trains it into `runs/<run>/` and repeats until all runs are finished (tuning runs first; final seeds use the configuration selected on validation). Finished runs are skipped, so the script can be restarted. Without `--cache-dir`, images are decoded from `WBC_DATA_ROOT`. `python code/plan.py status` lists all runs and the selected configurations. A single run, e.g. model (d) with seed 1:

```bash
python code/train.py --run-dir runs/final_main_d_s1 --arm d --seed 1 --task main \
  --lr-backbone 0.0001 --lr-head 0.005 --workers 48
```

### Step 6 – (Alternative to Step 5) Use the published runs

```bash
cp -r results/run_records runs    # runs/ must not exist yet
```

Then download the checkpoints and test outputs from Zenodo (**DOI TBD**) and extract them into `runs/<run>/`.

### Step 7 – Analyse the runs

```bash
python code/analyze.py          # results/*.csv except the three below
python code/rho_bootstrap.py    # results/rho_deltas.csv
python code/ablation.py         # results/ablation.csv, results/ablation_deltas.csv
CUDA_VISIBLE_DEVICES=0 python code/benchmark_cost.py   # results/benchmark_cost.csv (GPU)
```

### Step 8 – Generate the tables and figures

```bash
python code/make_tables.py      # tables/*_rows.tex
python code/make_figures.py     # figures/fig3a_euclidean_pca.pdf, fig3b_hyperbolic_disk.pdf, fig4_confusion.pdf
```

`make_tables.py` and Fig. 4 need only the files in this repository; Fig. 3 needs the test outputs of the seed-1 runs of models (a) and (d).

---

## 6. Outputs and Results

Each run writes to `runs/<run>/`:

```text
config.json    arguments, model, class list, set sizes, software and GPU
epochs.csv     per-epoch training loss, validation metrics, learning rate, curvature and temperature
summary.json   best epoch, test metrics (image and cell level), cost, learned curvature, temperature, prototypes
best.pt        checkpoint with the best cell-level validation macro-F1
test.npz       test outputs: manifest indices, labels, probabilities, embeddings (test_in.npz, test_cross.npz for cross-source runs)
```

`results/` contains the outputs of the analysis scripts, e.g. `main_table.csv` (Table 2), `paired_deltas.csv` and `rho_deltas.csv` (paired differences), `per_class.csv`, `per_source.csv`, `cross_source.csv`, `hierarchy_alt_tree.csv`, `image_level.csv`, `cost.csv`, `benchmark_cost.csv`, `control_random_split.csv` and `confusion_<model>.csv`.

Cell-level test results (`results/main_table.csv`; mean ± SD over five seeds):

| Model | Macro-F1 | Accuracy | ρ_tree (centroids) |
| --- | --- | --- | --- |
| (a) Euclidean, linear head, ResNet-18 | 0.730 ± 0.033 | 0.891 ± 0.011 | 0.131 ± 0.077 |
| (b) Euclidean, prototype head, ResNet-18 | 0.733 ± 0.016 | 0.890 ± 0.006 | 0.220 ± 0.015 |
| (c) Euclidean, hierarchical soft labels, ResNet-18 | 0.737 ± 0.015 | 0.895 ± 0.007 | 0.468 ± 0.059 |
| (d) Hyperbolic, prototype head, ResNet-18 | 0.732 ± 0.017 | 0.883 ± 0.009 | 0.242 ± 0.030 |
| (g) Hyperbolic, hierarchical soft labels, ResNet-18 | 0.731 ± 0.013 | 0.886 ± 0.008 | 0.230 ± 0.030 |
| (e) Euclidean, linear head, ConvNeXt-Tiny | 0.819 ± 0.007 | 0.934 ± 0.001 | 0.142 ± 0.051 |
| (f) Hyperbolic, prototype head, ConvNeXt-Tiny | 0.815 ± 0.014 | 0.934 ± 0.004 | 0.262 ± 0.014 |

---

## 7. Reproducibility Features

- One training script and one protocol for all models; hyperparameters selected on validation by `code/plan.py`
- Fixed, versioned split with leakage checks (no group or cell in more than one subset)
- Seeded runs (`random`, NumPy, PyTorch, data loader); every run records its full configuration
- Deterministic analysis scripts that reproduce `results/` byte for byte from the saved test outputs
- Table rows of the manuscript generated from the files in this repository
- Exact package versions in `requirements.txt`

Retraining is not bit-exact because cuDNN autotuning and non-deterministic GPU kernels were used; details in `docs/reproducibility.md`.

### Methodology mapping to the manuscript

- **Datasets and data partitioning:** `code/make_split.py`, `data/manifest.csv`, `splits/`
- **Models (a)–(g):** `code/models.py`, `code/common.py`
- **Training protocol and hyperparameter selection:** `code/train.py`, `code/plan.py`, `run_all.sh`
- **Lineage tree and hierarchy analyses:** `code/tree.py`, `code/analyze.py`, `code/rho_bootstrap.py`
- **Ablations (temperature and learning rates of model (d); projection versus head, model (h)):** `code/plan.py`, `code/ablation.py`
- **Model evaluation and statistical analysis:** `code/analyze.py`
- **Computational cost:** `code/benchmark_cost.py`, `results/cost.csv`
- **Tables and figures:** `code/make_tables.py`, `code/make_figures.py`

---

## 8. Funding

This work was supported by the Center for Artificial Intelligence and Quantum Computing in System Brain Research (CLARA) (101136607-02), the project “Research Platform for Digital Transformation and Society 5.0” (CZ.02.01.01/00/23\_021/0012599), the Internal Grant Agency of VSB-TUO, Processing and Advanced Analysis of Biomedical Data XI of the Czech Republic (SP2026/008).

---

## 9. Citation

If you use this code, please cite the manuscript:

Jochymek L., Vašinková M., Gajdoš P. Hyperbolic prototype-based classification of white blood cells and hematopoietic cell states in peripheral blood smears. (2026). DOI: TBD

Software citation metadata are provided in `CITATION.cff`.

---

## 10. License

This software is distributed under the MIT License. See the `LICENSE` file for details.

---

## 11. Disclaimer

This work is intended for research purposes only. Predictions produced by these models must not be used for clinical decision-making without appropriate regulatory validation and clinical assessment.
