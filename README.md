# Label-Efficient Retinal Image Classification Using Contrastive Self-Supervised Learning

Controlled **ResNet-18** benchmark evaluating whether in-domain **SimCLR** self-supervised pretraining on unlabeled retinal OCT scans reduces labeled-data requirements compared with **Random Initialization** and **ImageNet Pretraining**. Designed for consumer GPUs (`4–6 GB VRAM`) using two-pass **GradCache NT-Xent**, memory-mapped `uint8` storage, and strict validation/test isolation.

![Python](https://img.shields.io/badge/Python-3.10%2B-1B365D?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20AMP-EE4C2C?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Metrics%20%26%20Splits-F7931E?style=flat-square)
![NumPy](https://img.shields.io/badge/NumPy-uint8%20mmap-013243?style=flat-square)
![Matplotlib](https://img.shields.io/badge/Matplotlib%20%26%20Seaborn-300%20DPI-11557C?style=flat-square)

---

## Project Overview

| Dimension | Specification |
|---|---|
| **Dataset** | `OCTMNIST` (MedMNIST v2, CC BY 4.0; derived from Kermany et al., 2018) |
| **Number of Images** | `109,309` (`97,477` train · `10,832` val · `1,000` test) |
| **Classes** | `4` (`CNV`, `DME`, `Drusen`, `Normal`; ~`5.94:1` train imbalance → **Macro-F1** primary) |
| **Model Backbone** | `ResNet-18` (`512`-dim feature representation) |
| **Pretraining Methods** | `Scratch` (Random Init) · `ImageNet` (`IMAGENET1K_V1`) · `SimCLR` (NT-Xent, `τ = 0.2`) |
| **Label Budgets** | `1%` (`974`), `5%` (`4,873`), `10%` (`9,747`), `25%` (`24,369`), `50%` (`48,738`), `100%` (`97,477`) |
| **Random Seeds** | `42`, `123`, `456` (`3 × 6 × 3 = 54` planned training runs) |
| **Experiment Status** | **Pilot (`pilot_28`) in progress:** `1/3` SimCLR aug (`aug_v1`, 15/15 epochs) & `2/54` fine-tune runs (`scratch_b1_s42`, `imagenet_b1_s42`) completed; `52/54` pending; `test` untouched |

---

## Sample Retinal OCT Images

<p align="center">
  <img src="docs/images/dataset_overview.png" alt="OCTMNIST four-class overview showing CNV, DME, Drusen, and Normal retinal B-scans" width="95%">
</p>

- **CNV (Choroidal Neovascularization, `n = 33,484` train):** Abnormal blood vessel growth beneath the retina causing subretinal fluid and layer disruption.
- **DME (Diabetic Macular Edema, `n = 10,213` train):** Intraretinal fluid accumulation and macular thickening.
- **Drusen (`n = 7,754` train):** Extracellular deposits beneath the retinal pigment epithelium (minority class, ~`6×` fewer scans than `Normal`).
- **Normal (`n = 46,026` train):** Intact, healthy retinal layer architecture.

---

## Research Problem

Expert clinical annotation of retinal OCT B-scans is slow, expensive, and scarce, whereas hospitals accumulate large archives of unlabeled scans. **Self-supervised contrastive learning (SimCLR)** offers a potential way to learn domain-specific retinal representations from unlabeled scans before fine-tuning on limited labels—yet its actual label savings over `ImageNet` transfer and `Scratch` baselines are rarely quantified under controlled, leakage-free protocols on imbalanced OCT data.

---

## System Architecture

<p align="center">
  <img src="docs/images/system_architecture.png" alt="Six-phase system architecture diagram enforcing strict train, validation, and test isolation" width="98%">
</p>

1. **Phase 1 — Data Acquisition:** Downloads `OCTMNIST` (`109,309` scans) and caches official `train`, `val`, and `test` splits as `uint8` `.npy` arrays.
2. **Phase 2 — Data Preparation:** Runs MD5 duplicate auditing, OCT-safe augmentations (no vertical flips), and deterministic stratified sampling (`splits.json`).
3. **Phase 3 — Model Initialization:** Branches into `Random Init`, `ImageNet`, and label-free `SimCLR` pretraining (`GradCache 64 → 256`).
4. **Phase 4 — Downstream Training:** Fine-tunes `54` runs (`6` budgets × `3` seeds × `3` inits) with checkpointing (`--resume`) and `val_macro_f1` early stopping.
5. **Phase 5 — Model Evaluation:** Single-pass evaluation on the untouched `1,000`-scan `test` split plus validation-fitted confidence calibration.
6. **Phase 6 — Research Analysis:** Generates label-efficiency curves, matched-seed statistics, and `ResNet-18` Grad-CAM visualizations.

*(Editable source: [system_architecture.dot](docs/architecture/system_architecture.dot) · Vector SVG: [system_architecture.svg](docs/images/system_architecture.svg))*

---

## Dataset and Preprocessing

- **Source & License:** `OCTMNIST` from MedMNIST v2 (Yang et al., *Sci. Data* 2023, **CC BY 4.0**), derived from Kermany et al. (*Cell* 2018).
- **Partitions:** `97,477` train | `10,832` val | `1,000` test.
- **Data Integrity Audit:** Reproducing the `28×28` MD5 audit revealed **`1,334` unique shared hashes** between `train` and `val` (`1,349` val scans, `12.45%` of `val`, `44` with conflicting labels) due to MedMNIST's un-deduplicated 9:1 split of Kermany et al.'s training archive, while **`train_vs_test = 0`** and **`val_vs_test = 0`**. A secondary deduplicated validation protocol (`9,391` strict unique scans) is provided in `src/data/dedup_validation.py`.
- **Known Limitation:** `octmnist.npz` contains no patient identifiers, so patient-level independence cannot be verified. See [docs/data_leakage_analysis.md](docs/data_leakage_analysis.md).

<p align="center">
  <img src="docs/images/preprocessing_pipeline.png" alt="OCTMNIST preprocessing pipeline from 28x28 uint8 to 64x64 normalized tensor" width="88%">
</p>

<details>
<summary>View representative 3×4 sample grid, resolution comparison (28×28 vs 64×64 vs 224×224), and individual augmentations</summary>

<p align="center">
  <img src="docs/images/sample_oct_images.png" alt="3x4 grid of real OCTMNIST training scans across CNV, DME, Drusen, and Normal" width="90%">
</p>
<p align="center">
  <img src="docs/images/resolution_comparison.png" alt="Resolution comparison between native 28x28 and bicubic-resized 64x64 and 224x224 scans" width="85%">
</p>
<p align="center">
  <img src="docs/images/augmentation_examples.png" alt="Implemented OCT-safe augmentations including crop, horizontal flip, affine, jitter, blur, and noise" width="90%">
</p>

</details>

---

## SimCLR Methodology

SimCLR learns representations **without classification labels** by pulling two differently augmented views of the same OCT scan together while pushing away views from other scans in the batch.

<p align="center">
  <img src="docs/images/simclr_architecture.png" alt="SimCLR two-view shared ResNet-18 encoder, MLP projection head, NT-Xent loss, and downstream transfer" width="98%">
</p>

- **Encoder & Projector (`src/models/simclr.py`):** Shared-weight `ResNet-18` ($f(\cdot) \to h \in \mathbb{R}^{512}$) followed by a 2-layer MLP projection head $g(\cdot)$ (`512 → 512 [BN+ReLU] → 128`) and $L_2$ normalization ($z \in \mathbb{R}^{128}$). Downstream fine-tuning discards $g(\cdot)$ and transfers `best_encoder.pt` to `Dropout(0.2) + Linear(512, 4)`.
- **NT-Xent Objective (`src/losses/nt_xent.py`):** For a positive pair $(i, j)$ in an effective batch of $N = 256$ scans ($2N = 512$ views, computed via two-pass GradCache with `micro_batch_size = 64`), the loss with temperature $\tau = 0.2$ is:

$$\ell(i, j) = -\log \frac{\exp\big(\mathrm{sim}(z_i, z_j) / \tau\big)}{\sum_{k=1}^{2N} \mathbf{1}_{[k \neq i]} \exp\big(\mathrm{sim}(z_i, z_k) / \tau\big)}$$

where $\mathrm{sim}(u, v) = u^\top v$ is cosine similarity on $L_2$-normalized embeddings and $\mathbf{1}_{[k \neq i]}$ masks self-similarity.

<details>
<summary>View SimCLR positive pairs across all four OCTMNIST classes</summary>

<p align="center">
  <img src="docs/images/contrastive_pairs.png" alt="SimCLR positive pairs across CNV, DME, Drusen, and Normal" width="75%">
</p>

</details>

---

## Experimental Design

<p align="center">
  <img src="docs/images/experimental_design.svg" alt="Experimental design diagram showing 3 initializations x 6 label budgets x 3 seeds = 54 runs" width="95%">
</p>

All `54` runs reuse identical stratified subsets (`splits.json`), `ResNet-18` architecture, `AdamW` + `CosineAnnealingLR`, and `val_macro_f1` early stopping. Currently, `2 / 54` pilot runs have completed locally and `52 / 54` are pending execution:

<p align="center">
  <img src="docs/images/experiment_status.png" alt="Live 54-run experiment status matrix showing 2 completed and 52 pending runs" width="95%">
</p>

<details>
<summary>View labeled-data waffle grid across 1%–100% budgets</summary>

<p align="center">
  <img src="docs/images/label_efficiency.png" alt="10x10 waffle grid showing labeled vs unlabeled training scan counts for 1% to 100% budgets" width="88%">
</p>

</details>

---

## Results and Analysis (Preliminary — `2 / 54` Completed Runs)

> **Preliminary Status:** Only `1 / 3` SimCLR pretraining augmentations (`aug_v1`, 15/15 epochs) and `2 / 54` fine-tuning runs (`scratch_b1_s42`, `imagenet_b1_s42`, `val` split) have completed locally. Multi-budget scaling curves and `SimCLR` downstream runs are pending execution and are **not** fabricated. The `1,000`-scan `test` split remains untouched.

| Run ID | Split | Macro-F1 | Accuracy | Balanced Acc | AUROC | Drusen F1 | Time (s) | Peak VRAM (GB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `scratch_b1_s42` (`1%`) | `val` | `0.5941` | `0.7905` | `0.5825` | `0.8821` | `0.1045` | `102.28` | `0.2468` |
| `imagenet_b1_s42` (`1%`) | `val` | `0.6184` | `0.8041` | `0.6202` | `0.8896` | `0.1315` | `137.97` | `0.2468` |
| `simclr_b1_s42` (`1%`) | — | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |

<p align="center">
  <img src="docs/images/results/train_val_loss_curves.png" alt="Training and validation loss curves and validation Macro-F1 convergence for scratch_b1_s42 and imagenet_b1_s42" width="92%">
</p>

<p align="center">
  <img src="docs/images/results/confusion_matrices.png" alt="Normalized validation confusion matrices for imagenet_b1_s42 and scratch_b1_s42" width="88%">
</p>

<details>
<summary>View SimCLR pretraining loss (aug_v1), per-class precision/recall/F1, and compute cost plots</summary>

<p align="center">
  <img src="docs/images/results/simclr_pretrain_loss.png" alt="SimCLR NT-Xent pretraining loss curve over 15 epochs for aug_v1" width="75%">
</p>
<p align="center">
  <img src="docs/images/results/per_class_metrics.png" alt="Per-class precision, recall, and F1 comparison across CNV, DME, Drusen, and Normal" width="92%">
</p>
<p align="center">
  <img src="docs/images/results/compute_cost_and_performance.png" alt="Training time, peak GPU VRAM, and cost vs Macro-F1 comparison" width="92%">
</p>

</details>

---

## Model Explainability

Pure PyTorch **Grad-CAM** (`src/explainability/gradcam.py`) extracts $\mathrm{ReLU}(\sum_k w_k A_k)$ at `ResNet-18` `layer4[-1]`, upsamples to `64×64`, and applies per-sample min-max normalization to `[0, 1]`.

<p align="center">
  <img src="docs/images/gradcam_examples.png" alt="Grad-CAM examples showing original scan, heatmap, and overlay for correct and incorrect predictions" width="85%">
</p>

<details>
<summary>View cross-model Grad-CAM comparison and high-confidence misclassification analysis</summary>

<p align="center">
  <img src="docs/images/gradcam_comparison.png" alt="Cross-model Grad-CAM comparison between Scratch and ImageNet on identical OCT scans" width="85%">
</p>
<p align="center">
  <img src="docs/images/misclassification_analysis.png" alt="High-confidence misclassifications comparing Scratch and ImageNet spatial attention" width="85%">
</p>

</details>

- **Limitations:** At `64×64`, `layer4[-1]` is `2×2` (`7×7` at `224×224`), producing coarse spatial overlays. High-confidence errors (`85.7%–100.0%` predicting `CNV` for `DME`/`Drusen`) show that saliency maps reflect logit-activation correlation, **not** clinical causality or localization. See [docs/model_interpretability.md](docs/model_interpretability.md).

---

## Key Research Findings

1. **Accuracy Masks Minority Collapse:** Both `1%`-budget baselines achieve ~`79%–80%` accuracy while scoring only `0.10–0.13` F1 on minority `Drusen` (`6.8%–8.5%` recall), confirming **Macro-F1** is mandatory over accuracy.
2. **Upstream Train–Val Overlap:** `12.45%` of `OCTMNIST` validation images share exact MD5 hashes with `train`, motivating our secondary `9,391`-image deduplicated validation sensitivity protocol.
3. **GradCache Consumer-GPU Feasibility:** Two-pass GradCache (`64 → 256`) and `bfloat16` AMP keep fine-tuning peak VRAM at `0.2468 GB` and synthetic `224×224` `batch=64` peak VRAM at `0.834 GB` on a 4 GB RTX 3050 Laptop GPU.

---

## Repository Structure

```text
oct_ssl_benchmark/
├── configs/                # pilot_28.yaml and main_224.yaml experiment configs
├── src/
│   ├── data/               # download_and_audit.py, splits.py, dedup_validation.py, augmentations.py, datasets.py
│   ├── models/             # ResNet-18 backbone.py, simclr.py, classifier.py
│   ├── losses/             # nt_xent.py (two-pass GradCache NT-Xent)
│   ├── train/              # pretrain_simclr.py, finetune.py, run_grid.py (54-run tracker)
│   ├── eval/               # evaluate_test.py, label_savings.py, gradcam.py, plots.py
│   ├── explainability/     # gradcam.py (ResNet18GradCAM)
│   ├── evaluation/         # calibration.py (ECE, Brier, val-only temperature scaling)
│   └── utils/              # config.py, seed.py, hardware.py, checkpoint.py, metrics.py
├── analysis/               # aggregate_results.py, statistical_comparison.py, generate_figures.py, error_analysis.py
├── scripts/                # check_hardware.py, run_pilot_all.py, run_main_all.py, visualization generators
├── tests/                  # test_data_integrity.py (automated leakage & transform checks)
├── reports/                # data_quality_audit.json, duplicate_summary.csv
└── docs/                   # data_leakage_analysis.md, research_findings.md, architecture/, images/
```

---

## Installation and Execution

<details>
<summary>Expand tested setup, data audit, training, evaluation, resume, and visualization commands</summary>

```powershell
# 1. Environment setup (CUDA PyTorch + dependencies)
pip install -r requirements.txt
python scripts/check_hardware.py --micro-batch 64 --img-size 224

# 2. Data download, MD5 audit, and stratified splits
python -m src.data.download_and_audit --config configs/pilot_28.yaml
python -m src.data.splits --config configs/pilot_28.yaml
python -m src.data.dedup_validation --config configs/pilot_28.yaml

# 3. SimCLR pretraining & 54-run fine-tuning (supports --resume)
python -m src.train.pretrain_simclr --config configs/pilot_28.yaml --resume
python -m src.train.run_grid --config configs/pilot_28.yaml --resume

# Or run the full P0-P9 pilot pipeline with resume support:
python scripts/run_pilot_all.py --config configs/pilot_28.yaml --resume

# 4. Single-pass test evaluation & statistical analysis (run ONLY after 54/54 complete)
python -m src.eval.evaluate_test --config configs/pilot_28.yaml
python analysis/aggregate_results.py --config configs/pilot_28.yaml
python analysis/statistical_comparison.py --config configs/pilot_28.yaml

# 5. Regenerate documentation visuals & run integrity tests
python scripts/generate_dataset_visuals.py
python scripts/generate_research_figures.py --config configs/pilot_28.yaml
python scripts/generate_gradcam_visuals.py --config configs/pilot_28.yaml --budget 1 --seed 42
python -m unittest tests/test_data_integrity.py -v
```

</details>

---

## Reproducibility

- **Deterministic Seeding:** `src/utils/seed.py` fixes `random`, `numpy`, `torch`, and `torch.cuda` across seeds `[42, 123, 456]`; Windows `DataLoader(num_workers=2)` uses top-level picklable transforms with zero `lambda`s.
- **Verified Hardware:** Tested locally on Windows 11 · Python 3.14 · `torch 2.14.1+cu126` · NVIDIA RTX 3050 Laptop GPU (`4.00 GB` VRAM, `bfloat16` AMP, `channels_last`). Full `224×224` (`configs/main_224.yaml`) is configured for Kaggle GPU (`T4 x2`, `float16` AMP fallback).
- **Protocols & Integrity:** Protected by `tests/test_data_integrity.py` (7 automated checks verifying zero `test` references in training/split code and zero `train` overlap in `dedup_val_indices.json`).

---

## Limitations and Future Work

1. **Incomplete Grid:** `52 / 54` pilot runs and `2 / 3` SimCLR augmentations remain pending; no label-efficiency savings claim can be made yet.
2. **Small Seed Count (`n = 3`):** Exploratory `df = 2` paired tests have low statistical power (see [docs/experimental_limitations.md](docs/experimental_limitations.md)).
3. **Higher-Resolution Audit Pending:** `224×224` duplicate rates and `main_224` training remain to be executed on Kaggle.
4. **Future Work:** Complete all `54` pilot runs, run `main_224` at native `224×224`, and evaluate class-weighted loss for minority `Drusen`.

---

## References and Acknowledgments

1. **SimCLR:** T. Chen et al., *"A Simple Framework for Contrastive Learning of Visual Representations"*, ICML 2020.
2. **ResNet:** K. He et al., *"Deep Residual Learning for Image Recognition"*, CVPR 2016.
3. **OCTMNIST / MedMNIST v2:** J. Yang et al., *"MedMNIST v2 – A large-scale lightweight benchmark for 2D and 3D biomedical image classification"*, *Scientific Data*, 2023 (**CC BY 4.0**).
4. **Source OCT Dataset:** D. S. Kermany et al., *"Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning"*, *Cell*, 2018.
5. **Grad-CAM:** R. R. Selvaraju et al., *"Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization"*, ICCV 2017.

---

## Research Disclaimer

This repository is an **academic machine learning research benchmark** on a public retrospective dataset (`OCTMNIST`). It is **not** a clinically validated medical device or diagnostic system and must not be used for clinical decision-making.
