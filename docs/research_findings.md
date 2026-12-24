# Research Findings — Label-Efficient OCT Classification (`pilot_28` Partial & Framework Ready)

> **Important Notice:** This report contains **only genuine observed outputs** from the completed stages of `pilot_28` (`28×28` resized to `64×64`). Of the **54** planned comparative fine-tuning runs (`3 inits × 6 budgets × 3 seeds`), **2 / 54** (`scratch_b1_s42`, `imagenet_b1_s42`) and **1 / 3** SimCLR pre-training augmentations (`aug_v1`, 15/15 epochs) have completed locally. The remaining **52 / 54** runs and `main_224` are **pending execution**. **This project is a controlled ML research benchmark, not a clinically validated diagnostic system.**

---

## 1. Research Hypothesis & Experimental Design

- **Research Question:** How does in-domain SimCLR pre-training on unlabeled retinal OCT scans affect classification performance (Macro F1, Balanced Accuracy, AUROC, calibration) across labeled-data budgets (`1%, 5%, 10%, 25%, 50%, 100%`) compared with random initialization (`Scratch`) and `ImageNet` pre-training?
- **Architecture:** Strictly `ResNet-18` (`512`-dim representation).
- **Grid:** `3 initializations × 6 budgets × 3 seeds [42, 123, 456] = 54 runs`, reusing identical stratified subsets (`splits.json`).
- **Selection & Leakage Protocol:** All checkpoint selection and augmentation ablation use `val` (`10,832`) strictly; the `1,000`-scan `test` split remains **untouched** until all 54 runs complete.

---

## 2. Dataset Description (`OCTMNIST`)

- **Official Splits:** `97,477` train | `10,832` val | `1,000` test across 4 classes (`CNV`, `DME`, `Drusen`, `Normal`).
- **Class Imbalance:** `Normal` (`46,026` train) outnumbers `Drusen` (`7,754` train) by **~5.94:1**, making **Macro F1** the primary metric.
- **Data Quality Finding:** Exact MD5 auditing revealed `1,334` unique shared hashes between `train` and `val` (affecting `1,349` val images, `12.45%` of `val`), with `0` shared hashes against `test`. A secondary deduplicated validation protocol (`dedup_val_indices.json`: `9,391` strict unique val images) has been added for sensitivity analysis. See `docs/data_leakage_analysis.md`.

---

## 3. Genuine Observed Results (So Far)

### SimCLR Pre-Training (`aug_v1`, `pilot_28`)
- Completed `15 / 15` epochs on `train_images.npy` (`97,477` scans, GradCache `micro_batch=64 → effective_batch=256`, `bfloat16` AMP).
- NT-Xent loss decreased monotonically from `4.5319` (Epoch 1) to `1.8609` (Epoch 15).
- `aug_v2` and `aug_v3` are pending before val-only probe selection of `best_encoder.pt`.

### Supervised Fine-Tuning (`1%` Budget = `974` Labeled Scans, `seed=42`, `val` Split)
| Run ID | Val Macro F1 | Val Accuracy | Val Balanced Acc | Val AUROC | Drusen F1 | Duration (s) | Peak VRAM (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `scratch_b1_s42` | `0.5941` | `0.7905` | `0.5825` | `0.8821` | `0.1045` | `102.28` | `0.2468` |
| `imagenet_b1_s42` | `0.6184` | `0.8041` | `0.6202` | `0.8896` | `0.1315` | `137.97` | `0.2468` |
| `simclr_b1_s42` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |

- **Key Observation:** Both 1% models reach ~79–80% accuracy while achieving only `0.10–0.13` F1 on minority `Drusen` (recall `6.8%–8.5%`), empirically validating the choice of **Macro F1** over accuracy.

---

## 4. Reproducibility & Resumption Commands

```powershell
cd d:\Project_Execution\oct_ssl_benchmark
# 1. Resume remaining pilot_28 (aug_v2 -> aug_v3 -> 52/54 fine-tune runs -> P6-P9 eval):
.\.venv\Scripts\python.exe scripts/run_pilot_all.py --config configs/pilot_28.yaml --resume

# 2. Re-run statistical analysis & publication figures after completion:
.\.venv\Scripts\python.exe analysis/aggregate_results.py --config configs/pilot_28.yaml
.\.venv\Scripts\python.exe analysis/statistical_comparison.py --config configs/pilot_28.yaml
.\.venv\Scripts\python.exe analysis/generate_figures.py --config configs/pilot_28.yaml
```

---

## 5. Future Research Directions

1. Complete the `224×224` (`main_224`) benchmark on Kaggle T4 x2 (`float16` AMP) to measure resolution effects on minority `Drusen` and `CNV` discrimination.
2. Run sensitivity evaluation on `dedup_val_indices.json` (`9,391` images) vs. official `val` (`10,832`) to quantify whether `12.45%` train-val overlap inflates early-stopping `val_macro_f1`.
3. Explore class-balanced loss (`class_weighted_loss: true`) or focal loss to address the 6:1 `Drusen` collapse at `1%` budget.
