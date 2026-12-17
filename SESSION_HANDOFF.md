# Session Handoff — `oct_ssl_benchmark`

**Last Updated:** 2026-12-15 02:20 IST  
**Repo Root:** `d:\Project_Execution\oct_ssl_benchmark`  
**Python Environment:** `d:\Project_Execution\oct_ssl_benchmark\.venv\Scripts\python.exe` (`Python 3.14`, `torch 2.14.1+cu126`, `torchvision 0.29.1+cu126`, `medmnist 3.0.2`)

---

## 1. Completed Stages & Verified Artifacts (`pilot_28`)

- **P0 (`scripts/check_hardware.py`):** Passed. Detected `NVIDIA GeForce RTX 3050 Laptop GPU` (4.00 GB VRAM), `bfloat16` AMP supported, synthetic `224×224` ResNet-18 `batch=64` peak VRAM = `0.834 GB`.
- **P1 (`src/data/download_and_audit.py`):** Passed. Cached `uint8` `.npy` arrays (`train`: 97,477, `val`: 10,832, `test`: 1,000) under `data/octmnist_28/`. Wrote `artifacts/pilot_28/audit/audit_report.json`, `audit_plots.png`, and `sample_oct_grid.png` (MD5 check: `train_vs_test=0`, `val_vs_test=0`, `train_vs_val=1334` at 28×28).
- **P2 (`src/data/splits.py`):** Passed. Wrote 18 stratified splits (`[1, 5, 10, 25, 50, 100]% × [42, 123, 456]`) to `data/octmnist_28/splits.json` and `artifacts/pilot_28/splits/stratified_subsets.json`.
- **P4 (`src/train/pretrain_simclr.py` — `aug_v1`):** Completed **15 / 15 epochs** (final NT-Xent loss `1.860864`).
  - `artifacts/pilot_28/pretrain/aug_v1/pretrain_history.csv` (15 epochs)
  - `artifacts/pilot_28/pretrain/aug_v1/last_checkpoint.pt` (verified readable, `epoch: 15`)
  - `artifacts/pilot_28/pretrain/aug_v1/best_encoder.pt` (verified readable, 120 backbone keys, zero projector keys)
- **Project Skill Saved:** `d:\Project_Execution\.agents\skills\octmnist-ssl-benchmark\SKILL.md`
- **Automation Created (Disabled by Default):** `OCT 54-Run Monitor` (`oct-54-run-monitor`) in Automations dashboard (`CRON_TZ=Asia/Kolkata 0 */2 * * *`).

---

## 2. Exact Resume Command (Next Step)

Run from `d:\Project_Execution\oct_ssl_benchmark`:

```powershell
.\.venv\Scripts\python.exe scripts/run_pilot_all.py --config configs/pilot_28.yaml --resume
```

- **Where it picks up:** Skips P0–P2 (already cached/done) or re-verifies fast, skips `P4 aug_v1` (`epoch 15/15`), and resumes at **`P4 aug_v2` Epoch 1/15** → `aug_v3` (15 epochs) → val-only linear probe → `P5` (54-run fine-tune grid) → `P6` (single-pass test eval) → `P7` (label savings) → `P8` (Grad-CAM) → `P9` (300-DPI charts, `EXPERIMENT_SUMMARY.md`, `dashboard.html`).

---

## 3. Hardware & Migration Constraints

- **Local Laptop (`pilot_28` only):** ASUS TUF with **RTX 3050 Laptop GPU (4.00 GB VRAM)** and **15.63 GB System RAM**. Keep `uint8` `mmap_mode="r"`, `micro_batch_size=64` → `effective_batch_size=256` (GradCache), `bfloat16` AMP, and `channels_last`.
- **Kaggle Migration (`main_224` after `pilot_28` passes):**
  - Move `main_224` (`224×224`) execution to **Kaggle GPU (T4 x2)**.
  - Use **`float16` AMP + `GradScaler`** on T4 (Turing architecture does not support `bfloat16` natively; `get_amp_dtype()` already falls back to `torch.float16` when `is_bf16_supported()` is `False`).
  - Store the `~4.9 GB` `224×224` `uint8` `.npy` cache under `/kaggle/tmp/data` (outside `/kaggle/working/` 20 GB persistent quota) via `--data-dir /kaggle/tmp/data` or config override.

---

## 4. Pending Tweaks After `pilot_28` Finishes

1. Verify all `pilot_28` completion criteria (`artifacts/pilot_28/finetune/run_tracker.csv` 54/54 `completed`, `results/dashboard.html`, `EXPERIMENT_SUMMARY.md`, `label_savings_table.csv`, and Grad-CAM panels).
2. Add/confirm `--data-dir` CLI override (or `configs/kaggle_224.yaml`) for `main_224` on Kaggle (`/kaggle/tmp/data/octmnist_224`) and verify `float16` `GradScaler` path in `pretrain_simclr.py` and `finetune.py`.
3. Optionally enable **OCT 54-Run Monitor** once `main_224` is running (or adapt it for Kaggle outputs).
