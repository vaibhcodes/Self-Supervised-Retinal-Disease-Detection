# OCT SSL Benchmark: Contrastive Self-Supervised Learning for Retinal OCT Classification

Benchmarking **ResNet-18** initializations (**Scratch** vs. **ImageNet** vs. **SimCLR** with GradCache two-pass NT-Xent) across 6 label budgets (`1%`, `5%`, `10%`, `25%`, `50%`, `100%`) × 3 seeds (`42`, `123`, `456`) on **OCTMNIST** (`97,477` train / `10,832` val / `1,000` test).

## Hardware & Environment
- **Target:** Windows 11 · Python 3.10/3.11+ · NVIDIA RTX 4050 (6 GB VRAM) · 24 GB RAM
- **Memory & Precision:** `uint8` memory-mapped `.npy` datasets, `torch.channels_last`, `bfloat16` AMP (fallback `float16` + `GradScaler`), and GradCache (`micro_batch_size=64` → `effective_batch_size=256`).

## Setup
```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Hardware & VRAM Check (Pipeline 0)
```bash
python scripts/check_hardware.py --micro-batch 64 --img-size 224
```

### 2. Run Pilot Benchmark (`28×28` → `64×64`)
```bash
python scripts/run_pilot_all.py
```

### 3. Run Main Benchmark (`224×224`)
```bash
python scripts/run_main_all.py
```

### Resume Interrupted Runs
```bash
python scripts/run_main_all.py --resume
```
