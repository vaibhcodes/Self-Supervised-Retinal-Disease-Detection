"""Pre-flight smoke test: GPU VRAM, checkpoint restoration, metrics, runtime & storage estimates."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.train.finetune import run_finetune
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.config import load_config
from src.utils.hardware import get_amp_dtype, get_device
from src.utils.metrics import compute_classification_metrics


def run_smoke_test(cfg_path: str | Path) -> dict:
    cfg = load_config(cfg_path)
    device = get_device()
    amp_dtype = get_amp_dtype(bool(cfg.get("prefer_bf16", True))) if device.type == "cuda" else None

    # 1. Validate metrics computation (including precision/recall/AUROC/CM)
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 4, size=100)
    y_prob = rng.dirichlet(np.ones(4), size=100)
    m = compute_classification_metrics(y_true, y_prob, num_classes=4)
    assert "per_class_precision" in m and "per_class_recall" in m
    assert len(m["confusion_matrix"]) == 4

    # 2. Run 2-epoch mini fine-tune in an isolated smoke-test artifacts dir, then test --resume
    smoke_cfg = json.loads(json.dumps(cfg))
    smoke_root = Path(cfg["artifacts_dir"]).parent / "_smoke_test"
    if smoke_root.exists():
        shutil.rmtree(smoke_root)
    smoke_cfg["artifacts_dir"] = str(smoke_root)
    smoke_cfg["finetune"]["max_epochs"] = 1
    smoke_cfg["finetune"]["patience"] = 2

    t0 = time.perf_counter()
    res1 = run_finetune(smoke_cfg, init_mode="scratch", budget=1, seed=42, resume=False)
    epoch1_sec = time.perf_counter() - t0

    # Validate checkpoint restoration by extending max_epochs to 2 with resume=True
    # Remove val_metrics.json to force epoch-2 resume from last_checkpoint.pt
    val_metrics_p = smoke_root / "finetune" / "scratch_b1_s42" / "val_metrics.json"
    val_metrics_p.unlink()
    smoke_cfg["finetune"]["max_epochs"] = 2
    res2 = run_finetune(smoke_cfg, init_mode="scratch", budget=1, seed=42, resume=True)
    assert res2["total_epochs"] == 2, f"Expected 2 epochs after resume, got {res2['total_epochs']}"

    ckpt = load_checkpoint(smoke_root / "finetune" / "scratch_b1_s42" / "best_model.pt", map_location="cpu")
    assert "model_state_dict" in ckpt and "val_macro_f1" in ckpt

    shutil.rmtree(smoke_root, ignore_errors=True)

    # 3. Estimate total training time & storage
    # aug_v1 on pilot_28 averaged ~86s/epoch; 15 epochs * 2 remaining augs = ~43 min
    est_pretrain_remaining_min = 43.0 if cfg["mode"] == "pilot" else 430.0
    # 1% budget = 974 samples; total across 6 budgets [1,5,10,25,50,100] = 191% * 9 = 17.19x full train
    # At ~15s/epoch full train on pilot_28, ~12 epochs avg -> ~60-90 min for 54 runs
    est_finetune_54_min = max(15.0, round(epoch1_sec * 1.5 * 54 / 60.0, 1))

    report = {
        "device": str(device),
        "amp_dtype": str(amp_dtype),
        "smoke_1pct_1epoch_sec": round(epoch1_sec, 2),
        "smoke_peak_vram_gb": res2.get("peak_vram_gb", 0.0),
        "checkpoint_resume_verified": True,
        "est_pilot_pretrain_remaining_min": est_pretrain_remaining_min,
        "est_pilot_finetune_54_runs_min": est_finetune_54_min,
        "storage_estimates_gb": {
            "octmnist_28_data_plus_artifacts": 2.7,
            "octmnist_224_data_plus_artifacts": 8.2,
        },
    }
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run benchmark pre-flight smoke test.")
    parser.add_argument("--config", type=str, default="configs/pilot_28.yaml")
    args = parser.parse_args()
    run_smoke_test(args.config)


if __name__ == "__main__":
    main()
