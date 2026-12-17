"""Pipeline 10: End-to-end P0 -> P9 orchestrator for pilot_28.yaml."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config


def _run_stage(name: str, cmd: list[str]) -> None:
    print(f"\n{'=' * 72}\n[ORCHESTRATOR] Starting {name}: {' '.join(cmd)}\n{'=' * 72}")
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)
    elapsed = time.perf_counter() - t0
    print(f"[ORCHESTRATOR] Finished {name} in {elapsed:.1f}s")


def run_pipeline(config_path: str, resume: bool, skip_pretrain: bool, skip_hardware: bool) -> None:
    cfg = load_config(config_path)
    img_size = int(cfg["image_size"])
    micro_batch = int(cfg["pretrain"]["micro_batch_size"])
    py = sys.executable

    if not skip_hardware:
        _run_stage(
            "P0: Hardware & VRAM Check",
            [
                py,
                str(PROJECT_ROOT / "scripts" / "check_hardware.py"),
                "--micro-batch",
                str(micro_batch),
                "--img-size",
                str(img_size),
            ],
        )

    _run_stage(
        "P1: Download & Leakage Audit",
        [py, "-m", "src.data.download_and_audit", "--config", config_path],
    )
    _run_stage(
        "P2: Stratified Label-Budget Splits",
        [py, "-m", "src.data.splits", "--config", config_path],
    )

    if not skip_pretrain:
        p4_cmd = [py, "-m", "src.train.pretrain_simclr", "--config", config_path]
        if resume:
            p4_cmd.append("--resume")
        _run_stage("P4: SimCLR GradCache Pre-training & Val Ablation", p4_cmd)

    p5_cmd = [py, "-m", "src.train.run_grid", "--config", config_path]
    if resume:
        p5_cmd.append("--resume")
    _run_stage("P5: 54-Run Supervised Fine-Tuning Grid", p5_cmd)

    _run_stage(
        "P6: Single-Pass Test Evaluation",
        [py, "-m", "src.eval.evaluate_test", "--config", config_path],
    )
    _run_stage(
        "P7: Log-Linear Label Savings",
        [py, "-m", "src.eval.label_savings", "--config", config_path],
    )
    _run_stage(
        "P8: Pure PyTorch Grad-CAM",
        [py, "-m", "src.eval.gradcam", "--config", config_path],
    )
    _run_stage(
        "P9: Plots, Summary & HTML Dashboard",
        [py, "-m", "src.eval.plots", "--config", config_path],
    )
    print(f"\n[ORCHESTRATOR] All stages complete for {config_path}!")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run end-to-end OCT SSL benchmark (P0 -> P9) for pilot_28."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/pilot_28.yaml",
        help="Path to pilot YAML config.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume SimCLR pre-training and 54-run fine-tuning grid.",
    )
    parser.add_argument(
        "--skip-pretrain",
        action="store_true",
        help="Skip P4 SimCLR pre-training (expects existing best_encoder.pt).",
    )
    parser.add_argument(
        "--skip-hardware",
        action="store_true",
        help="Skip P0 hardware check.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(
        config_path=args.config,
        resume=args.resume,
        skip_pretrain=args.skip_pretrain,
        skip_hardware=args.skip_hardware,
    )


if __name__ == "__main__":
    main()
