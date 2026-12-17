"""Pipeline 10: End-to-end P0 -> P9 orchestrator for main_224.yaml."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_pilot_all import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run end-to-end OCT SSL benchmark (P0 -> P9) for main_224."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/main_224.yaml",
        help="Path to main 224x224 YAML config.",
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
