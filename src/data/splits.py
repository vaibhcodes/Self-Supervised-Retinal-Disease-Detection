"""Pipeline 2: Generate deterministic stratified label-budget splits on train_labels.npy."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from src.utils.config import load_config

logger = logging.getLogger(__name__)

BUDGETS: list[int] = [1, 5, 10, 25, 50, 100]
SEEDS: list[int] = [42, 123, 456]


def generate_stratified_splits(
    labels_path: Path,
    out_path: Path,
    budgets: list[int] = BUDGETS,
    seeds: list[int] = SEEDS,
) -> dict[str, Any]:
    """Generate deterministic stratified splits from train_labels.npy and write splits.json."""
    labels_path = Path(labels_path)
    out_path = Path(out_path)
    if "val_" in labels_path.name or "test_" in labels_path.name:
        raise ValueError(f"Stratified splits must use train_labels.npy only, got: {labels_path}")

    labels = np.load(labels_path, mmap_mode="r")
    num_train = int(labels.shape[0])
    expected_classes = set(int(c) for c in np.unique(labels))

    splits_dict: dict[str, list[int]] = {}
    for budget in budgets:
        for seed in seeds:
            key = f"b{budget}_s{seed}"
            if budget == 100:
                idx = np.arange(num_train, dtype=np.int64)
            elif 0 < budget < 100:
                splitter = StratifiedShuffleSplit(
                    n_splits=1,
                    train_size=float(budget) / 100.0,
                    random_state=int(seed),
                )
                train_idx, _ = next(splitter.split(np.zeros(num_train, dtype=np.uint8), labels))
                idx = np.sort(train_idx.astype(np.int64))
            else:
                raise ValueError(f"Budget must be in (0, 100], got {budget}")

            present_classes = set(int(c) for c in np.unique(labels[idx]))
            if present_classes != expected_classes:
                raise RuntimeError(
                    f"Split {key} missing classes: expected {expected_classes}, got {present_classes}"
                )

            splits_dict[key] = [int(i) for i in idx]

    payload: dict[str, Any] = {
        "num_train": num_train,
        "budgets": [int(b) for b in budgets],
        "seeds": [int(s) for s in seeds],
        "splits": splits_dict,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    logger.info("Wrote %d stratified splits to %s (num_train=%d)", len(splits_dict), out_path, num_train)
    return payload


def main() -> None:
    """CLI entrypoint for generating stratified splits."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Generate stratified label-budget splits for OCTMNIST.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = Path(cfg["data_dir"])
    artifacts_dir = Path(cfg.get("artifacts_dir", Path("artifacts") / cfg.get("exp_name", "default")))
    labels_path = data_dir / "train_labels.npy"
    out_path = data_dir / "splits.json"
    artifacts_splits_path = artifacts_dir / "splits" / "stratified_subsets.json"

    payload = generate_stratified_splits(
        labels_path=labels_path,
        out_path=out_path,
        budgets=BUDGETS,
        seeds=SEEDS,
    )
    artifacts_splits_path.parent.mkdir(parents=True, exist_ok=True)
    with artifacts_splits_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info("Also wrote stratified splits to %s", artifacts_splits_path)


if __name__ == "__main__":
    main()
