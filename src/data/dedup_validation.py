"""Secondary deduplicated validation protocol for sensitivity analysis (never touches test)."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from src.utils.config import load_config

logger = logging.getLogger(__name__)


def build_deduplicated_val_indices(
    data_dir: Path,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Build deduplicated validation index subsets using train and val ONLY (never reads test).

    Produces two sensitivity-analysis subsets:
      1. `no_train_overlap_indices`: val indices whose MD5 hash does not appear in train.
      2. `strict_unique_val_indices`: `no_train_overlap_indices` further deduplicated within val
         (keeping first occurrence per unique MD5 hash).
    """
    data_dir = Path(data_dir)
    train_images = np.load(data_dir / "train_images.npy", mmap_mode="r")
    val_images = np.load(data_dir / "val_images.npy", mmap_mode="r")
    val_labels = np.load(data_dir / "val_labels.npy", mmap_mode="r")

    train_hashes: set[str] = set()
    for i in range(int(train_images.shape[0])):
        h = hashlib.md5(np.ascontiguousarray(train_images[i]).tobytes()).hexdigest()
        train_hashes.add(h)

    no_train_overlap: list[int] = []
    strict_unique: list[int] = []
    seen_val_hashes: set[str] = set()

    for j in range(int(val_images.shape[0])):
        h = hashlib.md5(np.ascontiguousarray(val_images[j]).tobytes()).hexdigest()
        if h in train_hashes:
            continue
        no_train_overlap.append(j)
        if h not in seen_val_hashes:
            seen_val_hashes.add(h)
            strict_unique.append(j)

    strict_arr = np.asarray(strict_unique, dtype=np.int64)
    cls_vals, cls_counts = np.unique(val_labels[strict_arr], return_counts=True)
    strict_class_counts = {int(c): int(cnt) for c, cnt in zip(cls_vals, cls_counts)}

    payload: dict[str, Any] = {
        "data_dir": str(data_dir),
        "official_val_count": int(val_images.shape[0]),
        "no_train_overlap_count": len(no_train_overlap),
        "strict_unique_val_count": len(strict_unique),
        "removed_train_overlap_count": int(val_images.shape[0]) - len(no_train_overlap),
        "removed_within_val_dup_count": len(no_train_overlap) - len(strict_unique),
        "strict_unique_class_counts": strict_class_counts,
        "no_train_overlap_indices": no_train_overlap,
        "strict_unique_val_indices": strict_unique,
    }

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        logger.info(
            "Wrote deduplicated validation indices to %s (official=%d -> strict_unique=%d)",
            out_path,
            payload["official_val_count"],
            payload["strict_unique_val_count"],
        )

    return payload


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Build deduplicated validation indices (never reads test).")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = Path(cfg["data_dir"])
    artifacts_dir = Path(cfg.get("artifacts_dir", Path("artifacts") / cfg.get("exp_name", "default")))

    payload = build_deduplicated_val_indices(data_dir, out_path=data_dir / "dedup_val_indices.json")
    art_out = artifacts_dir / "splits" / "dedup_val_indices.json"
    art_out.parent.mkdir(parents=True, exist_ok=True)
    with art_out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


if __name__ == "__main__":
    main()
