"""Pipeline 1: Download OCTMNIST, cache uint8 mmap-friendly .npy files, and audit for leakage."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.utils.config import load_config

logger = logging.getLogger(__name__)

CLASS_NAMES: dict[int, str] = {
    0: "CNV",
    1: "DME",
    2: "Drusen",
    3: "Normal",
}
SPLITS: tuple[str, ...] = ("train", "val", "test")


def prepare_octmnist_cache(size: int, data_dir: Path) -> Path:
    """Download OCTMNIST via medmnist and save uint8 images and int64 labels as .npy files."""
    from medmnist import OCTMNIST

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        img_out = data_dir / f"{split}_images.npy"
        lbl_out = data_dir / f"{split}_labels.npy"
        if img_out.exists() and lbl_out.exists():
            logger.info("Cached %s split already exists at %s; skipping download.", split, data_dir)
            continue

        logger.info("Downloading OCTMNIST split=%s size=%d into %s...", split, size, data_dir)
        ds = OCTMNIST(split=split, size=size, download=True, root=str(data_dir))

        imgs = np.asarray(ds.imgs, dtype=np.uint8)
        if imgs.ndim == 4 and imgs.shape[-1] == 1:
            imgs = imgs.squeeze(-1)
        if imgs.ndim != 3:
            raise ValueError(f"Expected (N, H, W) images for {split}, got shape {imgs.shape}")

        labels = np.asarray(ds.labels, dtype=np.int64).reshape(-1)
        if labels.shape[0] != imgs.shape[0]:
            raise ValueError(
                f"Mismatched image/label counts for {split}: {imgs.shape[0]} vs {labels.shape[0]}"
            )

        np.save(img_out, imgs)
        np.save(lbl_out, labels)
        logger.info("Saved %s: images=%s (%s), labels=%s (%s)", split, imgs.shape, imgs.dtype, labels.shape, labels.dtype)

    return data_dir


def _compute_split_stats_and_hashes(
    images: np.ndarray,
    labels: np.ndarray,
    chunk_size: int = 4096,
) -> tuple[dict[str, Any], list[str]]:
    """Compute per-class counts, chunked pixel statistics, and row-wise MD5 hashes from mmap arrays."""
    num_samples = int(images.shape[0])
    unique_cls, counts = np.unique(labels, return_counts=True)
    class_counts = {
        CLASS_NAMES.get(int(c), str(int(c))): int(cnt)
        for c, cnt in zip(unique_cls, counts)
    }

    total_sum = 0.0
    total_sq_sum = 0.0
    total_pixels = 0
    pixel_min = 255
    pixel_max = 0
    hashes: list[str] = []

    for start in range(0, num_samples, chunk_size):
        end = min(start + chunk_size, num_samples)
        chunk_u8 = np.asarray(images[start:end], dtype=np.uint8)
        pixel_min = min(pixel_min, int(chunk_u8.min()))
        pixel_max = max(pixel_max, int(chunk_u8.max()))

        chunk_f64 = chunk_u8.astype(np.float64) / 255.0
        total_sum += float(chunk_f64.sum())
        total_sq_sum += float((chunk_f64 * chunk_f64).sum())
        total_pixels += int(chunk_f64.size)

        for row in chunk_u8:
            hashes.append(hashlib.md5(np.ascontiguousarray(row).tobytes()).hexdigest())

    mean = total_sum / max(1, total_pixels)
    var = max(0.0, (total_sq_sum / max(1, total_pixels)) - (mean * mean))
    std = float(np.sqrt(var))

    stats = {
        "num_samples": num_samples,
        "shape": [int(d) for d in images.shape],
        "dtype": str(images.dtype),
        "class_counts": class_counts,
        "pixel_stats_0_1": {
            "mean": round(mean, 6),
            "std": round(std, 6),
            "min": round(pixel_min / 255.0, 6),
            "max": round(pixel_max / 255.0, 6),
        },
        "pixel_stats_uint8": {
            "min": pixel_min,
            "max": pixel_max,
        },
    }
    return stats, hashes


def _plot_audit_figures(
    cache_dir: Path,
    split_stats: dict[str, dict[str, Any]],
    train_images: np.ndarray,
    train_labels: np.ndarray,
) -> Path:
    """Generate class distribution bar chart and sample OCT montages."""
    fig = plt.figure(figsize=(14, 8), dpi=150)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.2], hspace=0.35)

    # Top subplot: class distribution across splits
    ax_bar = fig.add_subplot(gs[0])
    class_labels = [CLASS_NAMES[i] for i in range(4)]
    x = np.arange(len(class_labels))
    width = 0.25
    colors = {"train": "#1B365D", "val": "#B8860B", "test": "#64748B"}

    for idx, split in enumerate(SPLITS):
        counts = [split_stats[split]["class_counts"].get(name, 0) for name in class_labels]
        ax_bar.bar(x + (idx - 1) * width, counts, width, label=split, color=colors[split])

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(class_labels)
    ax_bar.set_ylabel("Sample Count")
    ax_bar.set_title("OCTMNIST Class Distribution by Split")
    ax_bar.legend()
    ax_bar.grid(axis="y", linestyle="--", alpha=0.4)

    # Bottom subplot: 4x4 sample montage from train split (4 samples per class)
    sub_gs = gs[1].subgridspec(4, 4, wspace=0.08, hspace=0.25)
    for cls_idx in range(4):
        cls_indices = np.where(train_labels == cls_idx)[0][:4]
        for col_idx, sample_idx in enumerate(cls_indices):
            ax_img = fig.add_subplot(sub_gs[cls_idx, col_idx])
            ax_img.imshow(train_images[sample_idx], cmap="gray", vmin=0, vmax=255)
            ax_img.axis("off")
            if col_idx == 0:
                ax_img.set_title(f"{CLASS_NAMES[cls_idx]}", loc="left", fontsize=9, fontweight="bold")

    out_plot = cache_dir / "audit_plots.png"
    fig.savefig(out_plot, bbox_inches="tight")
    plt.close(fig)
    return out_plot


def audit_dataset(cache_dir: Path, audit_dir: Path | None = None) -> dict[str, Any]:
    """Open cached .npy files with mmap_mode='r', audit counts/stats/MD5 duplicates, and write report + plots."""
    cache_dir = Path(cache_dir)
    out_dirs = [cache_dir]
    if audit_dir is not None:
        audit_dir = Path(audit_dir)
        audit_dir.mkdir(parents=True, exist_ok=True)
        if audit_dir.resolve() != cache_dir.resolve():
            out_dirs.append(audit_dir)
    split_stats: dict[str, dict[str, Any]] = {}
    split_hashes: dict[str, list[str]] = {}
    split_hash_sets: dict[str, set[str]] = {}

    train_images_mmap: np.ndarray | None = None
    train_labels_mmap: np.ndarray | None = None

    for split in SPLITS:
        img_path = cache_dir / f"{split}_images.npy"
        lbl_path = cache_dir / f"{split}_labels.npy"
        if not img_path.exists() or not lbl_path.exists():
            raise FileNotFoundError(f"Missing cached .npy files for split '{split}' in {cache_dir}")

        images = np.load(img_path, mmap_mode="r")
        labels = np.load(lbl_path, mmap_mode="r")
        if split == "train":
            train_images_mmap = images
            train_labels_mmap = labels

        stats, hashes = _compute_split_stats_and_hashes(images, labels)
        unique_hashes = set(hashes)
        stats["within_split_exact_dups"] = len(hashes) - len(unique_hashes)
        split_stats[split] = stats
        split_hashes[split] = hashes
        split_hash_sets[split] = unique_hashes

    train_vs_val = len(split_hash_sets["train"] & split_hash_sets["val"])
    train_vs_test = len(split_hash_sets["train"] & split_hash_sets["test"])
    val_vs_test = len(split_hash_sets["val"] & split_hash_sets["test"])

    if train_vs_val > 0 or train_vs_test > 0 or val_vs_test > 0:
        logger.warning(
            "Exact MD5 cross-split duplicates detected: train_vs_val=%d, train_vs_test=%d, val_vs_test=%d",
            train_vs_val,
            train_vs_test,
            val_vs_test,
        )

    report: dict[str, Any] = {
        "cache_dir": str(cache_dir),
        "splits": split_stats,
        "cross_split_exact_md5_dups": {
            "train_vs_val_exact_dups": train_vs_val,
            "train_vs_test_exact_dups": train_vs_test,
            "val_vs_test_exact_dups": val_vs_test,
        },
    }

    for out_dir in out_dirs:
        report_path = out_dir / "audit_report.json"
        with report_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    if train_images_mmap is not None and train_labels_mmap is not None:
        plot_path = _plot_audit_figures(cache_dir, split_stats, train_images_mmap, train_labels_mmap)
        for out_dir in out_dirs:
            if out_dir != cache_dir:
                (out_dir / "audit_plots.png").write_bytes(plot_path.read_bytes())
            (out_dir / "sample_oct_grid.png").write_bytes(plot_path.read_bytes())

    logger.info("Audit complete. Report written to %s", [str(d / "audit_report.json") for d in out_dirs])
    return report


def main() -> None:
    """CLI entrypoint for downloading and auditing OCTMNIST."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Download and audit OCTMNIST dataset.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    source_size = int(cfg.get("source_size", cfg.get("image_size", 28)))
    data_dir = Path(cfg["data_dir"])
    artifacts_dir = Path(cfg.get("artifacts_dir", Path("artifacts") / cfg.get("exp_name", "default")))
    audit_dir = artifacts_dir / "audit"

    prepare_octmnist_cache(size=source_size, data_dir=data_dir)
    audit_dataset(cache_dir=data_dir, audit_dir=audit_dir)


if __name__ == "__main__":
    main()
