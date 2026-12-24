"""Generate reproducible, publication-grade OCTMNIST dataset visualizations from real cached scans."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

CLASS_META: list[tuple[int, str, str, int]] = [
    (0, "CNV", "Choroidal Neovascularization", 33484),
    (1, "DME", "Diabetic Macular Edema", 10213),
    (2, "Drusen", "Drusen", 7754),
    (3, "Normal", "Normal", 46026),
]
NAVY = "#1B365D"
SLATE = "#475569"


def _load_split_mmap(data_dir: Path, split: str = "train") -> tuple[np.ndarray, np.ndarray]:
    img_path = data_dir / f"{split}_images.npy"
    lbl_path = data_dir / f"{split}_labels.npy"
    if not img_path.is_file() or not lbl_path.is_file():
        raise FileNotFoundError(
            f"Missing {split} .npy cache in {data_dir}. Run: "
            "python -m src.data.download_and_audit --config configs/pilot_28.yaml"
        )
    return np.load(img_path, mmap_mode="r"), np.load(lbl_path, mmap_mode="r")


def _select_reproducible_indices(
    labels: np.ndarray,
    n_per_class: int,
    seed: int = 42,
) -> dict[int, list[int]]:
    rng = np.random.default_rng(seed)
    selected: dict[int, list[int]] = {}
    for cls_id, _, _, _ in CLASS_META:
        pool = np.where(labels == cls_id)[0]
        chosen = rng.choice(pool, size=n_per_class, replace=False)
        selected[cls_id] = [int(i) for i in np.sort(chosen)]
    return selected


def generate_dataset_overview(
    images: np.ndarray,
    selected: dict[int, list[int]],
    out_path: Path,
    native_size: int,
    dpi: int = 300,
) -> Path:
    """1x4 horizontal comparison showing one representative training scan per class."""
    fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.6), facecolor="white")
    for col, (cls_id, short_name, full_name, train_cnt) in enumerate(CLASS_META):
        idx = selected[cls_id][0]
        img = np.asarray(images[idx], dtype=np.uint8)
        ax = axes[col]
        ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="lanczos")
        ax.set_title(
            f"{short_name} ({full_name})\ntrain n = {train_cnt:,}",
            fontsize=9.5,
            fontweight="bold",
            color=NAVY,
            pad=8,
        )
        ax.set_xlabel(f"Sample #{idx} (native {native_size}×{native_size}, Lanczos display)", fontsize=8, color=SLATE)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#CBD5E1")
            spine.set_linewidth(0.8)

    fig.suptitle(
        "OCTMNIST Dataset Overview — Four Retinal B-Scan Categories",
        fontsize=12.5,
        fontweight="bold",
        color=NAVY,
        y=1.02,
    )
    fig.text(
        0.5,
        -0.02,
        "Source: OCTMNIST (MedMNIST v2, CC BY 4.0; derived from Kermany et al., 2018). "
        "Official splits: 97,477 train | 10,832 val | 1,000 test.",
        ha="center",
        fontsize=8,
        color=SLATE,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_sample_grid(
    images: np.ndarray,
    selected: dict[int, list[int]],
    out_path: Path,
    native_size: int,
    dpi: int = 300,
) -> Path:
    """3-row x 4-column grid with 3 representative training examples per disease class."""
    fig, axes = plt.subplots(3, 4, figsize=(11.5, 8.2), facecolor="white")
    for col, (cls_id, short_name, full_name, _) in enumerate(CLASS_META):
        for row in range(3):
            idx = selected[cls_id][row]
            img = np.asarray(images[idx], dtype=np.uint8)
            ax = axes[row, col]
            ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="lanczos")
            if row == 0:
                ax.set_title(f"{short_name}\n({full_name})", fontsize=9.5, fontweight="bold", color=NAVY, pad=6)
            ax.set_xlabel(f"train[{idx}]", fontsize=7.5, color=SLATE)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#CBD5E1")
                spine.set_linewidth(0.8)

    fig.suptitle(
        f"Representative OCTMNIST Training Scans (3 Examples × 4 Classes, Native {native_size}×{native_size}, Lanczos Display)",
        fontsize=12,
        fontweight="bold",
        color=NAVY,
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_resolution_comparison(
    project_root: Path,
    selected: dict[int, list[int]],
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Compare 28x28, 64x64, and 224x224, explicitly distinguishing native vs. resized images."""
    base_28_imgs, _ = _load_split_mmap(project_root / "data" / "octmnist_28", "train")
    native_caches: dict[int, np.ndarray | None] = {28: base_28_imgs}
    for sz in (64, 224):
        p = project_root / "data" / f"octmnist_{sz}" / "train_images.npy"
        native_caches[sz] = np.load(p, mmap_mode="r") if p.is_file() else None

    # Show 2 representative classes (CNV and Normal) across 28, 64, 224
    demo_classes = [CLASS_META[0], CLASS_META[3]]
    sizes = [28, 64, 224]

    fig, axes = plt.subplots(len(demo_classes), len(sizes), figsize=(10.0, 6.4), facecolor="white")
    for r, (cls_id, short_name, _, _) in enumerate(demo_classes):
        idx = selected[cls_id][0]
        base_u8 = np.asarray(base_28_imgs[idx], dtype=np.uint8)
        for c, sz in enumerate(sizes):
            ax = axes[r, c]
            native_arr = native_caches[sz]
            if native_arr is not None:
                arr = np.asarray(native_arr[idx], dtype=np.uint8)
                src_label = f"Native {sz}×{sz}"
            else:
                pil_img = Image.fromarray(base_u8, mode="L").resize((sz, sz), Image.Resampling.BICUBIC)
                arr = np.asarray(pil_img, dtype=np.uint8)
                src_label = f"Resized {sz}×{sz}\n(from 28×28 bicubic)"

            ax.imshow(arr, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            if r == 0:
                ax.set_title(src_label, fontsize=9.5, fontweight="bold", color=NAVY, pad=6)
            elif native_arr is None:
                ax.set_xlabel(src_label.replace("\n", " "), fontsize=7.5, color=SLATE)
            if c == 0:
                ax.set_ylabel(f"{short_name}\n(train[{idx}])", fontsize=9.5, fontweight="bold", color=NAVY)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#CBD5E1")
                spine.set_linewidth(0.8)

    fig.suptitle(
        "OCTMNIST Resolution Comparison (Native vs. Resized)",
        fontsize=12,
        fontweight="bold",
        color=NAVY,
        y=0.99,
    )
    fig.text(
        0.5,
        0.01,
        "Note: Native 64×64 / 224×224 arrays are used when cached under data/octmnist_{64,224}/; "
        "otherwise images are explicitly labeled as bicubic-resized from 28×28.",
        ha="center",
        fontsize=8,
        color=SLATE,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate OCTMNIST visual documentation figures.")
    parser.add_argument("--data-dir", type=str, default="data/octmnist_28")
    parser.add_argument("--out-dir", type=str, default="docs/images")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = project_root / data_dir
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = project_root / out_dir

    images, labels = _load_split_mmap(data_dir, split="train")
    native_size = int(images.shape[1])
    selected = _select_reproducible_indices(labels, n_per_class=3, seed=args.seed)

    p1 = generate_dataset_overview(images, selected, out_dir / "dataset_overview.png", native_size, dpi=args.dpi)
    p2 = generate_sample_grid(images, selected, out_dir / "sample_oct_images.png", native_size, dpi=args.dpi)
    p3 = generate_resolution_comparison(project_root, selected, out_dir / "resolution_comparison.png", dpi=args.dpi)
    print(f"Generated: {p1}\nGenerated: {p2}\nGenerated: {p3}")


if __name__ == "__main__":
    main()
