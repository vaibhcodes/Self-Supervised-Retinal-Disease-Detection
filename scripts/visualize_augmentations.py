"""Generate deterministic visual demonstrations of OCTMNIST preprocessing and SimCLR augmentations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.augmentations import GaussianNoise, GrayscaleTo3Channel, build_simclr_transform

NAVY = "#1B365D"
SLATE = "#475569"
CLASS_NAMES = [(0, "CNV"), (1, "DME"), (2, "Drusen"), (3, "Normal")]


def _tensor_to_vis(t: torch.Tensor) -> np.ndarray:
    """Convert normalized [-1, 1] 3-ch tensor back to [0, 1] grayscale for display."""
    arr = (t[0].numpy() * 0.5) + 0.5
    return np.clip(arr, 0.0, 1.0)


def _load_class_samples(data_dir: Path, seed: int = 42) -> list[tuple[str, int, np.ndarray]]:
    imgs = np.load(data_dir / "train_images.npy", mmap_mode="r")
    lbls = np.load(data_dir / "train_labels.npy", mmap_mode="r")
    rng = np.random.default_rng(seed)
    samples = []
    for cls_id, cls_name in CLASS_NAMES:
        pool = np.where(lbls == cls_id)[0]
        idx = int(rng.choice(pool))
        samples.append((cls_name, idx, np.asarray(imgs[idx], dtype=np.uint8)))
    return samples


def plot_preprocessing_pipeline(
    sample_name: str,
    sample_idx: int,
    img_u8: np.ndarray,
    out_path: Path,
    target_size: int = 64,
    dpi: int = 300,
) -> Path:
    """Original 28x28 -> Resized 64x64 -> Normalized [-1, 1] (visible scale)."""
    pil_orig = Image.fromarray(img_u8, mode="L")
    pil_resized = pil_orig.resize((target_size, target_size), Image.Resampling.BILINEAR)
    t_norm = T.Compose([
        T.ToTensor(),
        GrayscaleTo3Channel(),
        T.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ])(pil_resized)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), facecolor="white")
    panels = [
        (img_u8, f"Original Scan\n({img_u8.shape[0]}×{img_u8.shape[1]} uint8)", 0, 255),
        (np.asarray(pil_resized, dtype=np.uint8), f"Resized Input\n({target_size}×{target_size} Bilinear)", 0, 255),
        (t_norm[0].numpy(), "Normalized Tensor\n(mean=0.5, std=0.5 → [-1, 1])", -1.0, 1.0),
    ]
    for ax, (arr, title, vmin, vmax) in zip(axes, panels):
        im = ax.imshow(arr, cmap="gray", vmin=vmin, vmax=vmax, interpolation="lanczos")
        ax.set_title(title, fontsize=9.5, fontweight="bold", color=NAVY, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")
        if vmax == 1.0:
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(labelsize=7.5)

    fig.suptitle(
        f"Preprocessing Pipeline Demonstration — {sample_name} (train[{sample_idx}], Input Transform Only)",
        fontsize=11.5,
        fontweight="bold",
        color=NAVY,
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_augmentation_examples(
    sample_name: str,
    sample_idx: int,
    img_u8: np.ndarray,
    out_path: Path,
    target_size: int = 64,
    seed: int = 42,
    dpi: int = 300,
) -> Path:
    """Visualize each implemented OCT-safe augmentation step on a real training scan."""
    torch.manual_seed(seed)
    pil_base = Image.fromarray(img_u8, mode="L").resize((target_size, target_size), Image.Resampling.BILINEAR)

    crop_img = T.RandomResizedCrop(size=target_size, scale=(0.2, 1.0))(pil_base)
    hflip_img = TF.hflip(pil_base)
    affine_img = T.RandomAffine(degrees=10, translate=(0.05, 0.05))(pil_base)
    jitter_img = T.ColorJitter(brightness=0.35, contrast=0.35)(pil_base)
    blur_img = T.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))(pil_base)

    t_base = T.ToTensor()(pil_base)
    noise_arr = GaussianNoise(std=0.03)(t_base).squeeze(0).numpy()

    simclr_tx = build_simclr_transform("aug_v2", target_size)
    v1, _ = simclr_tx(Image.fromarray(img_u8, mode="L"))
    final_arr = _tensor_to_vis(v1)

    items = [
        (np.asarray(pil_base), f"Resized Original\n({target_size}×{target_size})"),
        (np.asarray(crop_img), "RandomResizedCrop\nscale=(0.2, 1.0)"),
        (np.asarray(hflip_img), "RandomHorizontalFlip\n(p=0.5; No V-Flip)"),
        (np.asarray(affine_img), "RandomAffine\ndeg=±10°, trans=5%"),
        (np.asarray(jitter_img), "ColorJitter\nbright/contrast=0.35"),
        (np.asarray(blur_img), "GaussianBlur\nk=5, σ=(0.1, 1.5)"),
        (noise_arr, "GaussianNoise (aug_v3)\nstd=0.03"),
        (final_arr, "Final aug_v2 View\n(Combined Pipeline)"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(12.0, 6.2), facecolor="white")
    for ax, (arr, lbl) in zip(axes.flat, items):
        ax.imshow(arr, cmap="gray", vmin=0 if arr.max() > 1.5 else 0.0, vmax=255 if arr.max() > 1.5 else 1.0, interpolation="lanczos")
        ax.set_xlabel(lbl, fontsize=8.2, color=NAVY, fontweight="bold", labelpad=5)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")

    fig.suptitle(
        f"Implemented OCT-Safe Augmentations — {sample_name} (train[{sample_idx}], seed={seed})",
        fontsize=12,
        fontweight="bold",
        color=NAVY,
        y=0.99,
    )
    fig.text(
        0.5,
        0.01,
        "Visual demonstration of input transformations only (not model predictions). Strictly no vertical flips are used.",
        ha="center",
        fontsize=8.0,
        color=SLATE,
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_contrastive_pairs(
    samples: list[tuple[str, int, np.ndarray]],
    out_path: Path,
    target_size: int = 64,
    seed: int = 42,
    dpi: int = 300,
) -> Path:
    """Show Original -> View 1 | View 2 (aug_v2) across all 4 OCTMNIST classes."""
    torch.manual_seed(seed)
    tx = build_simclr_transform("aug_v2", target_size)

    fig, axes = plt.subplots(len(samples), 3, figsize=(8.8, 10.2), facecolor="white")
    col_titles = [
        "Original Scan (28×28)",
        "Augmented View 1 (t ~ aug_v2)",
        "Augmented View 2 (t' ~ aug_v2)",
    ]
    for r, (cls_name, idx, img_u8) in enumerate(samples):
        v1, v2 = tx(Image.fromarray(img_u8, mode="L"))
        row_imgs = [
            (img_u8, 0, 255, f"{cls_name} (train[{idx}])"),
            (_tensor_to_vis(v1), 0.0, 1.0, "Positive View 1"),
            (_tensor_to_vis(v2), 0.0, 1.0, "Positive View 2"),
        ]
        for c, (arr, vmin, vmax, lbl) in enumerate(row_imgs):
            ax = axes[r, c]
            ax.imshow(arr, cmap="gray", vmin=vmin, vmax=vmax, interpolation="lanczos")
            if r == 0:
                ax.set_title(col_titles[c], fontsize=9.2, fontweight="bold", color=NAVY, pad=6)
            ax.set_xlabel(lbl, fontsize=8.0, color=SLATE)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#0D9488" if c > 0 else "#CBD5E1")
                sp.set_linewidth(1.2 if c > 0 else 0.8)

    fig.suptitle(
        "SimCLR Positive Pairs Across All Four OCTMNIST Classes (seed=42)",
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize OCTMNIST preprocessing and SimCLR augmentations.")
    parser.add_argument("--data-dir", type=str, default="data/octmnist_28")
    parser.add_argument("--out-dir", type=str, default="docs/images")
    parser.add_argument("--target-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    data_dir = root / args.data_dir if not Path(args.data_dir).is_absolute() else Path(args.data_dir)
    out_dir = root / args.out_dir if not Path(args.out_dir).is_absolute() else Path(args.out_dir)

    samples = _load_class_samples(data_dir, seed=args.seed)
    cls0, idx0, img0 = samples[0]

    p1 = plot_preprocessing_pipeline(cls0, idx0, img0, out_dir / "preprocessing_pipeline.png", args.target_size, args.dpi)
    p2 = plot_augmentation_examples(cls0, idx0, img0, out_dir / "augmentation_examples.png", args.target_size, args.seed, args.dpi)
    p3 = plot_contrastive_pairs(samples, out_dir / "contrastive_pairs.png", args.target_size, args.seed, args.dpi)
    print(f"Generated:\n- {p1}\n- {p2}\n- {p3}")


if __name__ == "__main__":
    main()
