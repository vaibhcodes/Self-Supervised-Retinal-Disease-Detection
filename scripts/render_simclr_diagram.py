"""Render conference-quality SimCLR pipeline diagram using real OCTMNIST images."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.augmentations import build_simclr_transform


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    sub: str,
    ec: str,
    fc: str,
    dashed: bool = False,
    ts: float = 9.0,
    ss: float = 7.6,
) -> None:
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.6,
        linestyle="--" if dashed else "-",
        zorder=3,
    )
    ax.add_patch(p)
    if sub:
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center", fontsize=ts, fontweight="bold", color=ec, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=ss, color="#1E293B", zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=ts, fontweight="bold", color=ec, zorder=4)


def _arrow(
    ax: plt.Axes,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: str = "#1B365D",
    dashed: bool = False,
    rad: float = 0.0,
    label: str = "",
    lx: float = 0.0,
    ly: float = 0.0,
) -> None:
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>,head_length=5,head_width=3.2",
        color=color,
        linewidth=1.4,
        linestyle="--" if dashed else "-",
        connectionstyle=f"arc3,rad={rad}",
        zorder=5,
    )
    ax.add_patch(arr)
    if label:
        ax.text(lx, ly, label, ha="center", va="center", fontsize=7.6, color=color, fontweight="bold", zorder=6)


def _place_img(fig: plt.Figure, img_2d: np.ndarray, rect: list[float], title: str, border: str) -> None:
    iax = fig.add_axes(rect)
    iax.imshow(img_2d, cmap="gray", vmin=0, vmax=255, interpolation="lanczos")
    iax.set_title(title, fontsize=8.0, fontweight="bold", color=border, pad=3)
    iax.set_xticks([])
    iax.set_yticks([])
    for sp in iax.spines.values():
        sp.set_edgecolor(border)
        sp.set_linewidth(1.5)


def render_simclr_diagram(root: Path) -> None:
    NAVY = "#1B365D"
    NAVY_BG = "#EFF4FA"
    TEAL = "#0D9488"
    TEAL_BG = "#ECFDF5"
    PURPLE = "#6D28D9"
    PURPLE_BG = "#F5F3FF"
    SLATE = "#475569"

    # Load real OCTMNIST training image (CNV sample #8751) and generate 2 real aug_v1 views
    imgs = np.load(root / "data" / "octmnist_28" / "train_images.npy", mmap_mode="r")
    orig_u8 = np.asarray(imgs[8751], dtype=np.uint8)
    neg_u8 = np.asarray(imgs[12473], dtype=np.uint8)

    torch.manual_seed(42)
    tx = build_simclr_transform("aug_v1", 64)
    v1_t, v2_t = tx(Image.fromarray(orig_u8, mode="L"))

    def _to_u8(t: torch.Tensor) -> np.ndarray:
        arr = ((t[0].numpy() * 0.5) + 0.5).clip(0.0, 1.0)
        return (arr * 255.0).astype(np.uint8)

    v1_u8 = _to_u8(v1_t)
    v2_u8 = _to_u8(v2_t)

    fig = plt.figure(figsize=(16.5, 8.2), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Header
    ax.text(0.5, 0.96, "SimCLR Self-Supervised Pretraining & Downstream Transfer Pipeline", ha="center", va="center", fontsize=14.5, fontweight="bold", color=NAVY)
    ax.text(0.5, 0.925, "Unlabeled Pretraining on 97,477 OCTMNIST Scans (No Classification Labels) | GradCache NT-Xent (micro=64 → effective=256, τ=0.2)", ha="center", va="center", fontsize=9.2, color=SLATE)

    # Pretraining container
    pre_box = FancyBboxPatch((0.02, 0.25), 0.72, 0.64, boxstyle="round,pad=0.01,rounding_size=0.018", facecolor="#FFFFFF", edgecolor=TEAL, linewidth=1.5, zorder=1)
    ax.add_patch(pre_box)
    ax.text(0.38, 0.875, "STAGE A: UNLABELED SIMCLR PRETRAINING (NO LABELS USED)", ha="center", va="center", fontsize=9.2, fontweight="bold", color=TEAL)

    # Downstream container
    ds_box = FancyBboxPatch((0.76, 0.25), 0.22, 0.64, boxstyle="round,pad=0.01,rounding_size=0.018", facecolor="#FFFFFF", edgecolor=PURPLE, linewidth=1.5, zorder=1)
    ax.add_patch(ds_box)
    ax.text(0.87, 0.875, "STAGE B: DOWNSTREAM TRANSFER", ha="center", va="center", fontsize=9.2, fontweight="bold", color=PURPLE)

    # Real image thumbnails (Original x, View A, View B)
    _place_img(fig, orig_u8, [0.035, 0.49, 0.085, 0.17], "Original OCT x\n(Unlabeled)", NAVY)
    _place_img(fig, v1_u8, [0.165, 0.65, 0.085, 0.16], "View A (x_i)\naug_v1..v3", NAVY)
    _place_img(fig, v2_u8, [0.165, 0.31, 0.085, 0.16], "View B (x_j)\naug_v1..v3", NAVY)

    _arrow(ax, (0.125, 0.60), (0.160, 0.71), NAVY, label="t ~ T", lx=0.138, ly=0.68)
    _arrow(ax, (0.125, 0.54), (0.160, 0.41), NAVY, label="t' ~ T", lx=0.138, ly=0.45)

    # Shared-weight ResNet-18 Encoders
    _box(ax, 0.285, 0.66, 0.135, 0.13, "ResNet-18 Encoder f(·)", "fc = Identity()\nOutputs h_i ∈ R^512", TEAL, TEAL_BG)
    _box(ax, 0.285, 0.33, 0.135, 0.13, "ResNet-18 Encoder f(·)", "fc = Identity()\nOutputs h_j ∈ R^512", TEAL, TEAL_BG)
    # Shared weights indicator
    ax.annotate("", xy=(0.352, 0.65), xytext=(0.352, 0.47), arrowprops=dict(arrowstyle="<->", color=TEAL, lw=1.8, ls="--"), zorder=6)
    ax.text(0.352, 0.56, "Shared Weights\n(Identical f(·))", ha="center", va="center", fontsize=8.0, fontweight="bold", color=TEAL, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=TEAL, lw=1.0), zorder=7)

    _arrow(ax, (0.255, 0.725), (0.280, 0.725), NAVY)
    _arrow(ax, (0.255, 0.395), (0.280, 0.395), NAVY)

    # Projection Head MLP + L2 Norm
    _box(ax, 0.455, 0.66, 0.135, 0.13, "Projection Head g(·)", "512 → 512 (BN+ReLU) → 128\nL2-Norm → z_i ∈ R^128", TEAL, TEAL_BG)
    _box(ax, 0.455, 0.33, 0.135, 0.13, "Projection Head g(·)", "512 → 512 (BN+ReLU) → 128\nL2-Norm → z_j ∈ R^128", TEAL, TEAL_BG)

    _arrow(ax, (0.425, 0.725), (0.450, 0.725), TEAL, label="h_i", lx=0.437, ly=0.745)
    _arrow(ax, (0.425, 0.395), (0.450, 0.395), TEAL, label="h_j", lx=0.437, ly=0.415)

    # Cosine Similarity & NT-Xent Loss
    _box(ax, 0.615, 0.42, 0.112, 0.28, "Cosine Sim &\nNT-Xent Loss", "sim(z_i, z_j) / τ\nτ = 0.2 (float32)\n\nGradCache:\n64 → 256 batch\n(512 total views)\n\nAttract Positive\nRepel 510 Negs", NAVY, NAVY_BG)
    _arrow(ax, (0.595, 0.725), (0.615, 0.61), TEAL, label="z_i", lx=0.602, ly=0.69)
    _arrow(ax, (0.595, 0.395), (0.615, 0.50), TEAL, label="z_j", lx=0.602, ly=0.43)

    # Backprop dashed arrow
    _arrow(ax, (0.671, 0.415), (0.352, 0.320), NAVY, dashed=True, rad=-0.18, label="Backprop & Update Encoder + Projector", lx=0.51, ly=0.275)

    # Downstream Transfer (Discard g(.))
    _box(ax, 0.778, 0.64, 0.185, 0.15, "Extract Pretrained Encoder", "Save best_encoder.pt (512-dim)\nDiscard Projection Head g(·)", PURPLE, PURPLE_BG)
    _box(ax, 0.778, 0.34, 0.185, 0.17, "Supervised Classification", "Dropout(0.2) + Linear(512, 4)\nFine-Tune on Labeled Budgets\n(1%, 5%, 10%, 25%, 50%, 100%)", PURPLE, PURPLE_BG)

    _arrow(ax, (0.390, 0.80), (0.773, 0.72), PURPLE, dashed=True, rad=-0.10, label="Transfer f(·) only", lx=0.59, ly=0.835)
    _arrow(ax, (0.870, 0.635), (0.870, 0.520), PURPLE)

    # Positive vs Negative Pair Mini-Demonstration at bottom
    demo_box = FancyBboxPatch((0.02, 0.03), 0.96, 0.185, boxstyle="round,pad=0.008,rounding_size=0.015", facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.2, zorder=1)
    ax.add_patch(demo_box)
    ax.text(0.16, 0.185, "Contrastive Pair Demonstration (Batch Size N=256 → 512 Views)", ha="center", va="center", fontsize=9.0, fontweight="bold", color=NAVY)
    ax.text(0.16, 0.115, "• Positive Pair (z_i, z_j): Two views of the SAME scan → maximize cosine similarity\n• Negative Pairs (510 views): Views from DIFFERENT scans → minimize cosine similarity", ha="center", va="center", fontsize=8.0, color="#1E293B")

    _place_img(fig, v1_u8, [0.43, 0.045, 0.065, 0.125], "View A (x_i)", TEAL)
    _place_img(fig, v2_u8, [0.53, 0.045, 0.065, 0.125], "View B (x_j)", TEAL)
    ax.text(0.512, 0.105, "↔\n+1", ha="center", va="center", fontsize=9.0, fontweight="bold", color=TEAL)

    _place_img(fig, v1_u8, [0.69, 0.045, 0.065, 0.125], "Scan A (x_i)", NAVY)
    _place_img(fig, neg_u8, [0.79, 0.045, 0.065, 0.125], "Other Scan (x_k)", "#B91C1C")
    ax.text(0.772, 0.105, "↔\n-1", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#B91C1C")
    ax.text(0.91, 0.105, "OCT-Safe Augs:\nCrop, HFlip, Affine,\nJitter, Blur/Noise\n(No Vertical Flips)", ha="center", va="center", fontsize=7.8, color=SLATE)

    out_svg = root / "docs" / "images" / "simclr_architecture.svg"
    out_png = root / "docs" / "images" / "simclr_architecture.png"
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format="svg", facecolor="white", bbox_inches="tight")
    fig.savefig(out_png, format="png", dpi=450, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_svg}\nSaved: {out_png}")


if __name__ == "__main__":
    render_simclr_diagram(Path(__file__).resolve().parents[1])
