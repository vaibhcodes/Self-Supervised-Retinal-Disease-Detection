"""Deterministic vector SVG and 300-DPI PNG renderer for the OCT-SSL system architecture."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    edge_color: str,
    fill_color: str,
    dashed: bool = False,
    title_size: float = 9.0,
    sub_size: float = 7.6,
) -> tuple[float, float, float, float]:
    ls = "--" if dashed else "-"
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        facecolor=fill_color,
        edgecolor=edge_color,
        linewidth=1.6,
        linestyle=ls,
        zorder=3,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.65,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=edge_color,
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_size,
            color="#1E293B",
            zorder=4,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=edge_color,
            zorder=4,
        )
    return x, y, w, h


def _draw_phase_container(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    color: str,
) -> None:
    container = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.01,rounding_size=0.018",
        facecolor="#FFFFFF",
        edgecolor=color,
        linewidth=1.4,
        alpha=0.95,
        zorder=1,
    )
    ax.add_patch(container)
    ax.text(
        x + w / 2,
        y + h + 0.018,
        label,
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color=color,
        zorder=4,
    )


def _arrow(
    ax: plt.Axes,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: str = "#334155",
    dashed: bool = False,
    rad: float = 0.0,
) -> None:
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>,head_length=5,head_width=3.2",
        color=color,
        linewidth=1.35,
        linestyle="--" if dashed else "-",
        connectionstyle=f"arc3,rad={rad}",
        zorder=2,
    )
    ax.add_patch(arr)


def render_architecture(out_svg: Path, out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(16.5, 8.2), facecolor="white")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Colors
    NAVY = "#1B365D"
    NAVY_BG = "#EFF4FA"
    TEAL = "#0D9488"
    TEAL_BG = "#ECFDF5"
    PURPLE = "#6D28D9"
    PURPLE_BG = "#F5F3FF"
    GREEN = "#15803D"
    GREEN_BG = "#F0FDF4"
    ORANGE = "#C2410C"
    ORANGE_BG = "#FFF7ED"

    # Title
    ax.text(
        0.5,
        0.965,
        "Self-Supervised Retinal Disease Detection — System Architecture",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color=NAVY,
    )
    ax.text(
        0.5,
        0.932,
        "Controlled ResNet-18 Benchmark on OCTMNIST (Scratch vs. ImageNet vs. SimCLR) with Strict Validation/Test Isolation",
        ha="center",
        va="center",
        fontsize=9.5,
        color="#475569",
    )

    # Phase Containers (Landscape left-to-right)
    _draw_phase_container(ax, 0.015, 0.14, 0.145, 0.72, "PHASE 1: DATA ACQUISITION", NAVY)
    _draw_phase_container(ax, 0.180, 0.28, 0.155, 0.58, "PHASE 2: DATA PREPARATION", NAVY)
    _draw_phase_container(ax, 0.355, 0.28, 0.175, 0.58, "PHASE 3: MODEL INITIALIZATION", PURPLE)
    _draw_phase_container(ax, 0.550, 0.28, 0.145, 0.58, "PHASE 4: TRAINING", PURPLE)
    _draw_phase_container(ax, 0.715, 0.14, 0.130, 0.72, "PHASE 5: EVALUATION", GREEN)
    _draw_phase_container(ax, 0.865, 0.14, 0.120, 0.72, "PHASE 6: ANALYSIS", ORANGE)

    # Phase 1 Boxes
    _draw_box(ax, 0.025, 0.73, 0.125, 0.11, "OCTMNIST Dataset", "109,309 OCT Scans\n4 Classes (CNV, DME,\nDrusen, Normal)", NAVY, NAVY_BG)
    _draw_box(ax, 0.025, 0.54, 0.125, 0.095, "Train Partition", "97,477 Scans\n(Eligible for SSL & FT)", NAVY, NAVY_BG)
    _draw_box(ax, 0.025, 0.36, 0.125, 0.095, "Validation Partition", "10,832 Scans\n(Model Selection Only)", NAVY, NAVY_BG)
    _draw_box(ax, 0.025, 0.17, 0.125, 0.10, "Test Partition", "1,000 Scans\n(Untouched Until P6)", NAVY, NAVY_BG)

    _arrow(ax, (0.0875, 0.72), (0.0875, 0.645), NAVY)
    _arrow(ax, (0.140, 0.73), (0.140, 0.465), NAVY, rad=-0.18)
    _arrow(ax, (0.145, 0.73), (0.145, 0.280), NAVY, rad=-0.22)

    # Phase 2 Boxes
    _draw_box(ax, 0.190, 0.73, 0.135, 0.10, "Integrity Audit", "MD5 Duplicate Check\n& Dedup Sensitivity", NAVY, NAVY_BG)
    _draw_box(ax, 0.190, 0.59, 0.135, 0.10, "Preprocessing & Norm", "uint8 mmap_mode='r'\n3-Ch Grayscale [-1,1]", NAVY, NAVY_BG)
    _draw_box(ax, 0.190, 0.45, 0.135, 0.10, "OCT Augmentations", "aug_v1..v3 (Picklable)\nZero Vertical Flips", NAVY, NAVY_BG)
    _draw_box(ax, 0.190, 0.31, 0.135, 0.10, "Stratified Sampling", "6 Budgets (1–100%)\n× 3 Seeds [42,123,456]", NAVY, NAVY_BG)

    _arrow(ax, (0.150, 0.587), (0.190, 0.78), NAVY)
    _arrow(ax, (0.2575, 0.73), (0.2575, 0.703), NAVY)
    _arrow(ax, (0.2575, 0.59), (0.2575, 0.563), NAVY)
    _arrow(ax, (0.2575, 0.45), (0.2575, 0.423), NAVY)

    # Phase 3 Parallel Branches
    _draw_box(ax, 0.365, 0.71, 0.155, 0.115, "Branch A: Random Init", "ResNet-18 (Scratch)\nSupervised Only", PURPLE, PURPLE_BG)
    _draw_box(ax, 0.365, 0.51, 0.155, 0.115, "Branch B: ImageNet", "ResNet-18 Pretrained\n(IMAGENET1K_V1)", PURPLE, PURPLE_BG)
    _draw_box(ax, 0.365, 0.305, 0.155, 0.135, "Branch C: SimCLR SSL", "Unlabeled Train Only\nGradCache (64→256)\nNT-Xent → best_encoder", TEAL, TEAL_BG)

    _arrow(ax, (0.325, 0.36), (0.365, 0.765), PURPLE)
    _arrow(ax, (0.325, 0.36), (0.365, 0.565), PURPLE)
    _arrow(ax, (0.325, 0.50), (0.365, 0.375), TEAL)

    # Phase 4 Downstream Training
    _draw_box(ax, 0.560, 0.65, 0.125, 0.16, "4-Class Fine-Tuning", "54 Runs (3×6×3)\nAdamW + CosineLR\nAMP & --resume", PURPLE, PURPLE_BG)
    _draw_box(ax, 0.560, 0.31, 0.125, 0.15, "Validation Selection", "Early Stopping on\nVal Macro-F1\n(Test Never Read)", PURPLE, PURPLE_BG)

    _arrow(ax, (0.520, 0.765), (0.560, 0.745), PURPLE)
    _arrow(ax, (0.520, 0.565), (0.560, 0.720), PURPLE)
    _arrow(ax, (0.520, 0.375), (0.560, 0.695), TEAL)
    _arrow(ax, (0.6225, 0.65), (0.6225, 0.473), PURPLE)

    # Validation direct track routed cleanly in the open corridor below Phases 2-3 (y=0.225)
    ax.plot([0.155, 0.172, 0.172, 0.6225], [0.405, 0.405, 0.225, 0.225], color=NAVY, lw=1.35, zorder=2)
    _arrow(ax, (0.6225, 0.225), (0.6225, 0.300), NAVY)

    # Phase 5 Evaluation
    _draw_box(ax, 0.725, 0.56, 0.110, 0.24, "Independent Test\nEvaluation", "Single-Pass\n(1,000 Scans)\nAcc, Macro-F1,\nPrec/Rec, AUROC,\nConfusion Matrix", GREEN, GREEN_BG)
    _draw_box(ax, 0.725, 0.21, 0.110, 0.18, "Confidence &\nCalibration", "ECE, Brier Score,\nVal-Only Temp\nScaling", GREEN, GREEN_BG)

    _arrow(ax, (0.685, 0.385), (0.725, 0.65), GREEN)
    _arrow(ax, (0.685, 0.385), (0.725, 0.30), GREEN)
    # Test direct isolated track routed cleanly along bottom corridor (y=0.165)
    ax.plot([0.155, 0.705, 0.705], [0.195, 0.165, 0.580], color=GREEN, lw=1.35, zorder=2)
    _arrow(ax, (0.705, 0.580), (0.720, 0.580), GREEN)

    # Phase 6 Analysis
    _draw_box(ax, 0.875, 0.68, 0.100, 0.13, "Benchmark &\nLabel Efficiency", "54-Run Registry\nLog-Linear Savings", ORANGE, ORANGE_BG)
    _draw_box(ax, 0.875, 0.50, 0.100, 0.13, "Stats & Curves", "Matched-Seed Tests\n300-DPI Figures", ORANGE, ORANGE_BG)
    _draw_box(ax, 0.875, 0.32, 0.100, 0.13, "Grad-CAM\nInterpretability", "ResNet-18 layer4[-1]\nError Inspection", ORANGE, ORANGE_BG)
    _draw_box(ax, 0.875, 0.17, 0.100, 0.10, "Full 224×224 Run", "Kaggle T4 x2\n(Planned Execution)", ORANGE, ORANGE_BG, dashed=True)

    _arrow(ax, (0.835, 0.68), (0.875, 0.745), ORANGE)
    _arrow(ax, (0.835, 0.64), (0.875, 0.565), ORANGE)
    _arrow(ax, (0.835, 0.30), (0.875, 0.385), ORANGE)
    _arrow(ax, (0.925, 0.32), (0.925, 0.282), ORANGE, dashed=True)

    # Legend at bottom
    legend_items = [
        ("Data Processing", NAVY, NAVY_BG, False),
        ("Self-Supervised Learning", TEAL, TEAL_BG, False),
        ("Model Training", PURPLE, PURPLE_BG, False),
        ("Evaluation", GREEN, GREEN_BG, False),
        ("Research Analysis", ORANGE, ORANGE_BG, False),
        ("Planned Execution", "#475569", "#F8FAFC", True),
    ]
    lx = 0.03
    for lbl, ec, fc, is_dash in legend_items:
        _draw_box(ax, lx, 0.035, 0.130, 0.052, lbl, "", ec, fc, dashed=is_dash, title_size=7.8)
        lx += 0.160

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format="svg", facecolor="white", bbox_inches="tight")
    fig.savefig(out_png, format="png", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved vector SVG: {out_svg}\nSaved 300-DPI PNG: {out_png}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    render_architecture(
        out_svg=root / "docs" / "images" / "system_architecture.svg",
        out_png=root / "docs" / "images" / "system_architecture.png",
    )
