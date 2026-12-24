"""Generate experimental design, label-budget grid, and live status matrix visuals."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import load_config

NAVY = "#1B365D"
TEAL = "#0D9488"
GOLD = "#B8860B"
SLATE = "#64748B"


def _draw_pill(ax: plt.Axes, x: float, y: float, w: float, h: float, title: str, sub: str, ec: str, fc: str) -> None:
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.6,
        zorder=3,
    )
    ax.add_patch(p)
    if sub:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color=ec, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=7.8, color="#1E293B", zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=9.0, fontweight="bold", color=ec, zorder=4)


def _arrow(ax: plt.Axes, p1: tuple[float, float], p2: tuple[float, float], color: str = "#475569") -> None:
    ax.add_patch(
        FancyArrowPatch(
            p1,
            p2,
            arrowstyle="-|>,head_length=4.5,head_width=2.8",
            color=color,
            linewidth=1.25,
            zorder=2,
        )
    )


def render_experimental_design(cfg: dict[str, Any], out_svg: Path) -> Path:
    ft = cfg["finetune"]
    inits = list(ft["inits"])
    budgets = [int(b) for b in ft["budgets"]]
    seeds = [int(s) for s in ft["seeds"]]
    total_runs = len(inits) * len(budgets) * len(seeds)

    fig, ax = plt.subplots(figsize=(14.5, 6.8), facecolor="white")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(0.5, 0.94, "Experimental Design — Controlled 54-Run Benchmark Grid", ha="center", va="center", fontsize=14.5, fontweight="bold", color=NAVY)
    ax.text(0.5, 0.895, f"{len(inits)} Initialization Strategies  ×  {len(budgets)} Labeled-Data Budgets  ×  {len(seeds)} Random Seeds  =  {total_runs} Planned Training Runs", ha="center", va="center", fontsize=10.5, fontweight="bold", color=TEAL)

    # Column headers
    ax.text(0.14, 0.82, "1. Initialization Strategy", ha="center", va="center", fontsize=10.0, fontweight="bold", color=NAVY)
    ax.text(0.45, 0.82, "2. Labeled-Data Budget", ha="center", va="center", fontsize=10.0, fontweight="bold", color=NAVY)
    ax.text(0.72, 0.82, "3. Random Seeds", ha="center", va="center", fontsize=10.0, fontweight="bold", color=NAVY)
    ax.text(0.90, 0.82, "4. Evaluation", ha="center", va="center", fontsize=10.0, fontweight="bold", color=NAVY)

    # Init boxes
    init_meta = [
        ("Random Init (Scratch)", "Weights: None\nBaseline without pretraining", SLATE, "#F8FAFC", 0.63),
        ("ImageNet Pretrained", "Weights: IMAGENET1K_V1\nOut-of-domain transfer", GOLD, "#FEFCE8", 0.41),
        ("SimCLR Pretrained", "Weights: best_encoder.pt\nIn-domain OCT SSL", TEAL, "#ECFDF5", 0.19),
    ]
    for title, sub, ec, fc, y in init_meta:
        _draw_pill(ax, 0.03, y, 0.22, 0.14, title, sub, ec, fc)

    # Budget boxes
    budget_ys = np.linspace(0.69, 0.15, len(budgets))
    for b, by in zip(budgets, budget_ys):
        _draw_pill(ax, 0.37, float(by), 0.16, 0.072, f"{b}% Labeled", "", NAVY, "#EFF4FA")
        for _, _, ec, _, iy in init_meta:
            _arrow(ax, (0.255, iy + 0.07), (0.365, float(by) + 0.036), ec)

    # Seed boxes
    seed_ys = [0.60, 0.41, 0.22]
    for s, sy in zip(seeds, seed_ys):
        _draw_pill(ax, 0.64, sy, 0.15, 0.10, f"Seed {s}", "Matched split", NAVY, "#EFF4FA")
        for by in budget_ys:
            _arrow(ax, (0.535, float(by) + 0.036), (0.635, sy + 0.05), "#94A3B8")

    # Summary + Eval box
    _draw_pill(ax, 0.82, 0.36, 0.16, 0.22, f"{total_runs} Total Runs", "Val Macro-F1\nModel Selection\n+\nUntouched Test\n(1,000 Scans)", "#15803D", "#F0FDF4")
    for sy in seed_ys:
        _arrow(ax, (0.795, sy + 0.05), (0.815, 0.47), "#15803D")

    ax.text(0.5, 0.05, "All competing initializations share identical stratified subsets (splits.json), ResNet-18 backbone, AdamW + CosineLR, and validation-only selection.", ha="center", va="center", fontsize=8.5, color="#475569")

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format="svg", facecolor="white", bbox_inches="tight")
    fig.savefig(out_svg.with_suffix(".png"), format="png", dpi=450, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out_svg


def render_label_efficiency(cfg: dict[str, Any], out_png: Path) -> Path:
    data_dir = Path(cfg["data_dir"])
    splits_path = data_dir / "splits.json"
    counts: dict[int, int] = {}
    num_train = 97477
    if splits_path.is_file():
        sp = json.loads(splits_path.read_text(encoding="utf-8"))
        num_train = int(sp.get("num_train", 97477))
        for b in [int(x) for x in cfg["finetune"]["budgets"]]:
            counts[b] = len(sp["splits"][f"b{b}_s42"])
    else:
        for b in [int(x) for x in cfg["finetune"]["budgets"]]:
            counts[b] = int(round(num_train * b / 100.0))

    budgets = [int(x) for x in cfg["finetune"]["budgets"]]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.2), facecolor="white")
    for ax, b in zip(axes.flat, budgets):
        # 10x10 waffle grid = 100 cells (1% per cell)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.set_aspect("equal")
        filled = b
        for idx in range(100):
            r = 9 - (idx // 10)
            c = idx % 10
            is_labeled = idx < filled
            rect = Rectangle(
                (c + 0.08, r + 0.08),
                0.84,
                0.84,
                facecolor=TEAL if is_labeled else "#E2E8F0",
                edgecolor="white",
                linewidth=0.6,
            )
            ax.add_patch(rect)
        ax.set_title(f"{b}% Labeled Budget\n({counts[b]:,} / {num_train:,} scans)", fontsize=10.0, fontweight="bold", color=NAVY, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)

    fig.suptitle("Labeled Training Data Availability per Budget (10×10 Grid = 100% of 97,477 Scans)", fontsize=12.5, fontweight="bold", color=NAVY, y=0.98)
    fig.text(0.5, 0.015, "Teal cells = labeled training samples available for supervised fine-tuning; Gray cells = unlabeled remainder.", ha="center", fontsize=8.5, color="#475569")
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=450, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out_png


def render_experiment_status(cfg: dict[str, Any], out_png: Path) -> Path:
    ft = cfg["finetune"]
    inits = list(ft["inits"])
    budgets = [int(b) for b in ft["budgets"]]
    seeds = [int(s) for s in ft["seeds"]]

    tracker_path = Path(cfg["artifacts_dir"]) / "finetune" / "run_tracker.csv"
    rows_map: dict[str, dict[str, str]] = {}
    if tracker_path.is_file():
        with tracker_path.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows_map[row["run_id"]] = row

    status_colors = {
        "completed": "#15803D",
        "running": "#D97706",
        "failed": "#DC2626",
        "pending": "#E2E8F0",
    }
    counts = {"completed": 0, "running": 0, "failed": 0, "pending": 0}

    cols = [(b, s) for b in budgets for s in seeds]
    fig, ax = plt.subplots(figsize=(15.5, 4.6), facecolor="white")
    ax.set_xlim(-0.5, len(cols) - 0.5)
    ax.set_ylim(-0.5, len(inits) - 0.5)

    for r_idx, init_mode in enumerate(reversed(inits)):
        for c_idx, (b, s) in enumerate(cols):
            rid = f"{init_mode}_b{b}_s{s}"
            row = rows_map.get(rid, {})
            st = row.get("status", "pending").strip().lower()
            if st not in status_colors:
                st = "pending"
            counts[st] += 1
            fc = status_colors[st]
            rect = Rectangle((c_idx - 0.44, r_idx - 0.38), 0.88, 0.76, facecolor=fc, edgecolor="white", linewidth=1.4)
            ax.add_patch(rect)
            if st == "completed" and row.get("best_val_macro_f1"):
                f1_val = float(row["best_val_macro_f1"])
                ax.text(c_idx, r_idx, f"{f1_val:.3f}", ha="center", va="center", fontsize=7.2, fontweight="bold", color="white")
            elif st in {"running", "failed"}:
                ax.text(c_idx, r_idx, st[0].upper(), ha="center", va="center", fontsize=8.0, fontweight="bold", color="white")

    ax.set_yticks(range(len(inits)))
    ax.set_yticklabels([i.upper() for i in reversed(inits)], fontsize=9.5, fontweight="bold", color=NAVY)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"{b}%\ns{s}" for b, s in cols], fontsize=7.5, color="#334155")

    # Group dividers between budgets
    for k in range(1, len(budgets)):
        ax.axvline(k * len(seeds) - 0.5, color="#94A3B8", linestyle="--", linewidth=0.9)

    ax.set_title(
        f"Pilot ({cfg['exp_name']}) 54-Run Execution Status — "
        f"Completed: {counts['completed']} | Running: {counts['running']} | "
        f"Failed: {counts['failed']} | Pending: {counts['pending']}",
        fontsize=11.5,
        fontweight="bold",
        color=NAVY,
        pad=12,
    )

    legend_handles = [
        Rectangle((0, 0), 1, 1, fc=status_colors[k], label=f"{k.title()} ({counts[k]})")
        for k in ["completed", "running", "failed", "pending"]
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, frameon=False, fontsize=8.8)
    for sp in ax.spines.values():
        sp.set_visible(False)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=450, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate experimental design and status visuals.")
    parser.add_argument("--config", type=str, default="configs/pilot_28.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = Path(__file__).resolve().parents[1]
    img_dir = root / "docs" / "images"

    p1 = render_experimental_design(cfg, img_dir / "experimental_design.svg")
    p2 = render_label_efficiency(cfg, img_dir / "label_efficiency.png")
    p3 = render_experiment_status(cfg, img_dir / "experiment_status.png")
    print(f"Generated:\n- {p1}\n- {p2}\n- {p3}")


if __name__ == "__main__":
    main()
