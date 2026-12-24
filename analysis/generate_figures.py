"""Generate publication-quality 300-DPI figures strictly from genuine experiment outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.aggregate_results import aggregate_experiment_results, load_genuine_runs
from src.utils.config import load_config

COLORS = {
    "simclr": "#1B365D",
    "imagenet": "#B8860B",
    "scratch": "#64748B",
}
LABELS = {
    "simclr": "SimCLR (ResNet-18)",
    "imagenet": "ImageNet (ResNet-18)",
    "scratch": "Scratch (ResNet-18)",
}


def generate_all_figures(cfg: dict[str, Any]) -> list[Path]:
    """Create figures from genuine available data without fabricating missing runs."""
    agg_df, eval_scope = aggregate_experiment_results(cfg)
    raw_df, _ = load_genuine_runs(cfg)

    artifacts_dir = Path(cfg["artifacts_dir"])
    fig_dirs = [
        artifacts_dir / "results" / "figures",
        Path(__file__).resolve().parents[1] / "results" / "figures",
    ]
    for d in fig_dirs:
        d.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    dpi = int(cfg.get("eval", {}).get("dpi", 300))

    def _save(fig: plt.Figure, filename: str) -> None:
        for d in fig_dirs:
            out = d / filename
            fig.savefig(out, dpi=dpi, bbox_inches="tight")
            saved.append(out)
        plt.close(fig)

    # 1 & 2. Accuracy & Macro-F1 vs labeled-data percentage
    if not agg_df.empty:
        f1_col = "test_macro_f1_mean" if eval_scope == "test" else "val_macro_f1_mean"
        f1_std = "test_macro_f1_std" if eval_scope == "test" else "val_macro_f1_std"
        acc_col = "test_accuracy_mean" if eval_scope == "test" else "val_accuracy_mean"
        acc_std = "test_accuracy_std" if eval_scope == "test" else "val_accuracy_std"

        for metric_col, std_col, title, fname in [
            (acc_col, acc_std, f"Accuracy vs. Label Budget ({eval_scope})", "fig_accuracy_vs_budget.png"),
            (f1_col, f1_std, f"Macro-F1 vs. Label Budget ({eval_scope})", "fig_macro_f1_vs_budget.png"),
        ]:
            fig, ax = plt.subplots(figsize=(7.5, 4.8))
            for init_mode in ["scratch", "imagenet", "simclr"]:
                sub = agg_df[agg_df["init"] == init_mode].sort_values("budget")
                if sub.empty:
                    continue
                x = sub["budget"].to_numpy()
                y = sub[metric_col].to_numpy()
                s = np.nan_to_num(sub[std_col].to_numpy(), nan=0.0)
                ax.errorbar(x, y, yerr=s, marker="o", capsize=4, label=LABELS[init_mode], color=COLORS[init_mode], lw=2)
            ax.set_xscale("log")
            ax.set_xticks([1, 5, 10, 25, 50, 100])
            ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.set_xlabel("Labeled Training Data (%)")
            ax.set_ylabel(title.split(" vs.")[0])
            ax.set_title(title)
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend()
            _save(fig, fname)

    # 3. Training & validation loss curves from genuine training_history CSVs
    hist_dir = artifacts_dir / "results" / "training_history"
    hist_files = sorted(hist_dir.glob("*_history.csv")) if hist_dir.is_dir() else []
    if hist_files:
        fig, ax = plt.subplots(figsize=(8.0, 4.8))
        for hf in hist_files[:12]:
            hdf = pd.read_csv(hf)
            run_name = hf.stem.replace("_history", "")
            init_key = run_name.split("_")[0]
            c = COLORS.get(init_key, "#333333")
            ax.plot(hdf["epoch"], hdf["train_loss"], linestyle="-", color=c, alpha=0.85, label=f"{run_name} train")
            ax.plot(hdf["epoch"], hdf["val_loss"], linestyle="--", color=c, alpha=0.85, label=f"{run_name} val")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.set_title("Genuine Fine-Tuning Train & Validation Loss Curves")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8, ncol=2)
        _save(fig, "fig_train_val_loss_curves.png")

    # 4. Computational cost vs predictive performance
    if not raw_df.empty and "duration_sec" in raw_df.columns:
        f1_col = "test_macro_f1" if eval_scope == "test" else "val_macro_f1"
        fig, ax = plt.subplots(figsize=(7.0, 4.6))
        for init_mode in ["scratch", "imagenet", "simclr"]:
            sub = raw_df[raw_df["init"] == init_mode]
            if sub.empty:
                continue
            ax.scatter(sub["duration_sec"], sub[f1_col], color=COLORS[init_mode], label=LABELS[init_mode], s=60, alpha=0.85)
        ax.set_xlabel("Training Wall Time (s)")
        ax.set_ylabel(f"Macro-F1 ({eval_scope})")
        ax.set_title("Computational Cost vs. Predictive Performance")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend()
        _save(fig, "fig_compute_vs_performance.png")

    # 5. Per-class F1 / Precision / Recall bar chart
    if not raw_df.empty:
        fig, ax = plt.subplots(figsize=(8.0, 4.8))
        classes = ["cnv", "dme", "drusen", "normal"]
        x = np.arange(len(classes))
        width = 0.25
        for idx, init_mode in enumerate(["scratch", "imagenet", "simclr"]):
            sub = raw_df[raw_df["init"] == init_mode]
            if sub.empty:
                continue
            means = [float(sub[f"f1_{c}"].mean()) for c in classes]
            ax.bar(x + (idx - 1) * width, means, width, label=LABELS[init_mode], color=COLORS[init_mode])
        ax.set_xticks(x)
        ax.set_xticklabels([c.upper() for c in classes])
        ax.set_ylabel("Mean F1 Score")
        ax.set_title(f"Per-Class F1 Across Available Runs ({eval_scope})")
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend()
        _save(fig, "fig_per_class_comparison.png")

    print(f"[generate_figures] Generated {len(saved)} figure file(s).")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication figures from genuine outputs.")
    parser.add_argument("--config", type=str, default="configs/pilot_28.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    generate_all_figures(cfg)


if __name__ == "__main__":
    main()
