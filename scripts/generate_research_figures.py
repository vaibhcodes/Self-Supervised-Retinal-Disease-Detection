"""Generate publication-quality PNG & SVG research figures strictly from genuine outputs."""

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
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import load_config

COLORS = {
    "scratch": "#64748B",   # Gray
    "imagenet": "#1D4ED8",  # Blue
    "simclr": "#0D9488",    # Teal
}
LABELS = {
    "scratch": "Random Init (Scratch)",
    "imagenet": "ImageNet Pretrained",
    "simclr": "SimCLR Pretrained",
}
NAVY = "#1B365D"


def _save_both(fig: plt.Figure, out_dir: Path, stem: str, dpi: int = 300) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_p = out_dir / f"{stem}.png"
    svg_p = out_dir / f"{stem}.svg"
    fig.savefig(png_p, dpi=dpi, facecolor="white", bbox_inches="tight")
    fig.savefig(svg_p, format="svg", facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return [png_p, svg_p]


def _load_completed_runs(cfg: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    art_dir = Path(cfg["artifacts_dir"])
    all_54 = art_dir / "results" / "all_54_runs.csv"
    ft_dir = art_dir / "finetune"

    if all_54.is_file():
        df = pd.read_csv(all_54)
        if not df.empty:
            return df, "test"

    rows: list[dict[str, Any]] = []
    if ft_dir.is_dir():
        for vm_p in sorted(ft_dir.glob("*/val_metrics.json")):
            vm = json.loads(vm_p.read_text(encoding="utf-8"))
            m = vm.get("val_metrics", {})
            f1s = m.get("per_class_f1", [np.nan] * 4)
            precs = m.get("per_class_precision", [np.nan] * 4)
            recs = m.get("per_class_recall", [np.nan] * 4)
            rows.append({
                "run_id": vm["run_id"],
                "init": vm["init_mode"],
                "budget": int(vm["budget"]),
                "seed": int(vm["seed"]),
                "macro_f1": float(vm["best_val_macro_f1"]),
                "accuracy": float(m.get("accuracy", np.nan)),
                "balanced_acc": float(m.get("balanced_accuracy", np.nan)),
                "macro_auroc": float(m.get("macro_auroc", np.nan)),
                "duration_sec": float(vm.get("duration_sec", np.nan)),
                "peak_vram_gb": float(vm.get("peak_vram_gb", np.nan)),
                "total_epochs": int(vm.get("total_epochs", 0)),
                "best_epoch": int(vm.get("best_epoch", 0)),
                "confusion_matrix": m.get("confusion_matrix"),
                "f1_cnv": float(f1s[0]), "f1_dme": float(f1s[1]), "f1_drusen": float(f1s[2]), "f1_normal": float(f1s[3]),
                "prec_cnv": float(precs[0]), "prec_dme": float(precs[1]), "prec_drusen": float(precs[2]), "prec_normal": float(precs[3]),
                "rec_cnv": float(recs[0]), "rec_dme": float(recs[1]), "rec_drusen": float(recs[2]), "rec_normal": float(recs[3]),
            })
    return pd.DataFrame(rows), "val_only (preliminary)"


def generate_figures(cfg: dict[str, Any], out_dir: Path) -> dict[str, list[str]]:
    sns.set_theme(style="whitegrid", context="paper")
    art_dir = Path(cfg["artifacts_dir"])
    dpi = max(550, int(cfg.get("eval", {}).get("dpi", 300)))
    df, scope = _load_completed_runs(cfg)
    n_completed = len(df)
    generated: dict[str, list[str]] = {}

    # 1. SimCLR NT-Xent Pretraining Loss Curve (genuine completed aug histories)
    pre_dir = art_dir / "pretrain"
    aug_csvs = sorted(pre_dir.glob("aug_*/pretrain_history.csv")) if pre_dir.is_dir() else []
    if aug_csvs:
        fig, ax = plt.subplots(figsize=(7.2, 4.4), facecolor="white")
        for csv_p in aug_csvs:
            hdf = pd.read_csv(csv_p)
            if hdf.empty:
                continue
            aug_name = csv_p.parent.name
            ax.plot(hdf["epoch"], hdf["loss"], marker="o", lw=2.2, color=COLORS["simclr"], label=f"SimCLR {aug_name} ({len(hdf)} epochs)")
        ax.set_xlabel("Pretraining Epoch")
        ax.set_ylabel("NT-Xent Contrastive Loss")
        ax.set_title(f"SimCLR NT-Xent Pretraining Loss ({len(aug_csvs)}/3 augmentations logged)", fontweight="bold", color=NAVY)
        ax.legend()
        generated["simclr_pretrain_loss"] = [str(p) for p in _save_both(fig, out_dir, "simclr_pretrain_loss", dpi)]

    if df.empty:
        print("No completed fine-tuning runs found; skipping downstream figures.")
        return generated

    # 2. Training & Validation Loss Curves
    ft_dir = art_dir / "finetune"
    hist_paths = [ft_dir / rid / "train_history.csv" for rid in df["run_id"] if (ft_dir / rid / "train_history.csv").is_file()]
    if hist_paths:
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5), facecolor="white")
        for hp in hist_paths:
            rid = hp.parent.name
            init_k = rid.split("_")[0]
            hdf = pd.read_csv(hp)
            c = COLORS[init_k]
            axes[0].plot(hdf["epoch"], hdf["train_loss"], lw=1.8, linestyle="-", color=c, label=f"{rid} train")
            axes[0].plot(hdf["epoch"], hdf["val_loss"], lw=1.8, linestyle="--", color=c, alpha=0.85, label=f"{rid} val")
            axes[1].plot(hdf["epoch"], hdf["val_macro_f1"], marker="o", markersize=3.5, lw=1.8, color=c, label=f"{rid} val Macro-F1")
        axes[0].set_title(f"Train & Validation Loss (n={n_completed}/54, {scope})", fontweight="bold", color=NAVY)
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Cross-Entropy Loss")
        axes[0].legend(fontsize=7.5)
        axes[1].set_title(f"Validation Macro-F1 Convergence (n={n_completed}/54)", fontweight="bold", color=NAVY)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Validation Macro-F1")
        axes[1].legend(fontsize=7.5)
        generated["train_val_loss_curves"] = [str(p) for p in _save_both(fig, out_dir, "train_val_loss_curves", dpi)]

    # 3. Confusion Matrices for each available model
    cm_rows = df[df["confusion_matrix"].notna()]
    if not cm_rows.empty:
        cls_names = list(cfg.get("class_names", ["CNV", "DME", "Drusen", "Normal"]))
        n_m = len(cm_rows)
        fig, axes = plt.subplots(1, n_m, figsize=(5.2 * n_m, 4.4), facecolor="white")
        if n_m == 1:
            axes = [axes]
        for ax, (_, r) in zip(axes, cm_rows.iterrows()):
            cm = np.asarray(r["confusion_matrix"], dtype=np.float64)
            cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
            sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, xticklabels=cls_names, yticklabels=cls_names, ax=ax, cbar=False)
            ax.set_title(f"{r['run_id']}\nMacro-F1={r['macro_f1']:.3f} ({scope})", fontsize=9.5, fontweight="bold", color=NAVY)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
        fig.suptitle(f"Normalized Confusion Matrices (n={n_completed}/54 Completed Runs)", fontweight="bold", color=NAVY, y=1.02)
        generated["confusion_matrices"] = [str(p) for p in _save_both(fig, out_dir, "confusion_matrices", dpi)]

    # 4. Per-class Precision, Recall & F1 comparison
    cls_keys = ["cnv", "dme", "drusen", "normal"]
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4), facecolor="white")
    for ax, prefix, mtitle in zip(axes, ["prec", "rec", "f1"], ["Precision", "Recall", "F1-Score"]):
        long_rows = []
        for _, r in df.iterrows():
            for ck in cls_keys:
                long_rows.append({"Class": ck.upper(), "Score": float(r[f"{prefix}_{ck}"]), "Init": r["init"]})
        ldf = pd.DataFrame(long_rows)
        sns.barplot(data=ldf, x="Class", y="Score", hue="Init", palette=COLORS, ax=ax, errorbar="sd")
        ax.set_ylim(0, 1.05)
        ax.set_title(f"Per-Class {mtitle} (n={n_completed}/54)", fontweight="bold", color=NAVY)
        ax.legend(title="Init", fontsize=8)
    fig.suptitle(f"Per-Class Performance Breakdown ({scope})", fontweight="bold", color=NAVY, y=1.02)
    generated["per_class_metrics"] = [str(p) for p in _save_both(fig, out_dir, "per_class_metrics", dpi)]

    # 5. Computational Cost (Time & Peak VRAM) vs Predictive Performance
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2), facecolor="white")
    sns.barplot(data=df, x="init", y="duration_sec", hue="init", palette=COLORS, ax=axes[0], legend=False, errorbar="sd")
    axes[0].set_title(f"Training Time (n={n_completed}/54)", fontweight="bold", color=NAVY)
    axes[0].set_ylabel("Wall Time (s)")
    axes[0].set_xlabel("Initialization")

    sns.barplot(data=df, x="init", y="peak_vram_gb", hue="init", palette=COLORS, ax=axes[1], legend=False, errorbar="sd")
    axes[1].set_title(f"Peak GPU VRAM (n={n_completed}/54)", fontweight="bold", color=NAVY)
    axes[1].set_ylabel("Peak Allocated VRAM (GB)")
    axes[1].set_xlabel("Initialization")

    sns.scatterplot(data=df, x="duration_sec", y="macro_f1", hue="init", palette=COLORS, s=110, ax=axes[2])
    axes[2].set_title(f"Cost vs. Macro-F1 ({scope})", fontweight="bold", color=NAVY)
    axes[2].set_xlabel("Training Time (s)")
    axes[2].set_ylabel("Macro-F1")
    generated["compute_cost_and_performance"] = [str(p) for p in _save_both(fig, out_dir, "compute_cost_and_performance", dpi)]

    # 6. Multi-budget curves (ONLY if >= 2 distinct budgets exist)
    if df["budget"].nunique() >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), facecolor="white")
        for ax, col, ylabel in [(axes[0], "accuracy", "Accuracy"), (axes[1], "macro_f1", "Macro-F1")]:
            for init_k in ["scratch", "imagenet", "simclr"]:
                sub = df[df["init"] == init_k]
                if sub.empty:
                    continue
                grp = sub.groupby("budget")[col].agg(["mean", "std"]).reset_index()
                ax.errorbar(grp["budget"], grp["mean"], yerr=grp["std"].fillna(0.0), marker="o", capsize=4, lw=2, color=COLORS[init_k], label=LABELS[init_k])
            ax.set_xscale("log")
            ax.set_xticks([1, 5, 10, 25, 50, 100])
            ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.set_xlabel("Labeled Data (%)")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{ylabel} vs. Label Budget (n={n_completed}/54, {scope})", fontweight="bold", color=NAVY)
            ax.legend()
        generated["budget_scaling_curves"] = [str(p) for p in _save_both(fig, out_dir, "budget_scaling_curves", dpi)]
    else:
        print(f"Skipping multi-budget curves: only {df['budget'].nunique()} budget(s) completed so far (no fabrication).")

    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication-quality research figures.")
    parser.add_argument("--config", type=str, default="configs/pilot_28.yaml")
    parser.add_argument("--out-dir", type=str, default="docs/images/results")
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = Path(__file__).resolve().parents[1]
    out_dir = root / args.out_dir if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    res = generate_figures(cfg, out_dir)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
