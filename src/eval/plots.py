"""Pipeline 9: Publication-quality 300-DPI Navy/Gold/Slate plots, markdown summary, and HTML dashboard."""

from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.config import load_config

PALETTE = {
    "simclr": "#1B365D",    # Navy
    "imagenet": "#B8860B",  # Gold
    "scratch": "#64748B",   # Slate Gray
}
LABELS = {
    "simclr": "SimCLR (ResNet-18)",
    "imagenet": "ImageNet (ResNet-18)",
    "scratch": "Scratch (ResNet-18)",
}
MARKERS = {
    "simclr": "o",
    "imagenet": "s",
    "scratch": "^",
}


def _save_fig(fig: plt.Figure, paths: list[Path], dpi: int) -> None:
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_fig1_label_efficiency(
    summary_df: pd.DataFrame,
    figures_dir: Path,
    results_dir: Path,
    dpi: int,
) -> Path:
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    budgets = sorted(summary_df["budget"].unique().tolist())

    for init_mode in ("scratch", "imagenet", "simclr"):
        sub = summary_df[summary_df["init"] == init_mode].sort_values("budget")
        if sub.empty:
            continue
        x = sub["budget"].to_numpy(dtype=np.float64)
        y = sub["test_macro_f1_mean"].to_numpy(dtype=np.float64)
        s = sub["test_macro_f1_std"].to_numpy(dtype=np.float64)
        color = PALETTE[init_mode]
        ax.plot(
            x,
            y,
            label=LABELS[init_mode],
            color=color,
            marker=MARKERS[init_mode],
            linewidth=2.4,
            markersize=7,
        )
        ax.fill_between(x, np.clip(y - s, 0.0, 1.0), np.clip(y + s, 0.0, 1.0), color=color, alpha=0.14)

    ax.set_xscale("log")
    ax.set_xticks(budgets)
    ax.set_xticklabels([f"{b}%" for b in budgets])
    ax.set_xlabel("Labeled Training Budget (% of 97,477)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Test Macro F1 (mean ± std)", fontsize=11, fontweight="bold")
    ax.set_title("Label Efficiency on OCTMNIST Test Set", fontsize=13, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=10, loc="lower right")

    out_fig = figures_dir / "fig1_label_efficiency_macro_f1.png"
    out_root = results_dir / "label_efficiency_curve.png"
    _save_fig(fig, [out_fig, out_root], dpi)
    return out_fig


def _plot_fig2_secondary_metrics(
    summary_df: pd.DataFrame,
    figures_dir: Path,
    dpi: int,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    budgets = sorted(summary_df["budget"].unique().tolist())
    specs = [
        ("test_balanced_acc", "Test Balanced Accuracy"),
        ("test_macro_auroc", "Test Macro AUROC (OvR)"),
    ]

    for ax, (metric, ylabel) in zip(axes, specs):
        for init_mode in ("scratch", "imagenet", "simclr"):
            sub = summary_df[summary_df["init"] == init_mode].sort_values("budget")
            if sub.empty:
                continue
            x = sub["budget"].to_numpy(dtype=np.float64)
            y = sub[f"{metric}_mean"].to_numpy(dtype=np.float64)
            s = sub[f"{metric}_std"].to_numpy(dtype=np.float64)
            color = PALETTE[init_mode]
            ax.plot(
                x,
                y,
                label=LABELS[init_mode],
                color=color,
                marker=MARKERS[init_mode],
                linewidth=2.2,
                markersize=6.5,
            )
            ax.fill_between(x, np.clip(y - s, 0.0, 1.0), np.clip(y + s, 0.0, 1.0), color=color, alpha=0.14)

        ax.set_xscale("log")
        ax.set_xticks(budgets)
        ax.set_xticklabels([f"{b}%" for b in budgets])
        ax.set_xlabel("Labeled Budget (%)", fontsize=10.5, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=10.5, fontweight="bold")
        ax.set_title(ylabel, fontsize=12, fontweight="bold")
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        ax.legend(frameon=True, fontsize=9, loc="lower right")

    fig.tight_layout()
    out_fig = figures_dir / "fig2_secondary_metrics.png"
    _save_fig(fig, [out_fig], dpi)
    return out_fig


def _plot_fig3_per_class_f1(
    summary_df: pd.DataFrame,
    figures_dir: Path,
    class_names: list[str],
    dpi: int,
) -> Path:
    budgets_available = sorted(summary_df["budget"].unique().tolist())
    target_budgets = [b for b in (1, 10) if b in budgets_available]
    if not target_budgets:
        target_budgets = budgets_available[:2]

    fig, axes = plt.subplots(1, len(target_budgets), figsize=(6.6 * len(target_budgets), 4.8), squeeze=False)
    f1_cols = ["f1_cnv_mean", "f1_dme_mean", "f1_drusen_mean", "f1_normal_mean"]
    x_pos = np.arange(len(class_names))
    width = 0.25

    for col_idx, budget in enumerate(target_budgets):
        ax = axes[0, col_idx]
        for offset_idx, init_mode in enumerate(("scratch", "imagenet", "simclr")):
            sub = summary_df[(summary_df["init"] == init_mode) & (summary_df["budget"] == budget)]
            if sub.empty:
                continue
            vals = [float(sub.iloc[0][c]) for c in f1_cols]
            ax.bar(
                x_pos + (offset_idx - 1) * width,
                vals,
                width=width,
                label=LABELS[init_mode],
                color=PALETTE[init_mode],
                edgecolor="white",
                linewidth=0.6,
            )

        ax.set_xticks(x_pos)
        ax.set_xticklabels(class_names, fontsize=10, fontweight="bold")
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Per-Class Test F1", fontsize=10.5, fontweight="bold")
        ax.set_title(f"Per-Class F1 @ {budget}% Label Budget", fontsize=12, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=True, fontsize=9, loc="lower right")

    fig.tight_layout()
    out_fig = figures_dir / "fig3_per_class_f1_low_budget.png"
    _save_fig(fig, [out_fig], dpi)
    return out_fig


def _plot_fig4_confusion_matrices(
    cm_data: dict[str, Any],
    figures_dir: Path,
    results_dir: Path,
    class_names: list[str],
    dpi: int,
) -> Path:
    grouped_sum = cm_data.get("grouped_sum", {})
    target_budgets = [10, 100]
    inits = ["scratch", "imagenet", "simclr"]

    fig, axes = plt.subplots(len(target_budgets), len(inits), figsize=(12.6, 8.2))
    for r_idx, budget in enumerate(target_budgets):
        for c_idx, init_mode in enumerate(inits):
            ax = axes[r_idx, c_idx]
            key = f"{init_mode}_b{budget}"
            raw_cm = np.asarray(grouped_sum.get(key, np.zeros((4, 4))), dtype=np.float64)
            row_sums = raw_cm.sum(axis=1, keepdims=True)
            norm_cm = np.divide(raw_cm, row_sums, out=np.zeros_like(raw_cm), where=row_sums > 0)

            im = ax.imshow(norm_cm, cmap="Blues", vmin=0.0, vmax=1.0)
            ax.set_xticks(range(len(class_names)))
            ax.set_yticks(range(len(class_names)))
            ax.set_xticklabels(class_names, rotation=30, ha="right", fontsize=8.5)
            ax.set_yticklabels(class_names, fontsize=8.5)
            ax.set_title(f"{init_mode.upper()} @ {budget}%", fontsize=10.5, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel("True Class", fontsize=9.5, fontweight="bold")
            if r_idx == len(target_budgets) - 1:
                ax.set_xlabel("Predicted Class", fontsize=9.5, fontweight="bold")

            for i in range(norm_cm.shape[0]):
                for j in range(norm_cm.shape[1]):
                    val = norm_cm[i, j]
                    txt_color = "white" if val > 0.5 else "#0F172A"
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=8)

    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.75, label="Row-Normalized Recall")
    fig.suptitle("Normalized Test Confusion Matrices (Aggregated Across 3 Seeds)", fontsize=13, fontweight="bold")
    out_fig = figures_dir / "fig4_confusion_matrices.png"
    out_root = results_dir / "confusion_matrices_grid.png"
    _save_fig(fig, [out_fig, out_root], dpi)
    return out_fig


def _plot_fig5_pretrain_ablation(
    artifacts_dir: Path,
    figures_dir: Path,
    dpi: int,
) -> Path:
    pretrain_dir = artifacts_dir / "pretrain"
    ablation_path = pretrain_dir / "ablation_val_probe.json"

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    ax_bar, ax_loss = axes

    aug_colors = {"aug_v1": "#64748B", "aug_v2": "#B8860B", "aug_v3": "#1B365D"}

    if ablation_path.is_file():
        with ablation_path.open("r", encoding="utf-8") as f:
            ablation = json.load(f)
        rows = ablation.get("ablations", [])
        augs = [str(r["aug_version"]) for r in rows]
        scores = [float(r["val_probe_macro_f1"]) for r in rows]
        colors = [aug_colors.get(a, "#1B365D") for a in augs]
        bars = ax_bar.bar(augs, scores, color=colors, width=0.52)
        for bar, score in zip(bars, scores):
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2.0,
                score + 0.01,
                f"{score:.4f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )
        ax_bar.set_ylim(0.0, min(1.05, max(scores, default=0.5) + 0.12))
        ax_bar.set_title(
            f"Val-Only Linear Probe (Winner: {ablation.get('winner_aug', 'N/A')})",
            fontsize=11.5,
            fontweight="bold",
        )
    else:
        ax_bar.text(0.5, 0.5, "No ablation_val_probe.json found", ha="center", va="center")
        ax_bar.set_title("Val-Only Linear Probe", fontsize=11.5, fontweight="bold")

    ax_bar.set_ylabel("Val Probe Macro F1", fontsize=10.5, fontweight="bold")
    ax_bar.grid(True, axis="y", linestyle="--", alpha=0.35)

    has_loss = False
    for aug in ("aug_v1", "aug_v2", "aug_v3"):
        hist_path = pretrain_dir / aug / "pretrain_history.csv"
        if hist_path.is_file():
            hdf = pd.read_csv(hist_path)
            if not hdf.empty and "epoch" in hdf.columns and "loss" in hdf.columns:
                ax_loss.plot(
                    hdf["epoch"],
                    hdf["loss"],
                    label=aug,
                    color=aug_colors.get(aug, "#1B365D"),
                    linewidth=2.0,
                    marker="o",
                    markersize=4,
                )
                has_loss = True

    if has_loss:
        ax_loss.legend(frameon=True, fontsize=9.5)
    else:
        ax_loss.text(0.5, 0.5, "No pretrain_history.csv found", ha="center", va="center")
    ax_loss.set_xlabel("Pre-training Epoch", fontsize=10.5, fontweight="bold")
    ax_loss.set_ylabel("NT-Xent Loss", fontsize=10.5, fontweight="bold")
    ax_loss.set_title("SimCLR Pre-training Loss Curves", fontsize=11.5, fontweight="bold")
    ax_loss.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    out_fig = figures_dir / "fig5_pretrain_ablation.png"
    _save_fig(fig, [out_fig], dpi)
    return out_fig


def _df_to_markdown(df: pd.DataFrame) -> str:
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        vals = []
        for c in headers:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                vals.append(f"{v:.4f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _write_experiment_summary(
    cfg: dict[str, Any],
    summary_df: pd.DataFrame,
    label_savings: dict[str, Any],
    audit_report: dict[str, Any],
    ablation_report: dict[str, Any],
    out_path: Path,
) -> None:
    lines: list[str] = [
        f"# Experiment Summary: `{cfg['exp_name']}`",
        "",
        f"- **Mode:** `{cfg.get('mode', 'unknown')}` (`source_size={cfg['source_size']}`, `image_size={cfg['image_size']}`)",
        "- **Backbone:** `ResNet-18` (512-dim)",
        "",
        "## 1. Dataset & Leakage Audit",
    ]
    if audit_report:
        splits_info = audit_report.get("splits", {})
        for sp_name, sp_data in splits_info.items():
            lines.append(
                f"- **{sp_name}:** `{sp_data.get('num_samples', 'N/A')}` samples | "
                f"class_counts={sp_data.get('class_counts', {})}"
            )
        lines.append(
            f"- **Cross-split exact MD5 duplicates:** `{audit_report.get('cross_split_exact_duplicates', 'N/A')}`"
        )
    else:
        lines.append("- Audit report not found.")

    lines.extend(["", "## 2. SimCLR Pre-training Augmentation Ablation (Val-Only Probe)"])
    if ablation_report:
        lines.append(
            f"- **Winning Augmentation:** `{ablation_report.get('winner_aug', 'N/A')}` "
            f"(Val Macro F1 = `{ablation_report.get('winner_val_probe_macro_f1', 0.0):.4f}`)"
        )
        ab_df = pd.DataFrame(ablation_report.get("ablations", []))
        if not ab_df.empty:
            cols = [c for c in ("aug_version", "val_probe_macro_f1", "val_probe_accuracy", "final_loss") if c in ab_df.columns]
            lines.extend(["", _df_to_markdown(ab_df[cols])])
    else:
        lines.append("- Pre-training ablation report not found.")

    lines.extend(["", "## 3. Test-Set Performance (Mean ± Std Across 3 Seeds)"])
    display_cols = [
        "init",
        "budget",
        "test_macro_f1_mean",
        "test_macro_f1_std",
        "test_balanced_acc_mean",
        "test_macro_auroc_mean",
        "test_ece_mean",
    ]
    existing_cols = [c for c in display_cols if c in summary_df.columns]
    lines.extend(["", _df_to_markdown(summary_df[existing_cols])])

    lines.extend(["", "## 4. Label-Efficiency Savings (Log-Linear Interpolation)"])
    comps = label_savings.get("comparisons", {})
    if comps:
        sav_rows = []
        for k, v in comps.items():
            sav_rows.append(
                {
                    "comparison": k,
                    "target_macro_f1": v.get("target_macro_f1"),
                    "matched_budget_pct": v.get("matched_budget_pct") if v.get("matched_budget_pct") is not None else "Not reached",
                    "savings_pct": v.get("savings_pct"),
                    "status": v.get("status"),
                }
            )
        lines.extend(["", _df_to_markdown(pd.DataFrame(sav_rows))])
    else:
        lines.append("- No label savings comparisons available.")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _encode_png_b64(path: Path) -> str:
    if not path.is_file():
        return ""
    raw = path.read_bytes()
    return base64.b64encode(raw).decode("ascii")


def _write_dashboard_html(
    cfg: dict[str, Any],
    summary_df: pd.DataFrame,
    label_savings: dict[str, Any],
    audit_report: dict[str, Any],
    image_paths: list[tuple[str, Path]],
    out_path: Path,
) -> None:
    sav_rows = []
    for k, v in label_savings.get("comparisons", {}).items():
        sav_rows.append(
            {
                "Comparison": k,
                "Target Macro F1": f"{v.get('target_macro_f1', 0.0):.4f}",
                "SimCLR Max F1": f"{v.get('simclr_max_macro_f1', 0.0):.4f}",
                "Matched Budget (%)": (
                    f"{v['matched_budget_pct']:.2f}%"
                    if v.get("matched_budget_pct") is not None
                    else "Not reached"
                ),
                "Label Savings (%)": f"{v.get('savings_pct', 0.0):.2f}%",
                "Status": str(v.get("status", "")),
            }
        )
    sav_html = pd.DataFrame(sav_rows).to_html(index=False, classes="data-table") if sav_rows else "<p>No label savings data.</p>"

    summary_disp = summary_df[
        [
            c
            for c in (
                "init",
                "budget",
                "test_macro_f1_mean",
                "test_macro_f1_std",
                "test_accuracy_mean",
                "test_balanced_acc_mean",
                "test_macro_auroc_mean",
                "test_ece_mean",
            )
            if c in summary_df.columns
        ]
    ].copy()
    for col in summary_disp.columns:
        if col not in ("init", "budget"):
            summary_disp[col] = summary_disp[col].map(lambda x: f"{x:.4f}")
    summary_html = summary_disp.to_html(index=False, classes="data-table")

    img_blocks: list[str] = []
    for title, path in image_paths:
        b64 = _encode_png_b64(path)
        if b64:
            img_blocks.append(
                f"""
                <div class="card">
                  <h3>{html.escape(title)}</h3>
                  <img src="data:image/png;base64,{b64}" alt="{html.escape(title)}" />
                </div>
                """
            )

    audit_html = ""
    if audit_report:
        dups = audit_report.get("cross_split_exact_duplicates", "N/A")
        audit_html = f"<p><strong>Cross-split exact MD5 duplicates:</strong> {html.escape(str(dups))}</p>"

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>OCT SSL Benchmark Dashboard - {html.escape(str(cfg['exp_name']))}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #F8FAFC; color: #0F172A; }}
  header {{ background: #1B365D; color: #FFFFFF; padding: 24px 36px; border-bottom: 4px solid #B8860B; }}
  header h1 {{ margin: 0 0 6px 0; font-size: 24px; }}
  header p {{ margin: 0; color: #E2E8F0; font-size: 14px; }}
  main {{ max-width: 1280px; margin: 24px auto; padding: 0 20px 48px 20px; }}
  h2 {{ color: #1B365D; border-left: 4px solid #B8860B; padding-left: 10px; margin-top: 32px; }}
  .card {{ background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 8px; padding: 18px; margin-bottom: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.06); }}
  .card img {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
  .data-table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  .data-table th {{ background: #1B365D; color: #FFFFFF; text-align: left; padding: 8px 10px; }}
  .data-table td {{ border-bottom: 1px solid #E2E8F0; padding: 7px 10px; }}
  .data-table tr:nth-child(even) {{ background: #F8FAFC; }}
</style>
</head>
<body>
<header>
  <h1>OCTMNIST Contrastive SSL Benchmark: {html.escape(str(cfg['exp_name']))}</h1>
  <p>ResNet-18 (Scratch vs. ImageNet vs. SimCLR GradCache) | Image Size: {int(cfg['image_size'])}x{int(cfg['image_size'])}</p>
</header>
<main>
  <h2>Audit &amp; Label Efficiency Summary</h2>
  <div class="card">
    {audit_html}
    {sav_html}
  </div>
  <h2>Test-Set Metrics (Mean &amp; Std Across 3 Seeds)</h2>
  <div class="card" style="overflow-x:auto;">
    {summary_html}
  </div>
  <h2>Figures &amp; Grad-CAM Interpretability</h2>
  {"".join(img_blocks)}
</main>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")


def generate_plots_and_reports(cfg: dict[str, Any]) -> dict[str, str]:
    """Generate all P9 300-DPI figures, EXPERIMENT_SUMMARY.md, and dashboard.html."""
    artifacts_dir = Path(cfg["artifacts_dir"])
    results_dir = artifacts_dir / "results"
    figures_dir = results_dir / "figures"
    gradcam_dir = results_dir / "gradcam"
    figures_dir.mkdir(parents=True, exist_ok=True)

    summary_path = results_dir / "summary_mean_std.csv"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing {summary_path}. Run evaluate_test first.")
    summary_df = pd.read_csv(summary_path)

    label_savings_path = results_dir / "label_savings.json"
    label_savings: dict[str, Any] = {}
    if label_savings_path.is_file():
        with label_savings_path.open("r", encoding="utf-8") as f:
            label_savings = json.load(f)

    cm_path = results_dir / "confusion_matrices.json"
    cm_data: dict[str, Any] = {}
    if cm_path.is_file():
        with cm_path.open("r", encoding="utf-8") as f:
            cm_data = json.load(f)

    audit_path = artifacts_dir / "audit" / "audit_report.json"
    audit_report: dict[str, Any] = {}
    if audit_path.is_file():
        with audit_path.open("r", encoding="utf-8") as f:
            audit_report = json.load(f)

    ablation_path = artifacts_dir / "pretrain" / "ablation_val_probe.json"
    ablation_report: dict[str, Any] = {}
    if ablation_path.is_file():
        with ablation_path.open("r", encoding="utf-8") as f:
            ablation_report = json.load(f)

    class_names = list(cfg.get("class_names", ["CNV", "DME", "Drusen", "Normal"]))
    dpi = int(cfg["eval"].get("dpi", 300))

    fig1 = _plot_fig1_label_efficiency(summary_df, figures_dir, results_dir, dpi)
    fig2 = _plot_fig2_secondary_metrics(summary_df, figures_dir, dpi)
    fig3 = _plot_fig3_per_class_f1(summary_df, figures_dir, class_names, dpi)
    fig4 = _plot_fig4_confusion_matrices(cm_data, figures_dir, results_dir, class_names, dpi)
    fig5 = _plot_fig5_pretrain_ablation(artifacts_dir, figures_dir, dpi)

    md_path = results_dir / "EXPERIMENT_SUMMARY.md"
    _write_experiment_summary(
        cfg=cfg,
        summary_df=summary_df,
        label_savings=label_savings,
        audit_report=audit_report,
        ablation_report=ablation_report,
        out_path=md_path,
    )

    html_path = results_dir / "dashboard.html"
    dashboard_images = [
        ("Figure 1: Label Efficiency (Test Macro F1)", fig1),
        ("Figure 2: Secondary Metrics (Balanced Accuracy & Macro AUROC)", fig2),
        ("Figure 3: Per-Class F1 at Low Label Budgets", fig3),
        ("Figure 4: Normalized Confusion Matrices (10% vs 100%)", fig4),
        ("Figure 5: SimCLR Pre-training Ablation & Loss Curves", fig5),
        ("Grad-CAM 4-Class Comparison", gradcam_dir / "gradcam_4class_grid.png"),
        ("Grad-CAM Disagreement Cases", gradcam_dir / "gradcam_disagreement_grid.png"),
    ]
    _write_dashboard_html(
        cfg=cfg,
        summary_df=summary_df,
        label_savings=label_savings,
        audit_report=audit_report,
        image_paths=dashboard_images,
        out_path=html_path,
    )

    print(f"[P9] Saved 5 figures to {figures_dir}, {md_path}, and {html_path}")
    return {
        "fig1": str(fig1),
        "fig2": str(fig2),
        "fig3": str(fig3),
        "fig4": str(fig4),
        "fig5": str(fig5),
        "experiment_summary": str(md_path),
        "dashboard": str(html_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 300-DPI figures, EXPERIMENT_SUMMARY.md, and dashboard.html."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config (e.g. configs/pilot_28.yaml).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    generate_plots_and_reports(cfg)


if __name__ == "__main__":
    main()
