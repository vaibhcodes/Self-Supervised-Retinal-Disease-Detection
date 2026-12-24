"""Aggregate genuine experiment outputs across seeds, budgets, and initializations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import load_config


def load_genuine_runs(cfg: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    """Load genuine run metrics from all_54_runs.csv (test) or finetune/*/val_metrics.json (val_only)."""
    artifacts_dir = Path(cfg["artifacts_dir"])
    results_dir = artifacts_dir / "results"
    finetune_dir = artifacts_dir / "finetune"

    all_54_path = results_dir / "all_54_runs.csv"
    if all_54_path.is_file():
        df = pd.read_csv(all_54_path)
        if not df.empty:
            # Enrich with duration_sec, peak_vram_gb, total_epochs, best_epoch from val_metrics.json if present
            durations, vrams, epochs, best_epochs = [], [], [], []
            for _, r in df.iterrows():
                run_id = f"{r['init']}_b{int(r['budget'])}_s{int(r['seed'])}"
                vm_path = finetune_dir / run_id / "val_metrics.json"
                if vm_path.is_file():
                    vm = json.loads(vm_path.read_text(encoding="utf-8"))
                    durations.append(vm.get("duration_sec", np.nan))
                    vrams.append(vm.get("peak_vram_gb", np.nan))
                    epochs.append(vm.get("total_epochs", np.nan))
                    best_epochs.append(vm.get("best_epoch", np.nan))
                else:
                    durations.append(np.nan)
                    vrams.append(np.nan)
                    epochs.append(np.nan)
                    best_epochs.append(np.nan)
            df["duration_sec"] = durations
            df["peak_vram_gb"] = vrams
            df["total_epochs"] = epochs
            df["best_epoch"] = best_epochs
            return df, "test"

    rows: list[dict[str, Any]] = []
    if finetune_dir.is_dir():
        for vm_path in sorted(finetune_dir.glob("*/val_metrics.json")):
            vm = json.loads(vm_path.read_text(encoding="utf-8"))
            m = vm.get("val_metrics", {})
            f1s = m.get("per_class_f1", [np.nan] * 4)
            precs = m.get("per_class_precision", [np.nan] * 4)
            recs = m.get("per_class_recall", [np.nan] * 4)
            rows.append(
                {
                    "init": vm["init_mode"],
                    "budget": int(vm["budget"]),
                    "seed": int(vm["seed"]),
                    "val_macro_f1": float(vm["best_val_macro_f1"]),
                    "val_accuracy": float(m.get("accuracy", np.nan)),
                    "val_balanced_acc": float(m.get("balanced_accuracy", np.nan)),
                    "val_macro_auroc": float(m.get("macro_auroc", np.nan)),
                    "val_ece": float(m.get("ece", np.nan)),
                    "f1_cnv": float(f1s[0]),
                    "f1_dme": float(f1s[1]),
                    "f1_drusen": float(f1s[2]),
                    "f1_normal": float(f1s[3]),
                    "prec_cnv": float(precs[0]),
                    "prec_dme": float(precs[1]),
                    "prec_drusen": float(precs[2]),
                    "prec_normal": float(precs[3]),
                    "rec_cnv": float(recs[0]),
                    "rec_dme": float(recs[1]),
                    "rec_drusen": float(recs[2]),
                    "rec_normal": float(recs[3]),
                    "duration_sec": float(vm.get("duration_sec", np.nan)),
                    "peak_vram_gb": float(vm.get("peak_vram_gb", np.nan)),
                    "total_epochs": int(vm.get("total_epochs", 0)),
                    "best_epoch": int(vm.get("best_epoch", 0)),
                }
            )
    return pd.DataFrame(rows), "val_only"


def _ci95_half_width(vals: np.ndarray) -> float:
    vals = vals[~np.isnan(vals)]
    n = len(vals)
    if n < 2:
        return float("nan")
    se = float(np.std(vals, ddof=1) / np.sqrt(n))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return t_crit * se


def aggregate_experiment_results(cfg: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    """Aggregate genuine runs into final_comparison.csv with mean, std, and 95% t-CI."""
    df, eval_scope = load_genuine_runs(cfg)
    artifacts_dir = Path(cfg["artifacts_dir"])
    art_results = artifacts_dir / "results"
    root_results = Path(__file__).resolve().parents[1] / "results"
    art_results.mkdir(parents=True, exist_ok=True)
    root_results.mkdir(parents=True, exist_ok=True)

    if df.empty:
        empty_df = pd.DataFrame(columns=["init", "budget", "n_seeds", "eval_scope"])
        empty_df.to_csv(art_results / "final_comparison.csv", index=False)
        empty_df.to_csv(root_results / "final_comparison.csv", index=False)
        return empty_df, eval_scope

    numeric_cols = [
        c for c in df.columns if c not in {"init", "budget", "seed"} and pd.api.types.is_numeric_dtype(df[c])
    ]
    agg_rows: list[dict[str, Any]] = []
    for (init_mode, budget), grp in df.groupby(["init", "budget"], sort=True):
        row: dict[str, Any] = {
            "init": init_mode,
            "budget": int(budget),
            "n_seeds": int(len(grp)),
            "eval_scope": eval_scope,
        }
        for col in numeric_cols:
            vals = grp[col].to_numpy(dtype=np.float64)
            valid = vals[~np.isnan(vals)]
            row[f"{col}_mean"] = float(np.mean(valid)) if len(valid) > 0 else float("nan")
            row[f"{col}_std"] = float(np.std(valid, ddof=1)) if len(valid) > 1 else float("nan")
            row[f"{col}_ci95"] = _ci95_half_width(valid)
        agg_rows.append(row)

    agg_df = pd.DataFrame(agg_rows).sort_values(["budget", "init"]).reset_index(drop=True)
    agg_df.to_csv(art_results / "final_comparison.csv", index=False)
    agg_df.to_csv(root_results / "final_comparison.csv", index=False)
    print(f"[aggregate_results] Scope={eval_scope} | Rows={len(agg_df)} | Saved final_comparison.csv")
    return agg_df, eval_scope


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate genuine OCT-SSL results.")
    parser.add_argument("--config", type=str, default="configs/pilot_28.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    aggregate_experiment_results(cfg)


if __name__ == "__main__":
    main()
