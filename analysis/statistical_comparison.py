"""Matched-seed statistical comparisons, label savings, and failure-case analysis."""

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
from analysis.aggregate_results import load_genuine_runs
from src.utils.config import load_config


def compute_matched_comparisons(df: pd.DataFrame, eval_scope: str) -> list[dict[str, Any]]:
    """Compute paired differences across matched (budget, seed) subsets."""
    if df.empty:
        return []

    primary_f1 = "test_macro_f1" if eval_scope == "test" else "val_macro_f1"
    primary_acc = "test_accuracy" if eval_scope == "test" else "val_accuracy"

    pairs = [("simclr", "scratch"), ("simclr", "imagenet"), ("imagenet", "scratch")]
    results: list[dict[str, Any]] = []

    for budget in sorted(df["budget"].unique()):
        sub_b = df[df["budget"] == budget]
        for a, b in pairs:
            df_a = sub_b[sub_b["init"] == a].set_index("seed")
            df_b = sub_b[sub_b["init"] == b].set_index("seed")
            common_seeds = sorted(set(df_a.index) & set(df_b.index))
            if not common_seeds:
                continue

            f1_a = df_a.loc[common_seeds, primary_f1].to_numpy(dtype=np.float64)
            f1_b = df_b.loc[common_seeds, primary_f1].to_numpy(dtype=np.float64)
            acc_a = df_a.loc[common_seeds, primary_acc].to_numpy(dtype=np.float64)
            acc_b = df_b.loc[common_seeds, primary_acc].to_numpy(dtype=np.float64)

            diff_f1 = f1_a - f1_b
            diff_acc = acc_a - acc_b
            rel_f1_pct = float(np.mean(diff_f1) / max(1e-8, float(np.mean(f1_b))) * 100.0)

            p_val = float("nan")
            t_stat = float("nan")
            if len(common_seeds) >= 2 and float(np.std(diff_f1, ddof=1)) > 0.0:
                t_res = stats.ttest_rel(f1_a, f1_b)
                t_stat = float(t_res.statistic)
                p_val = float(t_res.pvalue)

            results.append(
                {
                    "budget": int(budget),
                    "comparison": f"{a}_vs_{b}",
                    "n_matched_seeds": len(common_seeds),
                    "matched_seeds": [int(s) for s in common_seeds],
                    "mean_f1_a": round(float(np.mean(f1_a)), 6),
                    "mean_f1_b": round(float(np.mean(f1_b)), 6),
                    "abs_delta_f1": round(float(np.mean(diff_f1)), 6),
                    "rel_delta_f1_pct": round(rel_f1_pct, 2),
                    "abs_delta_acc": round(float(np.mean(diff_acc)), 6),
                    "paired_t_stat": None if np.isnan(t_stat) else round(t_stat, 4),
                    "paired_p_value": None if np.isnan(p_val) else round(p_val, 6),
                    "note": "Low statistical power (df=n-1); treat p-values as exploratory only."
                    if len(common_seeds) <= 3
                    else "",
                }
            )
    return results


def run_statistical_analysis(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run statistical comparisons on genuine runs and save statistical_comparison.json."""
    df, eval_scope = load_genuine_runs(cfg)
    artifacts_dir = Path(cfg["artifacts_dir"])
    art_results = artifacts_dir / "results"
    root_results = Path(__file__).resolve().parents[1] / "results"
    art_results.mkdir(parents=True, exist_ok=True)
    root_results.mkdir(parents=True, exist_ok=True)

    failed_runs: list[dict[str, Any]] = []
    failed_csv = art_results / "failed_runs.csv"
    if failed_csv.is_file():
        fdf = pd.read_csv(failed_csv)
        failed_runs = fdf.to_dict(orient="records")

    payload: dict[str, Any] = {
        "exp_name": cfg.get("exp_name"),
        "eval_scope": eval_scope,
        "completed_run_count": int(len(df)),
        "planned_run_count": 54,
        "matched_comparisons": compute_matched_comparisons(df, eval_scope),
        "failed_or_incomplete_runs": failed_runs,
        "statistical_limitations": [
            "With at most 3 seeds per (init, budget) cell (df=2), two-sided paired t-tests require |t| >= 4.303 for alpha=0.05 and cannot reliably detect moderate effects.",
            "Validation split contains 1,349 images (12.45%) with exact MD5 duplicates in train; validation-based comparisons should be cross-checked with dedup_val_indices.json.",
        ],
    }

    for out_dir in (art_results, root_results):
        with (out_dir / "statistical_comparison.json").open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    print(
        f"[statistical_comparison] Completed={len(df)}/54 ({eval_scope}) | "
        f"Comparisons={len(payload['matched_comparisons'])}"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run statistical comparisons on genuine OCT-SSL outputs.")
    parser.add_argument("--config", type=str, default="configs/pilot_28.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_statistical_analysis(cfg)


if __name__ == "__main__":
    main()
