"""Pipeline 7: Log-linear interpolation of SimCLR label-efficiency savings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.config import load_config


def _interpolate_budget_for_target(
    budgets: np.ndarray,
    scores: np.ndarray,
    target_score: float,
    baseline_budget: float,
) -> dict[str, Any]:
    """Find minimum SimCLR budget (%) matching target_score via log10-linear interpolation."""
    if len(budgets) == 0 or len(scores) == 0:
        return {
            "target_macro_f1": float(target_score),
            "simclr_max_macro_f1": 0.0,
            "matched_budget_pct": None,
            "savings_pct": 0.0,
            "label_reduction_factor": 1.0,
            "status": "Not reached",
        }

    order = np.argsort(budgets)
    b_sorted = budgets[order].astype(np.float64)
    s_sorted = scores[order].astype(np.float64)
    max_simclr = float(np.nanmax(s_sorted))

    if np.isnan(target_score) or max_simclr < target_score:
        return {
            "target_macro_f1": float(target_score),
            "simclr_max_macro_f1": max_simclr,
            "matched_budget_pct": None,
            "savings_pct": 0.0,
            "label_reduction_factor": 1.0,
            "status": "Not reached",
        }

    if s_sorted[0] >= target_score:
        matched_b = float(b_sorted[0])
        savings = max(0.0, (baseline_budget - matched_b) / baseline_budget * 100.0)
        factor = float(baseline_budget / matched_b) if matched_b > 0 else 1.0
        return {
            "target_macro_f1": float(target_score),
            "simclr_max_macro_f1": max_simclr,
            "matched_budget_pct": matched_b,
            "savings_pct": float(savings),
            "label_reduction_factor": factor,
            "status": "Reached at minimum budget",
        }

    matched_b: float | None = None
    for idx in range(len(b_sorted) - 1):
        y0, y1 = float(s_sorted[idx]), float(s_sorted[idx + 1])
        b0, b1 = float(b_sorted[idx]), float(b_sorted[idx + 1])
        if y0 < target_score <= y1:
            if abs(y1 - y0) < 1e-12:
                matched_b = b1
            else:
                frac = (target_score - y0) / (y1 - y0)
                log_b = np.log10(b0) + frac * (np.log10(b1) - np.log10(b0))
                matched_b = float(10.0 ** log_b)
            break

    if matched_b is None:
        return {
            "target_macro_f1": float(target_score),
            "simclr_max_macro_f1": max_simclr,
            "matched_budget_pct": None,
            "savings_pct": 0.0,
            "label_reduction_factor": 1.0,
            "status": "Not reached",
        }

    savings = max(0.0, (baseline_budget - matched_b) / baseline_budget * 100.0)
    factor = float(baseline_budget / matched_b) if matched_b > 0 else 1.0
    return {
        "target_macro_f1": float(target_score),
        "simclr_max_macro_f1": max_simclr,
        "matched_budget_pct": float(matched_b),
        "savings_pct": float(savings),
        "label_reduction_factor": factor,
        "status": "Reached",
    }


def _lookup_score(df: pd.DataFrame, init_mode: str, budget: int) -> float | None:
    sub = df[(df["init"] == init_mode) & (df["budget"] == budget)]
    if sub.empty:
        return None
    return float(sub.iloc[0]["test_macro_f1_mean"])


def compute_label_savings(cfg: dict[str, Any]) -> dict[str, Any]:
    """Compute log-linear label savings of SimCLR vs Scratch and ImageNet baselines."""
    artifacts_dir = Path(cfg["artifacts_dir"])
    results_dir = artifacts_dir / "results"
    summary_path = results_dir / "summary_mean_std.csv"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Summary metrics file not found: {summary_path}. Run evaluate_test first."
        )

    df = pd.read_csv(summary_path)
    simclr_df = df[df["init"] == "simclr"].sort_values("budget")
    if simclr_df.empty:
        raise ValueError("No 'simclr' rows found in summary_mean_std.csv")

    budgets = simclr_df["budget"].to_numpy(dtype=np.float64)
    scores = simclr_df["test_macro_f1_mean"].to_numpy(dtype=np.float64)

    target_specs = [
        ("scratch_at_100", "scratch", 100),
        ("imagenet_at_100", "imagenet", 100),
        ("scratch_at_50", "scratch", 50),
        ("imagenet_at_50", "imagenet", 50),
    ]

    comparisons: dict[str, Any] = {}
    table_rows: list[dict[str, Any]] = []

    for key, base_init, base_budget in target_specs:
        target_f1 = _lookup_score(df, base_init, base_budget)
        if target_f1 is None:
            continue
        res = _interpolate_budget_for_target(
            budgets=budgets,
            scores=scores,
            target_score=target_f1,
            baseline_budget=float(base_budget),
        )
        res["baseline_init"] = base_init
        res["baseline_budget_pct"] = int(base_budget)
        comparisons[key] = res

        table_rows.append(
            {
                "comparison": key,
                "baseline_init": base_init,
                "baseline_budget_pct": int(base_budget),
                "target_macro_f1": round(res["target_macro_f1"], 6),
                "simclr_max_macro_f1": round(res["simclr_max_macro_f1"], 6),
                "matched_simclr_budget_pct": (
                    round(res["matched_budget_pct"], 4)
                    if res["matched_budget_pct"] is not None
                    else "Not reached"
                ),
                "savings_pct": round(res["savings_pct"], 2),
                "label_reduction_factor": round(res["label_reduction_factor"], 2),
                "status": res["status"],
            }
        )

    payload = {
        "exp_name": cfg["exp_name"],
        "simclr_curve": [
            {"budget_pct": int(b), "test_macro_f1_mean": float(s)}
            for b, s in zip(budgets, scores)
        ],
        "comparisons": comparisons,
    }

    json_path = results_dir / "label_savings.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    csv_path = results_dir / "label_savings_table.csv"
    pd.DataFrame(table_rows).to_csv(csv_path, index=False)

    print(f"[P7] Saved {json_path} and {csv_path}")
    for key, res in comparisons.items():
        print(
            f"  - {key}: target={res['target_macro_f1']:.4f}, "
            f"matched_budget={res['matched_budget_pct']}, "
            f"savings={res['savings_pct']:.2f}% ({res['status']})"
        )
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute log-linear label savings from summary_mean_std.csv."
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
    compute_label_savings(cfg)


if __name__ == "__main__":
    main()
