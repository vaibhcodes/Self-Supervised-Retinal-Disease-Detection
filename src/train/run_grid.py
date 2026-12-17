"""Pipeline 5: 54-run supervised fine-tuning grid orchestrator with run_tracker.csv."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from src.train.finetune import run_finetune
from src.utils.config import load_config


TRACKER_FIELDS = [
    "run_id",
    "init",
    "budget",
    "seed",
    "status",
    "best_val_macro_f1",
    "best_epoch",
    "duration_sec",
]


def _load_tracker(tracker_path: Path) -> dict[str, dict[str, Any]]:
    """Load existing run_tracker.csv rows keyed by run_id."""
    rows: dict[str, dict[str, Any]] = {}
    if not tracker_path.is_file():
        return rows
    with tracker_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows[row["run_id"]] = dict(row)
    return rows


def _write_tracker(tracker_path: Path, ordered_rows: list[dict[str, Any]]) -> None:
    """Write run_tracker.csv atomically."""
    tracker_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = tracker_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TRACKER_FIELDS)
        writer.writeheader()
        writer.writerows(ordered_rows)
    tmp_path.replace(tracker_path)


def run_grid(cfg: dict[str, Any], resume: bool = False) -> Path:
    """Execute the full 3 inits x 6 budgets x 3 seeds (54 runs) fine-tuning grid."""
    ft_cfg = cfg["finetune"]
    inits = list(ft_cfg["inits"])
    budgets = [int(b) for b in ft_cfg["budgets"]]
    seeds = [int(s) for s in ft_cfg["seeds"]]

    finetune_dir = Path(cfg["artifacts_dir"]) / "finetune"
    finetune_dir.mkdir(parents=True, exist_ok=True)
    tracker_path = finetune_dir / "run_tracker.csv"

    existing = _load_tracker(tracker_path) if resume else {}
    grid_rows: dict[str, dict[str, Any]] = {}
    run_specs: list[tuple[str, str, int, int]] = []

    for init_mode in inits:
        for budget in budgets:
            for seed in seeds:
                run_id = f"{init_mode}_b{budget}_s{seed}"
                run_specs.append((run_id, init_mode, budget, seed))
                if run_id in existing and existing[run_id].get("status") == "completed":
                    grid_rows[run_id] = existing[run_id]
                else:
                    grid_rows[run_id] = {
                        "run_id": run_id,
                        "init": init_mode,
                        "budget": budget,
                        "seed": seed,
                        "status": "pending",
                        "best_val_macro_f1": "",
                        "best_epoch": "",
                        "duration_sec": "",
                    }

    _write_tracker(tracker_path, [grid_rows[r[0]] for r in run_specs])

    total_runs = len(run_specs)
    for idx, (run_id, init_mode, budget, seed) in enumerate(run_specs, start=1):
        best_model_path = finetune_dir / run_id / "best_model.pt"
        if resume and grid_rows[run_id]["status"] == "completed" and best_model_path.is_file():
            print(f"[{idx}/{total_runs}] Skipping completed run {run_id}.")
            continue

        grid_rows[run_id]["status"] = "running"
        _write_tracker(tracker_path, [grid_rows[r[0]] for r in run_specs])

        print(f"[{idx}/{total_runs}] Running {run_id}...")
        try:
            summary = run_finetune(
                cfg=cfg,
                init_mode=init_mode,
                budget=budget,
                seed=seed,
                resume=resume,
            )
            grid_rows[run_id] = {
                "run_id": run_id,
                "init": init_mode,
                "budget": budget,
                "seed": seed,
                "status": "completed",
                "best_val_macro_f1": f"{summary['best_val_macro_f1']:.6f}",
                "best_epoch": summary["best_epoch"],
                "duration_sec": summary["duration_sec"],
            }
            _write_tracker(tracker_path, [grid_rows[r[0]] for r in run_specs])
        except Exception:
            grid_rows[run_id]["status"] = "failed"
            _write_tracker(tracker_path, [grid_rows[r[0]] for r in run_specs])
            raise

    print(f"Grid complete ({total_runs} runs). Tracker saved to {tracker_path}")
    return tracker_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pipeline 5: Run all 54 fine-tuning configs with run_tracker.csv."
    )
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip completed runs in run_tracker.csv and resume incomplete ones.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_grid(cfg=cfg, resume=args.resume)


if __name__ == "__main__":
    main()
