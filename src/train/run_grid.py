"""Pipeline 5: 54-run supervised fine-tuning grid orchestrator with run_tracker.csv."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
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
    "peak_vram_gb",
    "error_message",
    "updated_at",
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
        writer = csv.DictWriter(f, fieldnames=TRACKER_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ordered_rows)
    tmp_path.replace(tracker_path)


def _sync_results_registries(results_dir: Path, ordered_rows: list[dict[str, Any]]) -> None:
    """Maintain experiment_registry.csv, completed_runs.csv, and failed_runs.csv under results/."""
    results_dir.mkdir(parents=True, exist_ok=True)
    _write_tracker(results_dir / "experiment_registry.csv", ordered_rows)
    _write_tracker(
        results_dir / "completed_runs.csv",
        [r for r in ordered_rows if r.get("status") == "completed"],
    )
    _write_tracker(
        results_dir / "failed_runs.csv",
        [r for r in ordered_rows if r.get("status") in {"failed", "incomplete"}],
    )


def run_grid(cfg: dict[str, Any], resume: bool = False, fail_fast: bool = False) -> Path:
    """Execute the full 3 inits x 6 budgets x 3 seeds (54 runs) fine-tuning grid."""
    ft_cfg = cfg["finetune"]
    inits = list(ft_cfg["inits"])
    budgets = [int(b) for b in ft_cfg["budgets"]]
    seeds = [int(s) for s in ft_cfg["seeds"]]

    finetune_dir = Path(cfg["artifacts_dir"]) / "finetune"
    finetune_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path(cfg["artifacts_dir"]) / "results"
    tracker_path = finetune_dir / "run_tracker.csv"

    existing = _load_tracker(tracker_path) if resume else {}
    grid_rows: dict[str, dict[str, Any]] = {}
    run_specs: list[tuple[str, str, int, int]] = []

    for init_mode in inits:
        for budget in budgets:
            for seed in seeds:
                run_id = f"{init_mode}_b{budget}_s{seed}"
                run_specs.append((run_id, init_mode, budget, seed))
                val_metrics_path = finetune_dir / run_id / "val_metrics.json"
                best_model_path = finetune_dir / run_id / "best_model.pt"
                if run_id in existing and existing[run_id].get("status") == "completed":
                    row = dict(existing[run_id])
                    row.setdefault("peak_vram_gb", "")
                    row.setdefault("error_message", "")
                    row.setdefault("updated_at", "")
                    grid_rows[run_id] = row
                elif resume and val_metrics_path.is_file() and best_model_path.is_file():
                    import json as _json
                    with val_metrics_path.open("r", encoding="utf-8") as _f:
                        _vm = _json.load(_f)
                    grid_rows[run_id] = {
                        "run_id": run_id,
                        "init": init_mode,
                        "budget": budget,
                        "seed": seed,
                        "status": "completed",
                        "best_val_macro_f1": f"{float(_vm.get('best_val_macro_f1', 0.0)):.6f}",
                        "best_epoch": _vm.get("best_epoch", ""),
                        "duration_sec": _vm.get("duration_sec", ""),
                        "peak_vram_gb": _vm.get("peak_vram_gb", ""),
                        "error_message": "",
                        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    }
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
                        "peak_vram_gb": "",
                        "error_message": "",
                        "updated_at": "",
                    }

    ordered = [grid_rows[r[0]] for r in run_specs]
    _write_tracker(tracker_path, ordered)
    _sync_results_registries(results_dir, ordered)

    total_runs = len(run_specs)
    for idx, (run_id, init_mode, budget, seed) in enumerate(run_specs, start=1):
        best_model_path = finetune_dir / run_id / "best_model.pt"
        if resume and grid_rows[run_id]["status"] == "completed" and best_model_path.is_file():
            print(f"[{idx}/{total_runs}] Skipping completed run {run_id}.")
            continue

        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        grid_rows[run_id]["status"] = "running"
        grid_rows[run_id]["updated_at"] = now_iso
        ordered = [grid_rows[r[0]] for r in run_specs]
        _write_tracker(tracker_path, ordered)
        _sync_results_registries(results_dir, ordered)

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
                "peak_vram_gb": summary.get("peak_vram_gb", ""),
                "error_message": "",
                "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            ordered = [grid_rows[r[0]] for r in run_specs]
            _write_tracker(tracker_path, ordered)
            _sync_results_registries(results_dir, ordered)
        except Exception as exc:
            grid_rows[run_id]["status"] = "failed"
            grid_rows[run_id]["error_message"] = f"{type(exc).__name__}: {exc}"
            grid_rows[run_id]["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            ordered = [grid_rows[r[0]] for r in run_specs]
            _write_tracker(tracker_path, ordered)
            _sync_results_registries(results_dir, ordered)
            if fail_fast:
                raise
            print(f"[{idx}/{total_runs}] Run {run_id} failed: {exc}")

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
