"""Pipeline 6: Single-pass test-set evaluation of all 54 fine-tuned checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.augmentations import build_eval_transform
from src.data.datasets import MemmapOCTDataset
from src.models.backbone import build_resnet18_backbone
from src.models.classifier import OCTClassifier
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_config
from src.utils.hardware import get_amp_dtype, get_device
from src.utils.metrics import compute_classification_metrics


def _predict_test_probabilities(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    channels_last: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Run a single inference pass over the test DataLoader."""
    model.eval()
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    use_amp = device.type == "cuda"
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            if channels_last and device.type == "cuda":
                images = images.to(memory_format=torch.channels_last)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(images)
                probs = torch.softmax(logits.float(), dim=1)

            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.numpy())

    return np.concatenate(all_labels, axis=0), np.concatenate(all_probs, axis=0)


def _load_val_macro_f1(ckpt: dict[str, Any], run_dir: Path) -> float:
    """Extract validation Macro F1 from checkpoint metadata or val_metrics.json."""
    if "val_macro_f1" in ckpt and ckpt["val_macro_f1"] is not None:
        return float(ckpt["val_macro_f1"])

    val_metrics_path = run_dir / "val_metrics.json"
    if val_metrics_path.is_file():
        with val_metrics_path.open("r", encoding="utf-8") as f:
            val_data = json.load(f)
        if "val_macro_f1" in val_data:
            return float(val_data["val_macro_f1"])
        if "macro_f1" in val_data:
            return float(val_data["macro_f1"])

    return float("nan")


def evaluate_all_runs(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate all 54 fine-tuned best_model.pt checkpoints once on test_images.npy."""
    data_dir = Path(cfg["data_dir"])
    artifacts_dir = Path(cfg["artifacts_dir"])
    finetune_dir = artifacts_dir / "finetune"
    results_dir = artifacts_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    test_images_path = data_dir / "test_images.npy"
    test_labels_path = data_dir / "test_labels.npy"
    if not test_images_path.is_file() or not test_labels_path.is_file():
        raise FileNotFoundError(
            f"Test split not found in {data_dir}. Run download_and_audit first."
        )

    image_size = int(cfg["image_size"])
    num_classes = int(cfg.get("num_classes", 4))
    dropout = float(cfg["finetune"].get("dropout", 0.2))
    inits = list(cfg["finetune"].get("inits", ["scratch", "imagenet", "simclr"]))
    budgets = [int(b) for b in cfg["finetune"].get("budgets", [1, 5, 10, 25, 50, 100])]
    seeds = [int(s) for s in cfg["finetune"].get("seeds", [42, 123, 456])]

    batch_size = int(cfg["eval"].get("batch_size", 64))
    num_workers = int(cfg.get("num_workers", 2))
    pin_memory = bool(cfg.get("pin_memory", True))
    channels_last = bool(cfg.get("channels_last", True))

    device = get_device()
    amp_dtype = get_amp_dtype(bool(cfg.get("prefer_bf16", True)))

    eval_transform = build_eval_transform(image_size)
    test_dataset = MemmapOCTDataset(
        images_path=test_images_path,
        labels_path=test_labels_path,
        indices=None,
        transform=eval_transform,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory and device.type == "cuda",
        persistent_workers=num_workers > 0,
    )

    rows: list[dict[str, Any]] = []
    per_run_cms: dict[str, list[list[int]]] = {}
    grouped_cms: dict[str, np.ndarray] = {}

    for init_mode in inits:
        for budget in budgets:
            group_key = f"{init_mode}_b{budget}"
            grouped_cms[group_key] = np.zeros((num_classes, num_classes), dtype=np.float64)

            for seed in seeds:
                run_id = f"{init_mode}_b{budget}_s{seed}"
                run_dir = finetune_dir / run_id
                ckpt_path = run_dir / "best_model.pt"
                if not ckpt_path.is_file():
                    raise FileNotFoundError(
                        f"Missing checkpoint for run {run_id}: {ckpt_path}"
                    )

                ckpt = load_checkpoint(ckpt_path, map_location="cpu")
                state_dict = ckpt.get("model_state_dict", ckpt)

                backbone, feat_dim = build_resnet18_backbone("scratch")
                model = OCTClassifier(
                    backbone=backbone,
                    feat_dim=feat_dim,
                    num_classes=num_classes,
                    dropout=dropout,
                )
                model.load_state_dict(state_dict, strict=True)
                model.to(device)
                if channels_last and device.type == "cuda":
                    model.to(memory_format=torch.channels_last)

                y_true, y_prob = _predict_test_probabilities(
                    model=model,
                    loader=test_loader,
                    device=device,
                    amp_dtype=amp_dtype,
                    channels_last=channels_last,
                )
                metrics = compute_classification_metrics(
                    y_true=y_true,
                    y_prob=y_prob,
                    num_classes=num_classes,
                )
                per_class_f1 = metrics["per_class_f1"]
                per_class_prec = metrics["per_class_precision"]
                per_class_rec = metrics["per_class_recall"]
                val_macro_f1 = _load_val_macro_f1(ckpt, run_dir)

                rows.append(
                    {
                        "init": init_mode,
                        "budget": budget,
                        "seed": seed,
                        "val_macro_f1": val_macro_f1,
                        "test_macro_f1": float(metrics["macro_f1"]),
                        "test_accuracy": float(metrics["accuracy"]),
                        "test_balanced_acc": float(metrics["balanced_accuracy"]),
                        "test_macro_auroc": float(metrics["macro_auroc"]),
                        "test_ece": float(metrics["ece"]),
                        "f1_cnv": float(per_class_f1[0]),
                        "f1_dme": float(per_class_f1[1]),
                        "f1_drusen": float(per_class_f1[2]),
                        "f1_normal": float(per_class_f1[3]),
                        "prec_cnv": float(per_class_prec[0]),
                        "prec_dme": float(per_class_prec[1]),
                        "prec_drusen": float(per_class_prec[2]),
                        "prec_normal": float(per_class_prec[3]),
                        "rec_cnv": float(per_class_rec[0]),
                        "rec_dme": float(per_class_rec[1]),
                        "rec_drusen": float(per_class_rec[2]),
                        "rec_normal": float(per_class_rec[3]),
                    }
                )

                cm = metrics["confusion_matrix"]
                per_run_cms[run_id] = cm
                grouped_cms[group_key] += np.asarray(cm, dtype=np.float64)

                print(
                    f"[P6] {run_id}: val_macro_f1={val_macro_f1:.4f}, "
                    f"test_macro_f1={metrics['macro_f1']:.4f}, "
                    f"test_acc={metrics['accuracy']:.4f}"
                )

    all_runs_df = pd.DataFrame(rows)
    all_runs_path = results_dir / "all_54_runs.csv"
    all_runs_df.to_csv(all_runs_path, index=False)

    metric_cols = [
        "val_macro_f1",
        "test_macro_f1",
        "test_accuracy",
        "test_balanced_acc",
        "test_macro_auroc",
        "test_ece",
        "f1_cnv",
        "f1_dme",
        "f1_drusen",
        "f1_normal",
        "prec_cnv",
        "prec_dme",
        "prec_drusen",
        "prec_normal",
        "rec_cnv",
        "rec_dme",
        "rec_drusen",
        "rec_normal",
    ]

    summary_rows: list[dict[str, Any]] = []
    for init_mode in inits:
        for budget in budgets:
            sub = all_runs_df[
                (all_runs_df["init"] == init_mode) & (all_runs_df["budget"] == budget)
            ]
            row: dict[str, Any] = {
                "init": init_mode,
                "budget": int(budget),
                "n_seeds": int(len(sub)),
            }
            for col in metric_cols:
                vals = sub[col].to_numpy(dtype=np.float64)
                row[f"{col}_mean"] = float(np.nanmean(vals))
                row[f"{col}_std"] = (
                    float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0
                )
            summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_path = results_dir / "summary_mean_std.csv"
    aggregate_path = results_dir / "aggregate_results.csv"
    summary_df.to_csv(summary_path, index=False)
    summary_df.to_csv(aggregate_path, index=False)

    cm_payload = {
        "class_names": list(cfg.get("class_names", ["CNV", "DME", "Drusen", "Normal"])),
        "per_run": per_run_cms,
        "grouped_sum": {k: v.astype(int).tolist() for k, v in grouped_cms.items()},
    }
    with (results_dir / "confusion_matrices.json").open("w", encoding="utf-8") as f:
        json.dump(cm_payload, f, indent=2)

    print(f"[P6] Saved {all_runs_path} ({len(all_runs_df)} rows)")
    print(f"[P6] Saved {summary_path} ({len(summary_df)} rows)")
    return all_runs_df, summary_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate all 54 fine-tuned checkpoints once on test_images.npy."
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
    evaluate_all_runs(cfg)


if __name__ == "__main__":
    main()
