"""Error analysis, confidence calibration, and Grad-CAM generation from trained checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.augmentations import build_eval_transform
from src.data.datasets import MemmapOCTDataset
from src.evaluation.calibration import (
    apply_temperature_scaling,
    evaluate_calibration,
    fit_temperature_scaling,
    plot_reliability_diagram,
)
from src.explainability.gradcam import load_trained_classifier, save_cross_model_gradcam_grid
from src.utils.config import load_config
from src.utils.hardware import get_device


def _collect_logits(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    logits_all, labels_all = [], []
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            logits_all.append(model(x).float().cpu().numpy())
            labels_all.append(y.numpy())
    return np.concatenate(logits_all, axis=0), np.concatenate(labels_all, axis=0)


def run_error_and_calibration_analysis(
    cfg: dict[str, Any],
    budget: int = 1,
    seed: int = 42,
    eval_split: str = "val",
) -> dict[str, Any]:
    """Run calibration (fit T on val), high-confidence error extraction, and Grad-CAM grids."""
    data_dir = Path(cfg["data_dir"])
    artifacts_dir = Path(cfg["artifacts_dir"])
    finetune_dir = artifacts_dir / "finetune"
    results_dir = artifacts_dir / "results"
    root_results = Path(__file__).resolve().parents[1] / "results"
    gradcam_dirs = [results_dir / "gradcam", root_results / "gradcam"]
    fig_dirs = [results_dir / "figures", root_results / "figures"]

    device = get_device()
    image_size = int(cfg["image_size"])
    num_classes = int(cfg.get("num_classes", 4))
    class_names = list(cfg.get("class_names", ["CNV", "DME", "Drusen", "Normal"]))
    dropout = float(cfg["finetune"].get("dropout", 0.2))
    dpi = int(cfg.get("eval", {}).get("dpi", 300))

    eval_tx = build_eval_transform(image_size)
    val_ds = MemmapOCTDataset(data_dir / "val_images.npy", data_dir / "val_labels.npy", transform=eval_tx)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

    target_ds = (
        MemmapOCTDataset(data_dir / "test_images.npy", data_dir / "test_labels.npy", transform=eval_tx)
        if eval_split == "test"
        else val_ds
    )
    target_loader = DataLoader(target_ds, batch_size=64, shuffle=False, num_workers=0)
    raw_imgs = np.load(data_dir / f"{eval_split}_images.npy", mmap_mode="r")

    models: dict[str, Any] = {}
    for init_mode in ["scratch", "imagenet", "simclr"]:
        ckpt_p = finetune_dir / f"{init_mode}_b{budget}_s{seed}" / "best_model.pt"
        if ckpt_p.is_file():
            models[init_mode] = load_trained_classifier(ckpt_p, device=device, num_classes=num_classes, dropout=dropout)

    if not models:
        raise FileNotFoundError(f"No trained checkpoints found for b{budget}_s{seed} in {finetune_dir}")

    calibration_summary: dict[str, Any] = {}
    model_probs_for_plot: dict[str, np.ndarray] = {}
    target_preds: dict[str, np.ndarray] = {}
    target_confs: dict[str, np.ndarray] = {}
    target_labels: np.ndarray | None = None

    for name, model in models.items():
        val_logits, val_labels = _collect_logits(model, val_loader, device)
        # Fit temperature strictly on validation split
        mid = len(val_labels) // 2
        temp = fit_temperature_scaling(val_logits[:mid], val_labels[:mid])

        if eval_split == "val":
            eval_logits, eval_labels = val_logits[mid:], val_labels[mid:]
            cal_res = evaluate_calibration(eval_logits, eval_labels, temperature=temp, num_classes=num_classes)
            cal_res["note"] = "Temperature T fitted on first half of val, evaluated on held-out second half of val (test untouched)."
            full_probs = apply_temperature_scaling(val_logits, 1.0)
            target_labels = val_labels
        else:
            eval_logits, eval_labels = _collect_logits(model, target_loader, device)
            cal_res = evaluate_calibration(eval_logits, eval_labels, temperature=temp, num_classes=num_classes)
            cal_res["note"] = "Temperature T fitted on val, evaluated on test."
            full_probs = apply_temperature_scaling(eval_logits, 1.0)
            target_labels = eval_labels

        calibration_summary[name] = cal_res
        model_probs_for_plot[name] = apply_temperature_scaling(eval_logits, 1.0)
        target_preds[name] = np.argmax(full_probs, axis=1)
        target_confs[name] = np.max(full_probs, axis=1)

    assert target_labels is not None
    for fdir in fig_dirs:
        plot_reliability_diagram(
            model_probs_for_plot,
            eval_labels,
            fdir / f"reliability_b{budget}_s{seed}_{eval_split}.png",
            title=f"Reliability Diagram (b{budget}_s{seed}, {eval_split})",
            dpi=dpi,
        )

    # Reproducible example selection: 1 correct per class + top-4 high-confidence errors
    ref_name = next(iter(models.keys()))
    correct_samples: list[dict[str, Any]] = []
    for cls_id in range(num_classes):
        idxs = np.where((target_labels == cls_id) & (target_preds[ref_name] == cls_id))[0]
        if len(idxs) > 0:
            best_i = int(idxs[np.argmax(target_confs[ref_name][idxs])])
            tensor_x, lbl = target_ds[best_i]
            correct_samples.append({"idx": best_i, "tensor": tensor_x, "label": int(lbl), "image_u8": np.asarray(raw_imgs[best_i], dtype=np.uint8)})

    err_idxs = np.where(target_preds[ref_name] != target_labels)[0]
    err_sorted = err_idxs[np.argsort(-target_confs[ref_name][err_idxs])]
    error_samples: list[dict[str, Any]] = []
    for idx_val in err_sorted[:4]:
        i = int(idx_val)
        tensor_x, lbl = target_ds[i]
        error_samples.append({"idx": i, "tensor": tensor_x, "label": int(lbl), "image_u8": np.asarray(raw_imgs[i], dtype=np.uint8)})

    for gdir in gradcam_dirs:
        if correct_samples:
            save_cross_model_gradcam_grid(
                correct_samples,
                models,
                class_names,
                device,
                gdir / f"gradcam_correct_b{budget}_s{seed}.png",
                title=f"Grad-CAM: Correctly Classified Examples (b{budget}_s{seed}, {eval_split})",
                dpi=dpi,
            )
        if error_samples:
            save_cross_model_gradcam_grid(
                error_samples,
                models,
                class_names,
                device,
                gdir / f"gradcam_high_conf_errors_b{budget}_s{seed}.png",
                title=f"Grad-CAM: High-Confidence Misclassifications (b{budget}_s{seed}, {eval_split})",
                dpi=dpi,
            )

    summary = {
        "budget": budget,
        "seed": seed,
        "eval_split": eval_split,
        "evaluated_models": list(models.keys()),
        "calibration": calibration_summary,
        "selected_correct_indices": [s["idx"] for s in correct_samples],
        "selected_high_conf_error_indices": [s["idx"] for s in error_samples],
    }
    for rdir in (results_dir, root_results):
        rdir.mkdir(parents=True, exist_ok=True)
        with (rdir / "calibration_and_errors.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run calibration and Grad-CAM error analysis.")
    parser.add_argument("--config", type=str, default="configs/pilot_28.yaml")
    parser.add_argument("--budget", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-split", type=str, default="val", choices=["val", "test"])
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_error_and_calibration_analysis(cfg, budget=args.budget, seed=args.seed, eval_split=args.eval_split)


if __name__ == "__main__":
    main()
