"""Pipeline 5: Single supervised fine-tuning run with val_macro_f1 early stopping."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.augmentations import build_eval_transform, build_finetune_transform
from src.data.datasets import MemmapOCTDataset
from src.models.backbone import build_resnet18_backbone
from src.models.classifier import OCTClassifier
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.config import load_config
from src.utils.hardware import get_amp_dtype, get_device
from src.utils.metrics import compute_classification_metrics
from src.utils.seed import set_seed


def _load_split_indices(cfg: dict[str, Any], budget: int, seed: int) -> list[int]:
    """Load stratified training indices for (budget, seed) without touching test."""
    data_dir = Path(cfg["data_dir"])
    artifacts_dir = Path(cfg["artifacts_dir"])
    candidates = [
        data_dir / "splits.json",
        artifacts_dir / "splits" / "stratified_subsets.json",
    ]
    splits_path = next((p for p in candidates if p.is_file()), None)
    if splits_path is None:
        raise FileNotFoundError(
            f"Could not find splits.json or stratified_subsets.json in {candidates}"
        )

    with splits_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    split_key = f"b{budget}_s{seed}"
    splits = payload.get("splits", {})
    if split_key not in splits:
        raise KeyError(f"Split key {split_key!r} not found in {splits_path}")
    return [int(idx) for idx in splits[split_key]]


def _write_train_history(csv_path: Path, history: list[dict[str, Any]]) -> None:
    """Write fine-tuning epoch history to CSV."""
    fieldnames = [
        "epoch",
        "train_loss",
        "val_loss",
        "val_macro_f1",
        "val_accuracy",
        "val_balanced_accuracy",
        "val_macro_auroc",
        "lr",
        "duration_sec",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def _evaluate_validation(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    use_channels_last: bool,
    num_classes: int,
) -> tuple[float, dict[str, Any]]:
    """Evaluate model on the validation split and return (val_loss, metrics_dict)."""
    model.eval()
    use_amp = device.type == "cuda" and amp_dtype is not None
    total_loss = 0.0
    total_samples = 0
    probs_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []

    with torch.no_grad():
        for images, labels in val_loader:
            if use_channels_last:
                images = images.to(device, memory_format=torch.channels_last, non_blocking=True)
            else:
                images = images.to(device, non_blocking=True)
            labels_dev = labels.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits.float(), labels_dev)

            batch_size = labels.shape[0]
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            probs = torch.softmax(logits.float(), dim=-1)
            probs_list.append(probs.cpu().numpy())
            labels_list.append(labels.numpy())

    val_loss = total_loss / max(1, total_samples)
    y_true = np.concatenate(labels_list, axis=0)
    y_prob = np.concatenate(probs_list, axis=0)
    metrics = compute_classification_metrics(y_true, y_prob, num_classes=num_classes)
    return val_loss, metrics


def run_finetune(
    cfg: dict[str, Any],
    init_mode: Literal["scratch", "imagenet", "simclr"],
    budget: int,
    seed: int,
    resume: bool = False,
) -> dict[str, Any]:
    """Train and validate a single (init_mode, budget, seed) OCT classifier."""
    set_seed(int(seed))
    device = get_device()
    amp_dtype = (
        get_amp_dtype(prefer_bf16=bool(cfg.get("prefer_bf16", True)))
        if device.type == "cuda"
        else None
    )
    use_channels_last = bool(cfg.get("channels_last", True)) and device.type == "cuda"
    use_amp = device.type == "cuda" and amp_dtype is not None
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16

    ft_cfg = cfg["finetune"]
    data_dir = Path(cfg["data_dir"])
    artifacts_dir = Path(cfg["artifacts_dir"])
    run_id = f"{init_mode}_b{budget}_s{seed}"
    run_dir = artifacts_dir / "finetune" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    best_model_path = run_dir / "best_model.pt"
    last_ckpt_path = run_dir / "last_checkpoint.pt"
    history_csv_path = run_dir / "train_history.csv"
    results_history_dir = artifacts_dir / "results" / "training_history"
    results_history_dir.mkdir(parents=True, exist_ok=True)
    results_history_csv_path = results_history_dir / f"{run_id}_history.csv"
    val_metrics_path = run_dir / "val_metrics.json"

    if resume and val_metrics_path.is_file() and best_model_path.is_file():
        with val_metrics_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        print(f"[{run_id}] Already completed (best_val_macro_f1={existing['best_val_macro_f1']:.4f}); skipping.")
        return existing

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    run_start_time = time.perf_counter()
    train_indices = _load_split_indices(cfg, budget=budget, seed=seed)

    image_size = int(cfg["image_size"])
    num_classes = int(cfg.get("num_classes", 4))
    batch_size = int(ft_cfg["batch_size"])
    max_epochs = int(ft_cfg["max_epochs"])
    patience = int(ft_cfg["patience"])
    num_workers = int(cfg.get("num_workers", 2))

    train_dataset = MemmapOCTDataset(
        images_path=data_dir / "train_images.npy",
        labels_path=data_dir / "train_labels.npy",
        indices=train_indices,
        transform=build_finetune_transform(image_size),
    )
    val_dataset = MemmapOCTDataset(
        images_path=data_dir / "val_images.npy",
        labels_path=data_dir / "val_labels.npy",
        indices=None,
        transform=build_eval_transform(image_size),
    )

    drop_last = len(train_dataset) > batch_size and (len(train_dataset) % batch_size == 1)
    train_loader_kwargs: dict[str, Any] = {
        "batch_size": min(batch_size, len(train_dataset)),
        "shuffle": True,
        "num_workers": num_workers,
        "pin_memory": bool(cfg.get("pin_memory", True)) and device.type == "cuda",
        "drop_last": drop_last,
    }
    val_loader_kwargs: dict[str, Any] = {
        "batch_size": int(cfg["eval"]["batch_size"]),
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": bool(cfg.get("pin_memory", True)) and device.type == "cuda",
    }
    if num_workers > 0:
        train_loader_kwargs["persistent_workers"] = True
        train_loader_kwargs["prefetch_factor"] = 2
        val_loader_kwargs["persistent_workers"] = True
        val_loader_kwargs["prefetch_factor"] = 2

    train_loader = DataLoader(train_dataset, **train_loader_kwargs)
    val_loader = DataLoader(val_dataset, **val_loader_kwargs)

    simclr_ckpt = (artifacts_dir / "pretrain" / "best_encoder.pt") if init_mode == "simclr" else None
    backbone, feat_dim = build_resnet18_backbone(init_mode=init_mode, simclr_ckpt=simclr_ckpt)
    model = OCTClassifier(
        backbone=backbone,
        feat_dim=feat_dim,
        num_classes=num_classes,
        dropout=float(ft_cfg["dropout"]),
    ).to(device)
    if use_channels_last:
        model = model.to(memory_format=torch.channels_last)

    weight_decay = float(ft_cfg["weight_decay"])
    if init_mode == "scratch":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(ft_cfg["scratch_lr"]),
            weight_decay=weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(
            [
                {"params": model.backbone.parameters(), "lr": float(ft_cfg["backbone_lr"])},
                {"params": model.head.parameters(), "lr": float(ft_cfg["head_lr"])},
            ],
            weight_decay=weight_decay,
        )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, max_epochs),
        eta_min=1e-6,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if bool(ft_cfg.get("class_weighted_loss", False)):
        train_labels = np.load(data_dir / "train_labels.npy", mmap_mode="r")[train_indices]
        counts = np.bincount(train_labels, minlength=num_classes).astype(np.float32)
        weights = counts.sum() / np.maximum(counts * num_classes, 1.0)
        criterion: nn.Module = nn.CrossEntropyLoss(
            weight=torch.tensor(weights, dtype=torch.float32, device=device)
        )
    else:
        criterion = nn.CrossEntropyLoss()

    start_epoch = 1
    best_val_macro_f1 = -1.0
    best_epoch = 0
    best_val_metrics: dict[str, Any] = {}
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []

    if resume and last_ckpt_path.is_file():
        ckpt = load_checkpoint(last_ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt and use_scaler:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_macro_f1 = float(ckpt.get("best_val_macro_f1", -1.0))
        best_epoch = int(ckpt.get("best_epoch", 0))
        best_val_metrics = dict(ckpt.get("best_val_metrics", {}))
        epochs_no_improve = int(ckpt.get("epochs_no_improve", 0))
        history = list(ckpt.get("history", []))
        print(f"[{run_id}] Resumed from epoch {ckpt['epoch']} (best_f1={best_val_macro_f1:.4f}).")

    for epoch in range(start_epoch, max_epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        running_loss = 0.0
        seen_samples = 0

        for images, labels in train_loader:
            if use_channels_last:
                images = images.to(device, memory_format=torch.channels_last, non_blocking=True)
            else:
                images = images.to(device, non_blocking=True)
            labels_dev = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits.float(), labels_dev)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            bs = labels.shape[0]
            running_loss += float(loss.item()) * bs
            seen_samples += bs

        scheduler.step()
        train_loss = running_loss / max(1, seen_samples)

        val_loss, val_metrics = _evaluate_validation(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            amp_dtype=amp_dtype,
            use_channels_last=use_channels_last,
            num_classes=num_classes,
        )
        val_macro_f1 = float(val_metrics["macro_f1"])
        current_lr = float(optimizer.param_groups[0]["lr"])
        epoch_sec = time.perf_counter() - epoch_start

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_macro_f1": round(val_macro_f1, 6),
                "val_accuracy": round(float(val_metrics["accuracy"]), 6),
                "val_balanced_accuracy": round(float(val_metrics["balanced_accuracy"]), 6),
                "val_macro_auroc": round(float(val_metrics["macro_auroc"]), 6),
                "lr": current_lr,
                "duration_sec": round(epoch_sec, 2),
            }
        )
        _write_train_history(history_csv_path, history)
        _write_train_history(results_history_csv_path, history)

        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            best_epoch = epoch
            best_val_metrics = val_metrics
            epochs_no_improve = 0
            cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            save_checkpoint(
                {
                    "model_state_dict": cpu_state,
                    "init_mode": init_mode,
                    "budget": int(budget),
                    "seed": int(seed),
                    "best_epoch": best_epoch,
                    "val_macro_f1": best_val_macro_f1,
                    "val_metrics": best_val_metrics,
                },
                best_model_path,
            )
        else:
            epochs_no_improve += 1

        ckpt_state: dict[str, Any] = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_macro_f1": best_val_macro_f1,
            "best_epoch": best_epoch,
            "best_val_metrics": best_val_metrics,
            "epochs_no_improve": epochs_no_improve,
            "history": history,
        }
        if use_scaler:
            ckpt_state["scaler_state_dict"] = scaler.state_dict()
        save_checkpoint(ckpt_state, last_ckpt_path)

        print(
            f"[{run_id}] Epoch {epoch}/{max_epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_macro_f1={val_macro_f1:.4f} "
            f"(best={best_val_macro_f1:.4f} @ {best_epoch})"
        )

        if epochs_no_improve >= patience:
            print(f"[{run_id}] Early stopping triggered at epoch {epoch} (patience={patience}).")
            break

    total_duration = time.perf_counter() - run_start_time
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 4)
        if device.type == "cuda"
        else 0.0
    )
    summary = {
        "run_id": run_id,
        "init_mode": init_mode,
        "budget": int(budget),
        "seed": int(seed),
        "num_train_samples": len(train_indices),
        "best_epoch": best_epoch,
        "total_epochs": len(history),
        "best_val_macro_f1": best_val_macro_f1,
        "duration_sec": round(total_duration, 2),
        "peak_vram_gb": peak_vram_gb,
        "amp_dtype": str(amp_dtype) if amp_dtype is not None else "float32",
        "optimization": {
            "optimizer": "AdamW",
            "scheduler": "CosineAnnealingLR",
            "batch_size": batch_size,
            "weight_decay": weight_decay,
            "lr": float(ft_cfg["scratch_lr"]) if init_mode == "scratch" else {
                "backbone_lr": float(ft_cfg["backbone_lr"]),
                "head_lr": float(ft_cfg["head_lr"]),
            },
        },
        "val_metrics": best_val_metrics,
    }
    with val_metrics_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pipeline 5: Single supervised fine-tuning run."
    )
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument(
        "--init",
        type=str,
        required=True,
        choices=["scratch", "imagenet", "simclr"],
        help="Backbone initialization mode.",
    )
    parser.add_argument("--budget", type=int, required=True, help="Label budget percentage.")
    parser.add_argument("--seed", type=int, required=True, help="Split/training seed.")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint if present.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_finetune(
        cfg=cfg,
        init_mode=args.init,
        budget=args.budget,
        seed=args.seed,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
