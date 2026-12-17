"""Pipeline 4: GradCache SimCLR pre-training and val-only augmentation ablation."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader
from torchvision.models import resnet18

from src.data.augmentations import build_eval_transform, build_simclr_transform
from src.data.datasets import MemmapOCTDataset, SimCLRTrainDataset
from src.losses.nt_xent import gradcache_simclr_step
from src.models.simclr import SimCLRModel
from src.utils.checkpoint import load_checkpoint, save_backbone_only, save_checkpoint
from src.utils.config import load_config
from src.utils.hardware import get_amp_dtype, get_device, log_vram_usage
from src.utils.metrics import compute_classification_metrics
from src.utils.seed import set_seed


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_epochs: int,
    total_epochs: int,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Create linear warmup + cosine annealing LR scheduler."""
    if warmup_epochs > 0 and total_epochs > warmup_epochs:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup_epochs,
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_epochs - warmup_epochs,
            eta_min=1e-6,
        )
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_epochs],
        )
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, total_epochs),
        eta_min=1e-6,
    )


def _write_pretrain_history(csv_path: Path, history: list[dict[str, Any]]) -> None:
    """Write pre-training epoch history to CSV."""
    fieldnames = ["epoch", "loss", "lr", "duration_sec"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def _train_single_augmentation(
    cfg: dict[str, Any],
    aug_version: str,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    resume: bool,
) -> dict[str, Any]:
    """Train SimCLR for a single augmentation version on train_images.npy only."""
    pre_cfg = cfg["pretrain"]
    data_dir = Path(cfg["data_dir"])
    pretrain_root = Path(cfg["artifacts_dir"]) / "pretrain"
    aug_dir = pretrain_root / aug_version
    aug_dir.mkdir(parents=True, exist_ok=True)

    last_ckpt_path = aug_dir / "last_checkpoint.pt"
    best_encoder_path = aug_dir / "best_encoder.pt"
    history_csv_path = aug_dir / "pretrain_history.csv"

    total_epochs = int(pre_cfg["epochs"])
    micro_batch_size = int(pre_cfg["micro_batch_size"])
    grad_accum_steps = int(pre_cfg["grad_accum_steps"])
    temperature = float(pre_cfg["temperature"])
    use_channels_last = bool(cfg.get("channels_last", True)) and device.type == "cuda"

    # Train split ONLY — never val or test.
    train_images_path = data_dir / "train_images.npy"
    two_view_transform = build_simclr_transform(aug_version, int(cfg["image_size"]))
    train_dataset = SimCLRTrainDataset(train_images_path, two_view_transform)

    num_workers = int(cfg.get("num_workers", 2))
    loader_kwargs: dict[str, Any] = {
        "batch_size": micro_batch_size,
        "shuffle": True,
        "num_workers": num_workers,
        "pin_memory": bool(cfg.get("pin_memory", True)) and device.type == "cuda",
        "drop_last": True,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    train_loader = DataLoader(train_dataset, **loader_kwargs)

    model = SimCLRModel(
        backbone_name=str(pre_cfg["backbone"]),
        proj_hidden_dim=int(pre_cfg["proj_hidden_dim"]),
        proj_out_dim=int(pre_cfg["proj_out_dim"]),
    ).to(device)
    if use_channels_last:
        model = model.to(memory_format=torch.channels_last)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(pre_cfg["lr"]),
        weight_decay=float(pre_cfg["weight_decay"]),
    )
    scheduler = _build_scheduler(
        optimizer,
        warmup_epochs=int(pre_cfg.get("warmup_epochs", 2)),
        total_epochs=total_epochs,
    )
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_epoch = 1
    best_loss = float("inf")
    history: list[dict[str, Any]] = []

    if resume and last_ckpt_path.is_file():
        ckpt = load_checkpoint(last_ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt and use_scaler:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_loss = float(ckpt.get("best_loss", float("inf")))
        history = list(ckpt.get("history", []))
        print(
            f"[{aug_version}] Resumed from epoch {ckpt['epoch']} "
            f"(best_loss={best_loss:.4f})."
        )

    if start_epoch > total_epochs and best_encoder_path.is_file():
        print(f"[{aug_version}] Already completed {total_epochs} epochs; skipping.")
        return {
            "aug_version": aug_version,
            "best_pretrain_loss": best_loss,
            "final_pretrain_loss": history[-1]["loss"] if history else best_loss,
            "encoder_path": str(best_encoder_path),
        }

    for epoch in range(start_epoch, total_epochs + 1):
        epoch_start = time.perf_counter()
        model.train()

        view1_buf: list[torch.Tensor] = []
        view2_buf: list[torch.Tensor] = []
        step_losses: list[float] = []

        for (v1, v2), _ in train_loader:
            if use_channels_last:
                v1 = v1.to(device, memory_format=torch.channels_last, non_blocking=True)
                v2 = v2.to(device, memory_format=torch.channels_last, non_blocking=True)
            else:
                v1 = v1.to(device, non_blocking=True)
                v2 = v2.to(device, non_blocking=True)

            view1_buf.append(v1)
            view2_buf.append(v2)

            if len(view1_buf) == grad_accum_steps:
                loss_val = gradcache_simclr_step(
                    model=model,
                    view1_list=view1_buf,
                    view2_list=view2_buf,
                    optimizer=optimizer,
                    scaler=scaler,
                    amp_dtype=amp_dtype,
                    temperature=temperature,
                )
                step_losses.append(loss_val)
                view1_buf.clear()
                view2_buf.clear()

        if view1_buf:
            loss_val = gradcache_simclr_step(
                model=model,
                view1_list=view1_buf,
                view2_list=view2_buf,
                optimizer=optimizer,
                scaler=scaler,
                amp_dtype=amp_dtype,
                temperature=temperature,
            )
            step_losses.append(loss_val)
            view1_buf.clear()
            view2_buf.clear()

        scheduler.step()
        mean_loss = float(np.mean(step_losses)) if step_losses else float("nan")
        current_lr = float(optimizer.param_groups[0]["lr"])
        duration = time.perf_counter() - epoch_start

        history.append(
            {
                "epoch": epoch,
                "loss": round(mean_loss, 6),
                "lr": current_lr,
                "duration_sec": round(duration, 2),
            }
        )
        _write_pretrain_history(history_csv_path, history)

        if mean_loss < best_loss or not best_encoder_path.is_file():
            best_loss = mean_loss
            save_backbone_only(model.encoder, best_encoder_path)

        ckpt_state: dict[str, Any] = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_loss": best_loss,
            "history": history,
            "aug_version": aug_version,
        }
        if use_scaler:
            ckpt_state["scaler_state_dict"] = scaler.state_dict()
        save_checkpoint(ckpt_state, last_ckpt_path)

        print(
            f"[{aug_version}] Epoch {epoch}/{total_epochs} | "
            f"loss={mean_loss:.4f} | lr={current_lr:.2e} | {duration:.1f}s"
        )

    if device.type == "cuda":
        log_vram_usage(f"pretrain_{aug_version}")

    return {
        "aug_version": aug_version,
        "best_pretrain_loss": best_loss,
        "final_pretrain_loss": history[-1]["loss"] if history else best_loss,
        "encoder_path": str(best_encoder_path),
    }


@torch.no_grad()
def _extract_val_features(
    encoder_path: Path,
    cfg: dict[str, Any],
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract frozen ResNet-18 features on the validation split only."""
    data_dir = Path(cfg["data_dir"])
    val_dataset = MemmapOCTDataset(
        images_path=data_dir / "val_images.npy",
        labels_path=data_dir / "val_labels.npy",
        indices=None,
        transform=build_eval_transform(int(cfg["image_size"])),
    )

    num_workers = int(cfg.get("num_workers", 2))
    loader_kwargs: dict[str, Any] = {
        "batch_size": int(cfg["eval"]["batch_size"]),
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": bool(cfg.get("pin_memory", True)) and device.type == "cuda",
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    val_loader = DataLoader(val_dataset, **loader_kwargs)

    encoder = resnet18(weights=None)
    encoder.fc = torch.nn.Identity()
    state_dict = torch.load(encoder_path, map_location="cpu", weights_only=True)
    encoder.load_state_dict(state_dict, strict=True)
    encoder = encoder.to(device)
    use_channels_last = bool(cfg.get("channels_last", True)) and device.type == "cuda"
    if use_channels_last:
        encoder = encoder.to(memory_format=torch.channels_last)
    encoder.eval()

    use_amp = device.type == "cuda" and amp_dtype is not None
    feats_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []

    for images, labels in val_loader:
        if use_channels_last:
            images = images.to(device, memory_format=torch.channels_last, non_blocking=True)
        else:
            images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            feats = encoder(images)
        feats_list.append(feats.float().cpu().numpy())
        labels_list.append(labels.numpy())

    return np.concatenate(feats_list, axis=0), np.concatenate(labels_list, axis=0)


def _evaluate_val_probe(
    encoder_path: Path,
    cfg: dict[str, Any],
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, Any]:
    """Fit a logistic probe on a stratified fraction of val features and score the rest."""
    features, labels = _extract_val_features(encoder_path, cfg, device, amp_dtype)

    seed = int(cfg.get("seed", 42))
    train_frac = float(cfg["pretrain"].get("val_probe_train_frac", 0.1))
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        train_size=train_frac,
        random_state=seed,
    )
    fit_idx, eval_idx = next(splitter.split(features, labels))

    scaler = StandardScaler()
    x_fit = scaler.fit_transform(features[fit_idx])
    x_eval = scaler.transform(features[eval_idx])
    y_fit = labels[fit_idx]
    y_eval = labels[eval_idx]

    clf = LogisticRegression(
        max_iter=1000,
        C=1.0,
        random_state=seed,
    )
    clf.fit(x_fit, y_fit)
    y_prob = clf.predict_proba(x_eval)

    metrics = compute_classification_metrics(
        y_true=y_eval,
        y_prob=y_prob,
        num_classes=int(cfg.get("num_classes", 4)),
    )
    return {
        "val_probe_macro_f1": float(metrics["macro_f1"]),
        "val_probe_accuracy": float(metrics["accuracy"]),
        "val_probe_balanced_accuracy": float(metrics["balanced_accuracy"]),
        "val_probe_macro_auroc": float(metrics["macro_auroc"]),
        "probe_fit_samples": int(len(fit_idx)),
        "probe_eval_samples": int(len(eval_idx)),
    }


def run_pretrain(cfg: dict[str, Any], resume: bool = False) -> dict[str, Any]:
    """Run SimCLR pre-training across all configured augmentations and export winner."""
    set_seed(int(cfg.get("seed", 42)))
    device = get_device()
    amp_dtype = (
        get_amp_dtype(prefer_bf16=bool(cfg.get("prefer_bf16", True)))
        if device.type == "cuda"
        else None
    )

    pretrain_root = Path(cfg["artifacts_dir"]) / "pretrain"
    pretrain_root.mkdir(parents=True, exist_ok=True)

    aug_versions = list(cfg["pretrain"]["aug_versions"])
    ablation_results: list[dict[str, Any]] = []

    for aug_version in aug_versions:
        train_info = _train_single_augmentation(
            cfg=cfg,
            aug_version=aug_version,
            device=device,
            amp_dtype=amp_dtype,
            resume=resume,
        )
        probe_info = _evaluate_val_probe(
            encoder_path=Path(train_info["encoder_path"]),
            cfg=cfg,
            device=device,
            amp_dtype=amp_dtype,
        )
        combined = {**train_info, **probe_info}
        ablation_results.append(combined)
        print(
            f"[{aug_version}] Val probe Macro F1 = {probe_info['val_probe_macro_f1']:.4f} | "
            f"Acc = {probe_info['val_probe_accuracy']:.4f}"
        )

    winner = max(ablation_results, key=lambda row: row["val_probe_macro_f1"])
    winner_aug = str(winner["aug_version"])
    winner_encoder_src = Path(winner["encoder_path"])
    winner_encoder_dst = pretrain_root / "best_encoder.pt"

    # Load and re-export strictly backbone-only weights to pretrain/best_encoder.pt.
    winner_encoder = resnet18(weights=None)
    winner_encoder.fc = torch.nn.Identity()
    winner_state = torch.load(winner_encoder_src, map_location="cpu", weights_only=True)
    winner_encoder.load_state_dict(winner_state, strict=True)
    save_backbone_only(winner_encoder, winner_encoder_dst)

    summary = {
        "exp_name": cfg["exp_name"],
        "winner_aug": winner_aug,
        "winner_val_probe_macro_f1": winner["val_probe_macro_f1"],
        "best_encoder_path": str(winner_encoder_dst),
        "ablations": ablation_results,
    }
    ablation_json_path = pretrain_root / "ablation_val_probe.json"
    with ablation_json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"Pre-training complete. Winner: {winner_aug} "
        f"(val_probe_macro_f1={winner['val_probe_macro_f1']:.4f}) -> {winner_encoder_dst}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pipeline 4: GradCache SimCLR pre-training and val-only ablation."
    )
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--resume", action="store_true", help="Resume from last_checkpoint.pt.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_pretrain(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
