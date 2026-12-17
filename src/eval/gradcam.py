"""Pipeline 8: Pure PyTorch Grad-CAM on ResNet-18 layer4[-1] for test-set interpretability."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from src.data.augmentations import build_eval_transform
from src.data.datasets import MemmapOCTDataset
from src.models.backbone import build_resnet18_backbone
from src.models.classifier import OCTClassifier
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_config
from src.utils.hardware import get_device


class PurePyTorchGradCAM:
    """Pure PyTorch Grad-CAM using forward and backward hooks on a target Conv layer."""

    def __init__(self, model: OCTClassifier, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None

    def _forward_hook(
        self,
        module: torch.nn.Module,
        inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        self._activations = output.detach()

    def _backward_hook(
        self,
        module: torch.nn.Module,
        grad_input: tuple[torch.Tensor | None, ...],
        grad_output: tuple[torch.Tensor | None, ...],
    ) -> None:
        if grad_output[0] is not None:
            self._gradients = grad_output[0].detach()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> tuple[np.ndarray, int, float]:
        """Compute normalized (H, W) Grad-CAM heatmap, predicted class, and confidence."""
        self.model.eval()
        self._activations = None
        self._gradients = None

        fwd_handle = self.target_layer.register_forward_hook(self._forward_hook)
        bwd_handle = self.target_layer.register_full_backward_hook(self._backward_hook)

        try:
            x = input_tensor.clone().detach().requires_grad_(True)
            logits = self.model(x)
            probs = torch.softmax(logits.float(), dim=1)
            pred_class = int(torch.argmax(probs, dim=1).item())
            pred_conf = float(probs[0, pred_class].item())

            cls_idx = pred_class if target_class is None else int(target_class)
            score = logits[0, cls_idx]

            self.model.zero_grad(set_to_none=True)
            score.backward()

            if self._activations is None or self._gradients is None:
                raise RuntimeError("Grad-CAM hooks failed to capture activations/gradients.")

            weights = self._gradients.mean(dim=(2, 3), keepdim=True)
            cam = (weights * self._activations).sum(dim=1, keepdim=True)
            cam = F.relu(cam)
            cam = F.interpolate(
                cam,
                size=(input_tensor.shape[2], input_tensor.shape[3]),
                mode="bilinear",
                align_corners=False,
            )
            cam_np = cam.squeeze().cpu().numpy().astype(np.float32)
            cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
            if cam_max - cam_min > 1e-8:
                cam_np = (cam_np - cam_min) / (cam_max - cam_min)
            else:
                cam_np = np.zeros_like(cam_np)
            return cam_np, pred_class, pred_conf
        finally:
            fwd_handle.remove()
            bwd_handle.remove()


def _load_finetuned_model(
    ckpt_path: Path,
    num_classes: int,
    dropout: float,
    device: torch.device,
) -> OCTClassifier:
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
    model.eval()
    return model


def _collect_predictions(
    model: OCTClassifier,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    preds: list[np.ndarray] = []
    confs: list[np.ndarray] = []
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            probs = torch.softmax(logits.float(), dim=1)
            max_probs, max_cls = torch.max(probs, dim=1)
            preds.append(max_cls.cpu().numpy())
            confs.append(max_probs.cpu().numpy())
    return np.concatenate(preds, axis=0), np.concatenate(confs, axis=0)


def _resize_gray_uint8(img_2d: np.ndarray, image_size: int) -> np.ndarray:
    pil_img = Image.fromarray(img_2d, mode="L").resize(
        (image_size, image_size), resample=Image.BILINEAR
    )
    return np.asarray(pil_img, dtype=np.uint8)


def _render_gradcam_grid(
    sample_indices: list[int],
    raw_images: np.ndarray,
    raw_labels: np.ndarray,
    models: dict[str, OCTClassifier],
    eval_transform: Any,
    class_names: list[str],
    image_size: int,
    device: torch.device,
    title: str,
    out_paths: list[Path],
    dpi: int,
) -> None:
    n_rows = len(sample_indices)
    if n_rows == 0:
        return

    init_order = ["scratch", "imagenet", "simclr"]
    init_labels = {"scratch": "Scratch", "imagenet": "ImageNet", "simclr": "SimCLR"}

    fig, axes = plt.subplots(
        n_rows,
        4,
        figsize=(13.5, 3.3 * n_rows),
        squeeze=False,
    )

    gradcams = {
        k: PurePyTorchGradCAM(m, m.backbone.layer4[-1]) for k, m in models.items()
    }

    for row_idx, sample_idx in enumerate(sample_indices):
        raw_2d = np.asarray(raw_images[sample_idx], dtype=np.uint8)
        if raw_2d.ndim == 3:
            raw_2d = raw_2d.squeeze(-1)
        true_cls = int(raw_labels[sample_idx])
        display_img = _resize_gray_uint8(raw_2d, image_size)

        ax_orig = axes[row_idx, 0]
        ax_orig.imshow(display_img, cmap="gray")
        ax_orig.set_title(
            f"Original (#{sample_idx})\nTrue: {class_names[true_cls]}",
            fontsize=10,
            fontweight="bold",
        )
        ax_orig.axis("off")

        pil_l = Image.fromarray(raw_2d, mode="L")
        tensor_in = eval_transform(pil_l).unsqueeze(0).to(device)

        for col_offset, init_key in enumerate(init_order, start=1):
            cam, pred_cls, pred_conf = gradcams[init_key].generate(
                tensor_in, target_class=pred_cls_override(None)
            )
            ax = axes[row_idx, col_offset]
            ax.imshow(display_img, cmap="gray")
            ax.imshow(cam, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
            is_correct = pred_cls == true_cls
            status_mark = "OK" if is_correct else "ERR"
            color = "#1B365D" if is_correct else "#B91C1C"
            ax.set_title(
                f"{init_labels[init_key]}\n"
                f"Pred: {class_names[pred_cls]} ({pred_conf * 100:.1f}%) [{status_mark}]",
                fontsize=9.5,
                color=color,
                fontweight="bold",
            )
            ax.axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    for out_path in out_paths:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def pred_cls_override(val: int | None) -> int | None:
    return val


def run_gradcam(cfg: dict[str, Any]) -> dict[str, str]:
    """Generate 4-class and disagreement Grad-CAM grids for low-budget models."""
    data_dir = Path(cfg["data_dir"])
    artifacts_dir = Path(cfg["artifacts_dir"])
    finetune_dir = artifacts_dir / "finetune"
    results_dir = artifacts_dir / "results"
    gradcam_dir = results_dir / "gradcam"
    gradcam_dir.mkdir(parents=True, exist_ok=True)

    test_images_path = data_dir / "test_images.npy"
    test_labels_path = data_dir / "test_labels.npy"
    if not test_images_path.is_file() or not test_labels_path.is_file():
        raise FileNotFoundError(f"Test split not found in {data_dir}")

    raw_images = np.load(test_images_path, mmap_mode="r")
    raw_labels = np.load(test_labels_path, mmap_mode="r")

    image_size = int(cfg["image_size"])
    num_classes = int(cfg.get("num_classes", 4))
    class_names = list(cfg.get("class_names", ["CNV", "DME", "Drusen", "Normal"]))
    dropout = float(cfg["finetune"].get("dropout", 0.2))
    dpi = int(cfg["eval"].get("dpi", 300))

    budgets = [int(b) for b in cfg["finetune"].get("budgets", [1, 5, 10, 25, 50, 100])]
    seeds = [int(s) for s in cfg["finetune"].get("seeds", [42, 123, 456])]
    target_budget = 10 if 10 in budgets else budgets[0]
    target_seed = 42 if 42 in seeds else seeds[0]

    device = get_device()
    models: dict[str, OCTClassifier] = {}
    for init_mode in ("scratch", "imagenet", "simclr"):
        ckpt_path = (
            finetune_dir / f"{init_mode}_b{target_budget}_s{target_seed}" / "best_model.pt"
        )
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint for Grad-CAM: {ckpt_path}")
        models[init_mode] = _load_finetuned_model(
            ckpt_path=ckpt_path,
            num_classes=num_classes,
            dropout=dropout,
            device=device,
        )

    eval_transform = build_eval_transform(image_size)
    test_dataset = MemmapOCTDataset(
        images_path=test_images_path,
        labels_path=test_labels_path,
        indices=None,
        transform=eval_transform,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=int(cfg["eval"].get("batch_size", 64)),
        shuffle=False,
        num_workers=int(cfg.get("num_workers", 2)),
        pin_memory=bool(cfg.get("pin_memory", True)) and device.type == "cuda",
        persistent_workers=int(cfg.get("num_workers", 2)) > 0,
    )

    scratch_preds, scratch_confs = _collect_predictions(models["scratch"], test_loader, device)
    simclr_preds, simclr_confs = _collect_predictions(models["simclr"], test_loader, device)
    y_true = np.asarray(raw_labels, dtype=np.int64)

    # 1. Representative 4-class grid (preferring samples where SimCLR is correct)
    four_class_indices: list[int] = []
    for cls_idx in range(num_classes):
        cls_mask = np.where(y_true == cls_idx)[0]
        simclr_ok = cls_mask[simclr_preds[cls_mask] == cls_idx]
        if len(simclr_ok) > 0:
            best_pos = int(simclr_ok[np.argmax(simclr_confs[simclr_ok])])
            four_class_indices.append(best_pos)
        elif len(cls_mask) > 0:
            four_class_indices.append(int(cls_mask[0]))

    grid_4class_path = gradcam_dir / "gradcam_4class_grid.png"
    low_budget_path = results_dir / "gradcam_comparison_low_budget.png"
    _render_gradcam_grid(
        sample_indices=four_class_indices,
        raw_images=raw_images,
        raw_labels=raw_labels,
        models=models,
        eval_transform=eval_transform,
        class_names=class_names,
        image_size=image_size,
        device=device,
        title=f"Grad-CAM 4-Class Comparison ({target_budget}% Label Budget, Seed {target_seed})",
        out_paths=[grid_4class_path, low_budget_path],
        dpi=dpi,
    )

    # 2. Disagreement grid: SimCLR correct & Scratch wrong (fallback to Scratch correct & SimCLR wrong)
    simclr_wins = np.where((simclr_preds == y_true) & (scratch_preds != y_true))[0]
    if len(simclr_wins) > 0:
        order = np.argsort(-simclr_confs[simclr_wins])
        disagreement_indices = [int(simclr_wins[i]) for i in order[:4]]
        disagree_title = (
            f"Grad-CAM Disagreement: SimCLR Correct vs Scratch Incorrect "
            f"({target_budget}% Budget, Seed {target_seed})"
        )
    else:
        any_disagree = np.where(simclr_preds != scratch_preds)[0]
        if len(any_disagree) > 0:
            disagreement_indices = [int(i) for i in any_disagree[:4]]
        else:
            disagreement_indices = four_class_indices[:4]
        disagree_title = (
            f"Grad-CAM Model Comparison ({target_budget}% Budget, Seed {target_seed})"
        )

    disagree_path = gradcam_dir / "gradcam_disagreement_grid.png"
    _render_gradcam_grid(
        sample_indices=disagreement_indices,
        raw_images=raw_images,
        raw_labels=raw_labels,
        models=models,
        eval_transform=eval_transform,
        class_names=class_names,
        image_size=image_size,
        device=device,
        title=disagree_title,
        out_paths=[disagree_path],
        dpi=dpi,
    )

    print(f"[P8] Saved {grid_4class_path}, {low_budget_path}, and {disagree_path}")
    return {
        "gradcam_4class_grid": str(grid_4class_path),
        "gradcam_comparison_low_budget": str(low_budget_path),
        "gradcam_disagreement_grid": str(disagree_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate pure PyTorch Grad-CAM grids on layer4[-1]."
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
    run_gradcam(cfg)


if __name__ == "__main__":
    main()
