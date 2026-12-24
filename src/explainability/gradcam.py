"""Pure PyTorch Grad-CAM for ResNet-18 (Scratch, ImageNet, SimCLR) with reproducible selection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.models.backbone import build_resnet18_backbone
from src.models.classifier import OCTClassifier
from src.utils.checkpoint import load_checkpoint


class ResNet18GradCAM:
    """Forward + backward hook Grad-CAM on ResNet-18 `model.backbone.layer4[-1]`."""

    def __init__(self, model: OCTClassifier, target_layer: torch.nn.Module | None = None) -> None:
        self.model = model
        self.model.eval()
        self.target_layer = target_layer if target_layer is not None else model.backbone.layer4[-1]
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._fwd_handle = self.target_layer.register_forward_hook(self._on_forward)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._on_backward)

    def _on_forward(self, _module: torch.nn.Module, _inp: Any, output: torch.Tensor) -> None:
        self._activations = output.detach()

    def _on_backward(self, _module: torch.nn.Module, _grad_in: Any, grad_out: tuple[torch.Tensor, ...]) -> None:
        self._gradients = grad_out[0].detach()

    def remove_hooks(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate(self, x: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int, float]:
        """Compute normalized [0, 1] Grad-CAM heatmap for single image tensor (1, 3, H, W)."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        probs = torch.softmax(logits.float(), dim=1)
        pred_cls = int(torch.argmax(probs, dim=1).item())
        conf = float(probs[0, pred_cls].item())

        target_cls = pred_cls if class_idx is None else int(class_idx)
        score = logits[0, target_cls]
        score.backward()

        assert self._activations is not None and self._gradients is not None
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()
        c_min, c_max = float(cam_np.min()), float(cam_np.max())
        if c_max - c_min > 1e-8:
            cam_np = (cam_np - c_min) / (c_max - c_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np, pred_cls, conf


def load_trained_classifier(
    ckpt_path: Path,
    device: torch.device,
    num_classes: int = 4,
    dropout: float = 0.2,
) -> OCTClassifier:
    """Load any trained Scratch/ImageNet/SimCLR OCTClassifier checkpoint."""
    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    state_dict = ckpt.get("model_state_dict", ckpt)
    backbone, feat_dim = build_resnet18_backbone("scratch")
    model = OCTClassifier(backbone=backbone, feat_dim=feat_dim, num_classes=num_classes, dropout=dropout)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


def save_cross_model_gradcam_grid(
    samples: list[dict[str, Any]],
    models: dict[str, OCTClassifier],
    class_names: list[str],
    device: torch.device,
    out_path: Path,
    title: str,
    dpi: int = 300,
) -> Path:
    """Render Original + per-model Grad-CAM overlays side-by-side for identical inputs."""
    model_names = list(models.keys())
    n_rows = len(samples)
    n_cols = 1 + len(model_names)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.0 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    extractors = {name: ResNet18GradCAM(m) for name, m in models.items()}
    try:
        for r_idx, sample in enumerate(samples):
            img_u8 = sample["image_u8"]
            x = sample["tensor"].unsqueeze(0).to(device)
            true_cls = int(sample["label"])

            ax0 = axes[r_idx, 0]
            ax0.imshow(img_u8, cmap="gray", vmin=0, vmax=255)
            ax0.set_title(f"Original\nTrue: {class_names[true_cls]}", fontsize=9)
            ax0.axis("off")

            for c_idx, m_name in enumerate(model_names, start=1):
                cam, pred_cls, conf = extractors[m_name].generate(x)
                from PIL import Image as _PILImage
                vis_u8 = np.asarray(_PILImage.fromarray(img_u8, mode="L").resize((cam.shape[1], cam.shape[0]), _PILImage.Resampling.BILINEAR), dtype=np.uint8)
                ax = axes[r_idx, c_idx]
                ax.imshow(vis_u8, cmap="gray", vmin=0, vmax=255)
                ax.imshow(cam, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
                status = "OK" if pred_cls == true_cls else "ERR"
                ax.set_title(
                    f"{m_name}\nPred: {class_names[pred_cls]} ({conf:.2f}) [{status}]",
                    fontsize=8.5,
                    color="#1B365D" if status == "OK" else "#B91C1C",
                )
                ax.axis("off")
    finally:
        for ext in extractors.values():
            ext.remove_hooks()

    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path
