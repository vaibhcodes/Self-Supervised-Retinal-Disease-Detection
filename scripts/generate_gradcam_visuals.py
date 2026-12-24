"""Generate Grad-CAM explainability, cross-model comparison, and misclassification figures."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.augmentations import build_eval_transform
from src.data.datasets import MemmapOCTDataset
from src.explainability.gradcam import ResNet18GradCAM, load_trained_classifier
from src.utils.config import load_config
from src.utils.hardware import get_device

NAVY = "#1B365D"
SLATE = "#475569"
OK_GREEN = "#15803D"
ERR_RED = "#B91C1C"


def _collect_preds(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    probs_all, labels_all = [], []
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device, non_blocking=True))
            probs_all.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
            labels_all.append(y.numpy())
    probs = np.concatenate(probs_all, axis=0)
    labels = np.concatenate(labels_all, axis=0)
    preds = np.argmax(probs, axis=1)
    confs = np.max(probs, axis=1)
    return labels, preds, confs


def _render_triplets(
    samples: list[dict[str, Any]],
    model: torch.nn.Module,
    model_label: str,
    class_names: list[str],
    device: torch.device,
    out_path: Path,
    title: str,
    dpi: int = 300,
) -> Path:
    """Render Original | Grad-CAM Heatmap | Overlay for each sample."""
    n_rows = len(samples)
    fig, axes = plt.subplots(n_rows, 3, figsize=(9.6, 3.0 * n_rows), facecolor="white")
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    ext = ResNet18GradCAM(model)
    try:
        for r, s in enumerate(samples):
            img_u8 = s["image_u8"]
            x = s["tensor"].unsqueeze(0).to(device)
            true_cls = int(s["label"])
            cam, pred_cls, conf = ext.generate(x)
            is_ok = pred_cls == true_cls
            status = "Correct" if is_ok else "Incorrect"
            st_color = OK_GREEN if is_ok else ERR_RED

            axes[r, 0].imshow(img_u8, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            axes[r, 0].set_title(f"Original (idx={s['idx']})\nTrue: {class_names[true_cls]}", fontsize=8.8, color=NAVY, fontweight="bold")

            axes[r, 1].imshow(cam, cmap="jet", vmin=0.0, vmax=1.0, interpolation="bilinear")
            axes[r, 1].set_title(f"Grad-CAM Heatmap\n({model_label}, layer4[-1])", fontsize=8.8, color=NAVY)

            from PIL import Image as _PILImage
            vis_u8 = np.asarray(_PILImage.fromarray(img_u8, mode="L").resize((cam.shape[1], cam.shape[0]), _PILImage.Resampling.BILINEAR), dtype=np.uint8)
            axes[r, 2].imshow(vis_u8, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            axes[r, 2].imshow(cam, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0, interpolation="bilinear")
            axes[r, 2].set_title(
                f"Overlay [{status}]\nPred: {class_names[pred_cls]} ({conf:.1%})",
                fontsize=8.8,
                color=st_color,
                fontweight="bold",
            )

            for c in range(3):
                axes[r, c].set_xticks([])
                axes[r, c].set_yticks([])
    finally:
        ext.remove_hooks()

    fig.suptitle(title, fontsize=11.5, fontweight="bold", color=NAVY, y=0.995)
    fig.text(
        0.5,
        0.005,
        "Heatmap normalization: per-sample min-max to [0, 1] on ReLU(sum(w_k * A_k)) at ResNet-18 layer4[-1]. Not clinical localization.",
        ha="center",
        fontsize=7.6,
        color=SLATE,
    )
    fig.tight_layout(rect=[0, 0.025, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out_path


def _render_cross_model(
    samples: list[dict[str, Any]],
    models: dict[str, torch.nn.Module],
    class_names: list[str],
    device: torch.device,
    out_path: Path,
    title: str,
    dpi: int = 300,
) -> Path:
    """Compare Original + per-model Grad-CAM overlays on identical OCT scans."""
    m_names = list(models.keys())
    n_rows = len(samples)
    n_cols = 1 + len(m_names)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.4 * n_cols, 3.0 * n_rows), facecolor="white")
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    extractors = {n: ResNet18GradCAM(m) for n, m in models.items()}
    try:
        for r, s in enumerate(samples):
            img_u8 = s["image_u8"]
            x = s["tensor"].unsqueeze(0).to(device)
            true_cls = int(s["label"])

            axes[r, 0].imshow(img_u8, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            axes[r, 0].set_title(f"Original (idx={s['idx']})\nTrue: {class_names[true_cls]}", fontsize=8.8, color=NAVY, fontweight="bold")
            axes[r, 0].set_xticks([])
            axes[r, 0].set_yticks([])

            for c, name in enumerate(m_names, start=1):
                cam, pred_cls, conf = extractors[name].generate(x)
                from PIL import Image as _PILImage
                vis_u8 = np.asarray(_PILImage.fromarray(img_u8, mode="L").resize((cam.shape[1], cam.shape[0]), _PILImage.Resampling.BILINEAR), dtype=np.uint8)
                is_ok = pred_cls == true_cls
                axes[r, c].imshow(vis_u8, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                axes[r, c].imshow(cam, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0, interpolation="bilinear")
                axes[r, c].set_title(
                    f"{name.upper()} [{'Correct' if is_ok else 'Incorrect'}]\nPred: {class_names[pred_cls]} ({conf:.1%})",
                    fontsize=8.5,
                    color=OK_GREEN if is_ok else ERR_RED,
                    fontweight="bold",
                )
                axes[r, c].set_xticks([])
                axes[r, c].set_yticks([])
    finally:
        for ext in extractors.values():
            ext.remove_hooks()

    fig.suptitle(title, fontsize=11.5, fontweight="bold", color=NAVY, y=0.995)
    fig.text(
        0.5,
        0.005,
        "Identical inputs compared across available trained checkpoints (min-max normalized [0, 1] Grad-CAM at layer4[-1]).",
        ha="center",
        fontsize=7.6,
        color=SLATE,
    )
    fig.tight_layout(rect=[0, 0.025, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM figures from trained checkpoints.")
    parser.add_argument("--config", type=str, default="configs/pilot_28.yaml")
    parser.add_argument("--budget", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-split", type=str, default="val", choices=["val", "test"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = Path(__file__).resolve().parents[1]
    data_dir = Path(cfg["data_dir"])
    ft_dir = Path(cfg["artifacts_dir"]) / "finetune"
    img_dir = root / "docs" / "images"

    device = get_device()
    image_size = int(cfg["image_size"])
    num_classes = int(cfg.get("num_classes", 4))
    class_names = list(cfg.get("class_names", ["CNV", "DME", "Drusen", "Normal"]))
    dropout = float(cfg["finetune"].get("dropout", 0.2))
    dpi = max(500, int(cfg.get("eval", {}).get("dpi", 300)))

    models: dict[str, torch.nn.Module] = {}
    for init_mode in ["scratch", "imagenet", "simclr"]:
        ckpt_p = ft_dir / f"{init_mode}_b{args.budget}_s{args.seed}" / "best_model.pt"
        if ckpt_p.is_file():
            models[init_mode] = load_trained_classifier(ckpt_p, device=device, num_classes=num_classes, dropout=dropout)

    if not models:
        raise FileNotFoundError(f"No trained checkpoints found for b{args.budget}_s{args.seed} in {ft_dir}")

    eval_tx = build_eval_transform(image_size)
    ds = MemmapOCTDataset(data_dir / f"{args.eval_split}_images.npy", data_dir / f"{args.eval_split}_labels.npy", transform=eval_tx)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    raw_imgs = np.load(data_dir / f"{args.eval_split}_images.npy", mmap_mode="r")

    ref_name = "imagenet" if "imagenet" in models else next(iter(models.keys()))
    labels, preds, confs = _collect_preds(models[ref_name], loader, device)

    # Reproducible selection: 2 correct + 2 incorrect for gradcam_examples.png
    correct_samples: list[dict[str, Any]] = []
    for cls_id in [0, 3]:
        idxs = np.where((labels == cls_id) & (preds == cls_id))[0]
        if len(idxs) > 0:
            i = int(idxs[np.argmax(confs[idxs])])
            tx_x, lbl = ds[i]
            correct_samples.append({"idx": i, "tensor": tx_x, "label": int(lbl), "image_u8": np.asarray(raw_imgs[i], dtype=np.uint8)})

    err_idxs = np.where(preds != labels)[0]
    err_sorted = err_idxs[np.argsort(-confs[err_idxs])]
    err_samples: list[dict[str, Any]] = []
    for i_val in err_sorted[:4]:
        i = int(i_val)
        tx_x, lbl = ds[i]
        err_samples.append({"idx": i, "tensor": tx_x, "label": int(lbl), "image_u8": np.asarray(raw_imgs[i], dtype=np.uint8)})

    p1 = _render_triplets(
        correct_samples + err_samples[:2],
        models[ref_name],
        f"{ref_name}_b{args.budget}_s{args.seed}",
        class_names,
        device,
        img_dir / "gradcam_examples.png",
        title=f"Grad-CAM Examples: Correct & Incorrect Predictions ({ref_name}, {args.eval_split} split)",
        dpi=dpi,
    )
    p2 = _render_cross_model(
        correct_samples + err_samples[:2],
        models,
        class_names,
        device,
        img_dir / "gradcam_comparison.png",
        title=f"Cross-Model Grad-CAM Comparison ({' vs '.join(m.upper() for m in models)}, b{args.budget}_s{args.seed})",
        dpi=dpi,
    )
    p3 = _render_cross_model(
        err_samples,
        models,
        class_names,
        device,
        img_dir / "misclassification_analysis.png",
        title=f"High-Confidence Misclassification Analysis (b{args.budget}_s{args.seed}, {args.eval_split} split)",
        dpi=dpi,
    )
    print(f"Generated:\n- {p1}\n- {p2}\n- {p3}")


if __name__ == "__main__":
    main()
