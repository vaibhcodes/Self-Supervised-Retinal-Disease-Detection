"""Pipeline 3: Top-level picklable OCT-safe transforms (no lambdas, no vertical flips)."""

from __future__ import annotations

from typing import Callable

import torch
from PIL import Image
import torchvision.transforms as T


class GrayscaleTo3Channel:
    """Convert a 1-channel grayscale PIL image or Tensor to 3 channels for ResNet-18."""

    def __call__(self, img: Image.Image | torch.Tensor) -> Image.Image | torch.Tensor:
        if isinstance(img, torch.Tensor):
            if img.ndim == 2:
                img = img.unsqueeze(0)
            if img.shape[0] == 1:
                return img.repeat(3, 1, 1)
            return img
        return img.convert("RGB")


class GaussianNoise:
    """Add zero-mean Gaussian noise to a float tensor in [0, 1] and clamp."""

    def __init__(self, std: float = 0.03) -> None:
        self.std = float(std)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.std <= 0.0:
            return tensor
        noise = torch.randn_like(tensor) * self.std
        return torch.clamp(tensor + noise, 0.0, 1.0)


class TwoViewTransform:
    """Apply a stochastic base transform twice to produce two correlated views for SimCLR."""

    def __init__(self, base_transform: Callable) -> None:
        self.base_transform = base_transform

    def __call__(self, img: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        return self.base_transform(img), self.base_transform(img)


def build_simclr_transform(aug_version: str, target_size: int) -> TwoViewTransform:
    """Build OCT-safe SimCLR two-view transform for aug_v1, aug_v2, or aug_v3 (no vertical flips)."""
    norm = T.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))

    if aug_version == "aug_v1":
        base = T.Compose(
            [
                T.Resize((target_size, target_size)),
                T.RandomResizedCrop(size=target_size, scale=(0.5, 1.0)),
                T.RandomHorizontalFlip(p=0.5),
                T.ColorJitter(brightness=0.2, contrast=0.2),
                T.ToTensor(),
                GrayscaleTo3Channel(),
                norm,
            ]
        )
    elif aug_version == "aug_v2":
        base = T.Compose(
            [
                T.RandomResizedCrop(size=target_size, scale=(0.2, 1.0)),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomAffine(degrees=10, translate=(0.05, 0.05)),
                T.ColorJitter(brightness=0.35, contrast=0.35),
                T.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5)),
                T.ToTensor(),
                GrayscaleTo3Channel(),
                norm,
            ]
        )
    elif aug_version == "aug_v3":
        base = T.Compose(
            [
                T.RandomResizedCrop(size=target_size, scale=(0.08, 1.0)),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomAffine(degrees=15, translate=(0.08, 0.08)),
                T.ColorJitter(brightness=0.4, contrast=0.4),
                T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.5),
                T.ToTensor(),
                GrayscaleTo3Channel(),
                GaussianNoise(std=0.03),
                norm,
            ]
        )
    else:
        raise ValueError(f"Unknown aug_version '{aug_version}'. Expected 'aug_v1', 'aug_v2', or 'aug_v3'.")

    return TwoViewTransform(base)


def build_finetune_transform(target_size: int) -> T.Compose:
    """Build supervised fine-tuning transform (no vertical flips)."""
    return T.Compose(
        [
            T.RandomResizedCrop(size=target_size, scale=(0.8, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomAffine(degrees=10, translate=(0.05, 0.05)),
            T.ToTensor(),
            GrayscaleTo3Channel(),
            T.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ]
    )


def build_eval_transform(target_size: int) -> T.Compose:
    """Build deterministic validation/test evaluation transform."""
    return T.Compose(
        [
            T.Resize((target_size, target_size)),
            T.ToTensor(),
            GrayscaleTo3Channel(),
            T.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ]
    )
