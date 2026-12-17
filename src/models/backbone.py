"""ResNet-18 backbone factory for Scratch, ImageNet, and SimCLR initializations."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def build_resnet18_backbone(
    init_mode: Literal["scratch", "imagenet", "simclr"],
    simclr_ckpt: Path | None = None,
) -> tuple[nn.Module, int]:
    """Build a ResNet-18 backbone with ``fc = nn.Identity()`` and feature dim 512.

    Args:
        init_mode: One of ``"scratch"``, ``"imagenet"``, or ``"simclr"``.
        simclr_ckpt: Path to a SimCLR backbone checkpoint (``best_encoder.pt``)
            when ``init_mode == "simclr"``.

    Returns:
        Tuple of ``(backbone, feat_dim)`` where ``feat_dim == 512``.
    """
    feat_dim = 512

    if init_mode == "scratch":
        backbone = resnet18(weights=None)
        backbone.fc = nn.Identity()
        return backbone, feat_dim

    if init_mode == "imagenet":
        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        backbone.fc = nn.Identity()
        return backbone, feat_dim

    if init_mode == "simclr":
        if simclr_ckpt is None:
            raise ValueError("simclr_ckpt must be provided when init_mode='simclr'.")
        ckpt_path = Path(simclr_ckpt)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"SimCLR checkpoint not found: {ckpt_path}")

        backbone = resnet18(weights=None)
        backbone.fc = nn.Identity()

        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "encoder" in state and isinstance(state["encoder"], dict):
            state_dict = state["encoder"]
        elif isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
            state_dict = state["state_dict"]
        else:
            state_dict = state

        backbone.load_state_dict(state_dict, strict=True)
        return backbone, feat_dim

    raise ValueError(
        f"Unsupported init_mode={init_mode!r}. Expected 'scratch', 'imagenet', or 'simclr'."
    )
