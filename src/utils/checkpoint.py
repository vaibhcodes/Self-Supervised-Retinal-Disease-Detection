"""Atomic checkpoint saving/loading and backbone-only weight export."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def save_checkpoint(state: dict[str, Any], path: str | Path) -> None:
    """Atomically save a training/evaluation checkpoint dictionary to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    torch.save(state, tmp_path)
    os.replace(tmp_path, target)


def load_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint dictionary from disk."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Checkpoint not found: {target}")
    return torch.load(target, map_location=map_location, weights_only=False)


def save_backbone_only(encoder: nn.Module, path: str | Path) -> None:
    """Atomically export only the encoder/backbone state_dict on CPU."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().cpu() for k, v in encoder.state_dict().items()}
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    torch.save(cpu_state, tmp_path)
    os.replace(tmp_path, target)
