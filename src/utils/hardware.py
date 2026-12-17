"""Device selection, AMP dtype detection, and CUDA VRAM logging."""

from __future__ import annotations

import torch


def get_device() -> torch.device:
    """Return CUDA device if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_amp_dtype(prefer_bf16: bool = True) -> torch.dtype:
    """Return bfloat16 on supported CUDA GPUs when preferred, else float16 (or float32 on CPU)."""
    if not torch.cuda.is_available():
        return torch.float32
    if prefer_bf16 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def log_vram_usage(tag: str = "") -> float:
    """Return peak allocated CUDA VRAM in GB and print a tagged summary when available."""
    if not torch.cuda.is_available():
        return 0.0

    alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    prefix = f"[VRAM] {tag}: " if tag else "[VRAM] "
    print(f"{prefix}allocated={alloc_gb:.3f} GB, peak={peak_gb:.3f} GB")
    return float(peak_gb)
