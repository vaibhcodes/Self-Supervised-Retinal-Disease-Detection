"""Pipeline 0: Hardware, CUDA, bfloat16, RAM, and ResNet-18 VRAM micro-benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import psutil
import torch
import torch.nn as nn
import torchvision.models as tv_models

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.hardware import get_amp_dtype, get_device, log_vram_usage


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify CUDA, bfloat16 support, system RAM, and ResNet-18 VRAM budget."
    )
    parser.add_argument(
        "--micro-batch",
        type=int,
        default=64,
        help="Micro-batch size for synthetic forward+backward benchmark (default: 64).",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=224,
        help="Square image resolution for synthetic benchmark (default: 224).",
    )
    parser.add_argument(
        "--vram-limit-gb",
        type=float,
        default=5.5,
        help="Maximum allowed peak VRAM in GB before failing (default: 5.5).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    vm = psutil.virtual_memory()
    total_ram_gb = vm.total / (1024 ** 3)
    avail_ram_gb = vm.available / (1024 ** 3)
    print(f"PyTorch: {torch.__version__}")
    print(f"System RAM: {total_ram_gb:.2f} GB total | {avail_ram_gb:.2f} GB available")

    if not torch.cuda.is_available():
        print("[FAIL] CUDA is not available. GPU execution is required.", file=sys.stderr)
        return 1

    device = get_device()
    props = torch.cuda.get_device_properties(device)
    total_vram_gb = props.total_memory / (1024 ** 3)
    bf16_supported = torch.cuda.is_bf16_supported()
    amp_dtype = get_amp_dtype(prefer_bf16=True)

    print(f"GPU: {props.name}")
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"Total VRAM: {total_vram_gb:.2f} GB")
    print(f"bfloat16 Supported: {bf16_supported} (selected AMP dtype: {amp_dtype})")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = tv_models.resnet18(weights=None)
    model.fc = nn.Linear(512, 4)
    model = model.to(device=device, memory_format=torch.channels_last)

    x = torch.randn(
        args.micro_batch,
        3,
        args.img_size,
        args.img_size,
        device=device,
        dtype=torch.float32,
    ).contiguous(memory_format=torch.channels_last)
    y = torch.randint(0, 4, (args.micro_batch,), device=device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        logits = model(x)
        loss = criterion(logits, y)

    if scaler.is_enabled():
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        optimizer.step()

    torch.cuda.synchronize(device)
    peak_vram_gb = log_vram_usage(
        f"ResNet-18 fwd+bwd (batch={args.micro_batch}, size={args.img_size}x{args.img_size}, {amp_dtype}, channels_last)"
    )

    if peak_vram_gb > args.vram_limit_gb:
        print(
            f"[FAIL] Peak VRAM {peak_vram_gb:.3f} GB exceeds limit {args.vram_limit_gb:.2f} GB.",
            file=sys.stderr,
        )
        return 1

    print(
        f"[PASS] Hardware check passed (peak VRAM {peak_vram_gb:.3f} GB <= {args.vram_limit_gb:.2f} GB)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
