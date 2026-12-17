"""NT-Xent contrastive loss and two-pass GradCache step for SimCLR."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def nt_xent_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    temperature: float = 0.2,
) -> torch.Tensor:
    """Compute symmetric InfoNCE (NT-Xent) loss in float32.

    Args:
        z1: First view projections of shape ``(N, D)``.
        z2: Second view projections of shape ``(N, D)``.
        temperature: Softmax temperature scaling factor.

    Returns:
        Scalar mean NT-Xent loss tensor.
    """
    z1_f = F.normalize(z1.float(), dim=-1)
    z2_f = F.normalize(z2.float(), dim=-1)

    batch_size = z1_f.shape[0]
    z = torch.cat([z1_f, z2_f], dim=0)  # (2N, D)
    logits = torch.matmul(z, z.T) / temperature  # (2N, 2N)

    self_mask = torch.eye(2 * batch_size, device=z.device, dtype=torch.bool)
    logits = logits.masked_fill(self_mask, float("-inf"))

    targets = torch.cat(
        [
            torch.arange(batch_size, 2 * batch_size, device=z.device),
            torch.arange(0, batch_size, device=z.device),
        ],
        dim=0,
    )
    return F.cross_entropy(logits, targets)


def gradcache_simclr_step(
    model: nn.Module,
    view1_list: list[torch.Tensor],
    view2_list: list[torch.Tensor],
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    amp_dtype: torch.dtype | None,
    temperature: float = 0.2,
) -> float:
    """Execute one exact two-pass GradCache SimCLR optimization step.

    Pass 1 runs all micro-batches under ``torch.no_grad()`` to collect projected
    embeddings ``z1, z2``. The full-batch NT-Xent loss is computed over the
    concatenated embeddings to obtain exact cached gradients ``dL/dz``.
    Pass 2 re-runs each micro-batch with autograd enabled and backpropagates
    the surrogate ``(z1_i * grad_z1_i).sum() + (z2_i * grad_z2_i).sum()``.
    """
    if len(view1_list) != len(view2_list) or len(view1_list) == 0:
        raise ValueError("view1_list and view2_list must be non-empty and of equal length.")

    optimizer.zero_grad(set_to_none=True)

    device_type = "cuda" if view1_list[0].is_cuda else "cpu"
    use_amp = device_type == "cuda" and amp_dtype is not None

    # Pass 1: Collect detached projections without building activation graphs.
    z1_chunks: list[torch.Tensor] = []
    z2_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for v1, v2 in zip(view1_list, view2_list):
            with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
                _, z1_i = model(v1)
                _, z2_i = model(v2)
            z1_chunks.append(z1_i.detach().float())
            z2_chunks.append(z2_i.detach().float())

    chunk_sizes = [chunk.shape[0] for chunk in z1_chunks]
    z1_cat = torch.cat(z1_chunks, dim=0).detach().requires_grad_(True)
    z2_cat = torch.cat(z2_chunks, dim=0).detach().requires_grad_(True)

    loss = nt_xent_loss(z1_cat, z2_cat, temperature=temperature)
    loss.backward()
    loss_val = float(loss.detach().item())

    if z1_cat.grad is None or z2_cat.grad is None:
        raise RuntimeError("GradCache failed to compute projection gradients.")

    grad_z1_list = list(torch.split(z1_cat.grad.detach(), chunk_sizes, dim=0))
    grad_z2_list = list(torch.split(z2_cat.grad.detach(), chunk_sizes, dim=0))

    # Pass 2: Re-forward one micro-batch at a time and backpropagate cached gradients.
    for v1, v2, gz1, gz2 in zip(view1_list, view2_list, grad_z1_list, grad_z2_list):
        with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
            _, z1_i = model(v1)
            _, z2_i = model(v2)
        surrogate = (z1_i.float() * gz1).sum() + (z2_i.float() * gz2).sum()
        if scaler is not None and scaler.is_enabled():
            scaler.scale(surrogate).backward()
        else:
            surrogate.backward()

    if scaler is not None and scaler.is_enabled():
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()

    optimizer.zero_grad(set_to_none=True)
    return loss_val
