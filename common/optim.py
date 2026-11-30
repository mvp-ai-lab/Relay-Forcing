# SPDX-License-Identifier: Apache-2.0
"""Optimizer construction, batch-size derivation, LR schedules, and guarded stepping."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import torch
from torch import nn

from . import dist as dist_ops


def derive_grad_accum(global_batch_size: int, micro_batch_size: int, world_size: int) -> int:
    """Derive per-rank gradient accumulation steps from global_batch_size and WORLD_SIZE."""
    if global_batch_size <= 0 or micro_batch_size <= 0 or world_size <= 0:
        raise ValueError(
            f"Batch sizes and world_size must be positive: global={global_batch_size}, "
            f"micro={micro_batch_size}, world={world_size}"
        )
    denom = micro_batch_size * world_size
    if global_batch_size % denom != 0:
        raise ValueError(
            f"global_batch_size={global_batch_size} is not divisible by "
            f"micro_batch_size ({micro_batch_size}) * world_size ({world_size})"
        )
    return global_batch_size // denom


def build_adamw(
    groups: Sequence[tuple[Iterable[nn.Parameter], dict[str, Any]]],
    *,
    allow_fused: bool = True,
) -> torch.optim.AdamW:
    """Build one AdamW optimizer from explicit (parameters, opt_cfg) pairs."""
    param_groups = []
    use_fused = allow_fused and torch.cuda.is_available()
    for params, spec in groups:
        plist = [p for p in params if p.requires_grad]
        if not plist:
            continue
        use_fused = use_fused and bool(spec.get("fused", True))
        betas = spec.get("betas", (0.9, 0.999))
        param_groups.append(
            {
                "params": plist,
                "lr": float(spec["lr"]),
                "betas": (float(betas[0]), float(betas[1])),
                "weight_decay": float(spec.get("weight_decay", 0.0)),
                "eps": float(spec.get("eps", 1e-8)),
            }
        )
    if not param_groups:
        raise ValueError("Cannot build AdamW with zero trainable parameters")
    return torch.optim.AdamW(param_groups, fused=use_fused)


def build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    spec: dict[str, Any],
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = int(spec.get("warmup_steps", 0))
    total_steps = int(spec.get("total_steps", 1))
    min_lr_ratio = float(spec.get("min_lr_ratio", 0.0))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        denom = max(total_steps - warmup_steps, 1)
        progress = min(max(step - warmup_steps, 0) / denom, 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def clip_and_step(
    optimizer: torch.optim.Optimizer,
    parameters: Iterable[nn.Parameter],
    *,
    max_norm: float,
    skip_threshold: float | None = None,
) -> tuple[bool, float]:
    """Clip gradient norm, skip on non-finite or spike, step, and zero_grad.

    Returns ``(stepped, global_grad_norm)``.
    """
    params = [p for p in parameters if p.requires_grad and p.grad is not None]
    if not params:
        optimizer.zero_grad(set_to_none=True)
        return False, 0.0

    total_norm_t = torch.nn.utils.clip_grad_norm_(params, max_norm=max_norm)
    if hasattr(total_norm_t, "full_tensor"):
        total_norm_t = total_norm_t.full_tensor()
    total_norm = float(total_norm_t.detach().item())

    local_bad = int(
        (not math.isfinite(total_norm))
        or (skip_threshold is not None and total_norm > skip_threshold)
    )
    if dist_ops.is_distributed():
        flag = torch.tensor([local_bad], dtype=torch.int32, device=dist_ops.device())
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
        any_bad = bool(flag.item() > 0)
    else:
        any_bad = bool(local_bad)

    if any_bad:
        optimizer.zero_grad(set_to_none=True)
        return False, total_norm

    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return True, total_norm
