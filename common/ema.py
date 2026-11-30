# SPDX-License-Identifier: Apache-2.0
"""Exponential moving average supporting plain and FSDP2-sharded parameters."""

from __future__ import annotations

import torch
from torch import nn


class EMA:
    """Maintains an EMA shadow module synchronized in-place with an online module."""

    def __init__(self, shadow: nn.Module, decay: float) -> None:
        if not 0.0 <= decay <= 1.0:
            raise ValueError(f"EMA decay must be in [0, 1], got {decay}")
        self.shadow = shadow
        self.decay = float(decay)
        self.shadow.requires_grad_(False)
        self.shadow.eval()

    @torch.no_grad()
    def copy_from(self, online: nn.Module) -> None:
        for (_, sp), (_, op) in zip(
            self.shadow.named_parameters(), online.named_parameters(), strict=True
        ):
            sp.data.copy_(op.data)
        for (_, sb), (_, ob) in zip(
            self.shadow.named_buffers(), online.named_buffers(), strict=True
        ):
            sb.data.copy_(ob.data)

    @torch.no_grad()
    def update(self, online: nn.Module) -> None:
        alpha = 1.0 - self.decay
        for (_, sp), (_, op) in zip(
            self.shadow.named_parameters(), online.named_parameters(), strict=True
        ):
            if not op.requires_grad:
                continue
            sp.data.mul_(self.decay).add_(op.data.to(sp.dtype), alpha=alpha)
        for (_, sb), (_, ob) in zip(
            self.shadow.named_buffers(), online.named_buffers(), strict=True
        ):
            sb.data.copy_(ob.data)
