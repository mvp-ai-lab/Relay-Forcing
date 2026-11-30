"""Activation recomputation for one transformer block."""

import torch
from torch.utils.checkpoint import checkpoint


def maybe_checkpoint(module, *args, enabled, **kwargs):
    if enabled and torch.is_grad_enabled():
        return checkpoint(module, *args, use_reentrant=False, **kwargs)
    return module(*args, **kwargs)
