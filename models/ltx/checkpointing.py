# SPDX-License-Identifier: Apache-2.0
import torch
from torch.utils.checkpoint import checkpoint


def maybe_checkpoint(block, *args, enabled: bool):
    if enabled and torch.is_grad_enabled():
        return checkpoint(block, *args, use_reentrant=False)
    return block(*args)
