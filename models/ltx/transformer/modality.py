# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True)
class Modality:
    """Video tokens [B,N,C], their sigma and physical bounds [B,3,N,2]."""

    latent: Tensor
    sigma: Tensor
    timesteps: Tensor
    positions: Tensor
    context: Tensor
    context_mask: Tensor | None = None
