# SPDX-License-Identifier: Apache-2.0
"""Linear-interpolation rectified-flow schedule and deterministic DDIM step.

All functions operate in canonical sigma units t in [0, 1] where:
    x_t = (1 - t) * x_0 + t * eps
    v   = eps - x_0
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor


def _expand_right(t: Tensor, ndim: int) -> Tensor:
    return t.reshape(t.shape + (1,) * (ndim - t.ndim))


def shifted_time(u: Tensor, shift: float) -> Tensor:
    """Warp u in [0, 1] by t = shift * u / (1 + (shift - 1) * u)."""
    return shift * u / (1.0 + (shift - 1.0) * u)


def trailing_nodes(steps: int, shift: float | None = 5.0) -> Tensor:
    """Strictly decreasing fp64 timestep nodes of length ``steps + 1`` ending at 0.0."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    u = np.arange(1.0, 0.0, -1.0 / steps, dtype=np.float64)
    if shift is not None:
        u = shift * u / (1.0 + (shift - 1.0) * u)
    nodes = np.concatenate([u, np.array([0.0], dtype=np.float64)])
    return torch.from_numpy(nodes)


__all__ = [
    "ddim_step",
    "flow_add_noise",
    "flow_to_noise",
    "flow_to_x0",
    "flow_to_x0_and_noise",
    "flow_velocity_target",
    "sample_logit_normal_shifted",
    "sample_uniform_shifted",
    "shifted_time",
    "trailing_nodes",
]


def flow_add_noise(x0: Tensor, eps: Tensor, t: Tensor) -> Tensor:
    """Linear-interpolation forward x_t = (1 - t) * x0 + t * eps."""
    t_b = _expand_right(t, x0.ndim)
    return (1.0 - t_b) * x0 + t_b * eps


def flow_velocity_target(x0: Tensor, eps: Tensor) -> Tensor:
    """Rectified-flow velocity target v = eps - x0."""
    return eps - x0


def flow_to_x0_and_noise(x_t: Tensor, v: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
    """Invert rectified-flow velocity ``v = eps - x_0`` into ``(pred_x0, pred_eps)``."""
    t_b = _expand_right(t, x_t.ndim)
    a_t = 1.0 - t_b
    b_t = t_b
    denom = a_t + b_t
    pred_x0 = (x_t - b_t * v) / denom
    pred_eps = (x_t + a_t * v) / denom
    return pred_x0, pred_eps


def flow_to_x0(x_t: Tensor, v: Tensor, t: Tensor) -> Tensor:
    """Recover clean estimate x0 from (x_t, v, t)."""
    pred_x0, _ = flow_to_x0_and_noise(x_t, v, t)
    return pred_x0


def flow_to_noise(x_t: Tensor, x0: Tensor, t: Tensor) -> Tensor:
    """Recover implied ODE noise endpoint eps = (x_t - (1 - t) * x0) / t."""
    t_b = _expand_right(t, x_t.ndim)
    return (x_t - (1.0 - t_b) * x0) / t_b


def ddim_step(x_t: Tensor, v: Tensor, t: Tensor, s: Tensor) -> Tensor:
    """Deterministic DDIM transition from timestep ``t`` to ``s``."""
    pred_x0, pred_eps = flow_to_x0_and_noise(x_t, v, t)
    return flow_add_noise(pred_x0, pred_eps, s).to(x_t.dtype)


def sample_uniform_shifted(
    batch: int,
    *,
    shift: float | None,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
    clamp_min: float | None = None,
    clamp_max: float | None = None,
) -> Tensor:
    """Sample uniform times in fp64, warp by shift, clamp, and cast to fp32 on device."""
    u = torch.rand((batch,), generator=generator, dtype=torch.float64)
    if shift is not None:
        u = shifted_time(u, shift)
    if clamp_min is not None:
        u = u.clamp_min(clamp_min)
    if clamp_max is not None:
        u = u.clamp_max(clamp_max)
    return u.to(device=device, dtype=torch.float32)


def sample_logit_normal_shifted(
    batch: int,
    *,
    loc: float = 0.0,
    scale: float = 1.0,
    shift: float | None = 0.6,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Sample logit-normal timesteps tau = shift * sigmoid(z) / (1 + (shift - 1) * sigmoid(z))."""
    z = torch.randn((batch,), generator=generator, dtype=torch.float64) * scale + loc
    u = torch.sigmoid(z)
    if shift is not None:
        u = shifted_time(u, shift)
    return u.to(device=device, dtype=torch.float32)
