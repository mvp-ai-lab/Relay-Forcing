# SPDX-License-Identifier: Apache-2.0 AND MIT
# MIT License
#
# Copyright (c) Authors of
# "PRoPE: Projective Positional Encoding for Multiview Transformers"
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Fused PRoPE camera encoding for self-attention, ported from SolarWM.

SolarWM's ``camera_prope.py`` trimmed to the fused path with intrinsics and
``linear`` or ``logd4`` translation transforms. After ordinary RoPE, a
self-attention layer maps
``q <- P^T q``, ``k <- P^-1 k`` and ``v <- P^-1 v``, runs one attention, and
maps ``out <- P out`` before its output projection, where
``P = lift(K_norm) @ viewmat`` and ``K_norm`` keeps ``fx, fy`` of ``K`` with a
zero principal point. Every 4-channel group of the head dimension is
transformed by the same ``P``.

One camera covers each latent frame, so the matrices are ``[B, T, 4, 4]`` and
the frame-major token axis ``L = T * S`` groups ``S`` tokens per camera. The
matrices are built once per forward in the camera dtype (fp32) and cast to the
activation dtype only when applied.
"""

from __future__ import annotations

import torch


def transform_relative_viewmats(
    viewmats: torch.Tensor,
    translation_transform: str = "linear",
) -> torch.Tensor:
    """Transform relative W2C translation without changing the input or rotation.

    ``linear`` preserves the matrices. SolarWM's ``logd4`` preserves the
    translation direction and maps its norm ``d`` to ``log1p(d) / 4``.
    """
    if translation_transform == "linear":
        return viewmats
    if translation_transform != "logd4":
        raise ValueError(f"unknown camera translation transform: {translation_transform}")
    translation = viewmats[..., :3, 3]
    working = translation.to(torch.float64 if translation.dtype == torch.float64 else torch.float32)
    norm = torch.linalg.vector_norm(working, dim=-1, keepdim=True)
    safe_norm = norm.clamp_min(torch.finfo(working.dtype).tiny)
    scale = torch.where(norm > 0, torch.log1p(norm) / (4.0 * safe_norm), 0.0)
    transformed = viewmats.clone()
    transformed[..., :3, 3] = (working * scale).to(translation.dtype)
    return transformed


@torch.autocast("cuda", enabled=False)
def prope_matrices(
    viewmats: torch.Tensor,
    Ks: torch.Tensor,
    camera_translation_transform: str = "linear",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(P^T, P^-1, P)`` for the q, k/v and output transforms.

    Args:
        viewmats: ``[..., 4, 4]`` world-to-camera SE(3) matrices, already
            relative to the clip's first frame.
        Ks: ``[..., 3, 3]`` pinhole intrinsics without skew.
        camera_translation_transform: ``linear`` preserves translation.
            ``logd4`` maps its length ``d`` to ``log1p(d) / 4`` while keeping
            its direction and the camera rotation. Stored cameras are unchanged.
    """
    viewmats = transform_relative_viewmats(viewmats, camera_translation_transform)

    # Normalize camera intrinsics.
    Ks_norm = torch.zeros_like(Ks)
    Ks_norm[..., 0, 0] = Ks[..., 0, 0]
    Ks_norm[..., 1, 1] = Ks[..., 1, 1]
    Ks_norm[..., 2, 2] = 1.0

    # - K is an `image<-camera` transform.
    # - viewmats is a `camera<-world` transform.
    # - P = lift(K) @ viewmats is an `image<-world` transform.
    P = torch.einsum("...ij,...jk->...ik", _lift_K(Ks_norm), viewmats)
    P_inv = torch.einsum(
        "...ij,...jk->...ik",
        _invert_SE3(viewmats),
        _lift_K(_invert_K(Ks_norm)),
    )
    return P.transpose(-1, -2), P_inv, P


def apply_tiled_projmat(feats: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Apply one ``D x D`` matrix per camera to every ``D``-channel group.

    Args:
        feats: ``[B, L, num_heads, head_dim]`` with frame-major tokens, ``L`` a
            multiple of the camera count.
        matrix: ``[B, cameras, D, D]``.
    """
    batch, seqlen, num_heads, feat_dim = feats.shape
    cameras, D = matrix.shape[1], matrix.shape[-1]
    matrix = matrix.to(dtype=feats.dtype)
    return torch.einsum(
        "bcij,bcsnpj->bcsnpi",
        matrix,
        feats.reshape(batch, cameras, seqlen // cameras, num_heads, feat_dim // D, D),
    ).reshape(feats.shape)


def _invert_SE3(transforms: torch.Tensor) -> torch.Tensor:
    """Invert a 4x4 SE(3) matrix."""
    Rinv = transforms[..., :3, :3].transpose(-1, -2)
    out = torch.zeros_like(transforms)
    out[..., :3, :3] = Rinv
    out[..., :3, 3] = -torch.einsum("...ij,...j->...i", Rinv, transforms[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


def _lift_K(Ks: torch.Tensor) -> torch.Tensor:
    """Lift 3x3 matrices to homogeneous 4x4 matrices."""
    out = Ks.new_zeros(Ks.shape[:-2] + (4, 4))
    out[..., :3, :3] = Ks
    out[..., 3, 3] = 1.0
    return out


def _invert_K(Ks: torch.Tensor) -> torch.Tensor:
    """Invert 3x3 intrinsics matrices. Assumes no skew."""
    out = torch.zeros_like(Ks)
    out[..., 0, 0] = 1.0 / Ks[..., 0, 0]
    out[..., 1, 1] = 1.0 / Ks[..., 1, 1]
    out[..., 0, 2] = -Ks[..., 0, 2] / Ks[..., 0, 0]
    out[..., 1, 2] = -Ks[..., 1, 2] / Ks[..., 1, 1]
    out[..., 2, 2] = 1.0
    return out
