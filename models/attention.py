# SPDX-License-Identifier: Apache-2.0
"""Variable-length attention supporting FlashAttention 4/3/2 and packed/batched SDPA fallback."""

from __future__ import annotations

import sys

import torch
import torch.nn as nn

try:
    from flash_attn_interface import (
        flash_attn_func as _fa3_func,
        flash_attn_varlen_func as _fa3_varlen_func,
    )

    FLASH_ATTN_3_AVAILABLE = True
except ModuleNotFoundError as exc:
    if exc.name != "flash_attn_interface":
        raise
    _fa3_func = _fa3_varlen_func = None
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn as _fa2_mod

    _fa2_func = getattr(_fa2_mod, "flash_attn_func", None)
    _fa2_varlen_func = getattr(_fa2_mod, "flash_attn_varlen_func", None)
    FLASH_ATTN_2_AVAILABLE = _fa2_varlen_func is not None
except ModuleNotFoundError as exc:
    if exc.name != "flash_attn":
        raise
    _fa2_func = _fa2_varlen_func = None
    FLASH_ATTN_2_AVAILABLE = False

_had_common = "common" in sys.modules
try:
    from flash_attn.cute import (
        flash_attn_func as _fa4_func,
        flash_attn_varlen_func as _fa4_varlen_func,
    )

    FLASH_ATTN_4_AVAILABLE = True
except ModuleNotFoundError as exc:
    missing = exc.name or ""
    if missing not in ("flash_attn", "flash_attn.cute", "cutlass") and not missing.startswith("cutlass."):
        raise
    _fa4_func = _fa4_varlen_func = None
    FLASH_ATTN_4_AVAILABLE = False
finally:
    if not _had_common and getattr(sys.modules.get("common"), "__file__", "").endswith("cutlass/base_dsl/common.py"):
        sys.modules.pop("common", None)


def _fa4_shape_supported(capability: tuple[int, int], q_dim: int, v_dim: int) -> bool:
    if capability == (9, 0):
        return 8 <= q_dim <= 256 and 8 <= v_dim <= 256 and q_dim % 8 == 0 and v_dim % 8 == 0
    if capability[0] not in (10, 11):
        return False
    standard = 8 <= q_dim <= 128 and 8 <= v_dim <= 128 and q_dim % 8 == 0 and v_dim % 8 == 0
    special = (q_dim, v_dim) in ((192, 128), (256, 256), (64, 512))
    return standard or special


def _select_backend(
    device: torch.device,
    dropout_p: float,
    version: int | None,
    q_dim: int,
    v_dim: int,
) -> int | None:
    if version not in (None, 2, 3, 4):
        raise ValueError(f"Unsupported flash attention version: {version}")
    if device.type != "cuda":
        return None
    cap = torch.cuda.get_device_capability(device)
    if version == 4:
        if FLASH_ATTN_4_AVAILABLE and dropout_p == 0 and _fa4_shape_supported(cap, q_dim, v_dim):
            return 4
        return 2 if FLASH_ATTN_2_AVAILABLE else None
    if version == 3:
        if FLASH_ATTN_3_AVAILABLE:
            return 3
        return 2 if FLASH_ATTN_2_AVAILABLE else None
    if version == 2:
        return 2 if FLASH_ATTN_2_AVAILABLE else None
    if cap[0] in (10, 11) and FLASH_ATTN_4_AVAILABLE and dropout_p == 0 and _fa4_shape_supported(cap, q_dim, v_dim):
        return 4
    if cap == (9, 0) and FLASH_ATTN_3_AVAILABLE:
        return 3
    if FLASH_ATTN_2_AVAILABLE:
        return 2
    return None


def _bottom_right_mask(q_len: int, k_len: int, *, causal: bool, window_size: tuple[int, int], device: torch.device):
    left, right = window_size
    has_window = (left is not None and left >= 0) or (right is not None and right >= 0)
    if not has_window and (not causal or q_len == k_len):
        return None
    q_pos = torch.arange(q_len, device=device) + k_len - q_len
    k_pos = torch.arange(k_len, device=device)
    mask = torch.ones((q_len, k_len), dtype=torch.bool, device=device)
    if causal:
        mask &= k_pos[None, :] <= q_pos[:, None]
    if left is not None and left >= 0:
        mask &= k_pos[None, :] >= q_pos[:, None] - left
    if right is not None and right >= 0:
        mask &= k_pos[None, :] <= q_pos[:, None] + right
    return mask


def _sdpa_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    q_bounds: list[int],
    k_bounds: list[int],
    dropout_p: float,
    softmax_scale: float | None,
    q_scale: float | None,
    causal: bool,
    window_size: tuple[int, int],
) -> torch.Tensor:
    out = torch.empty_like(q)
    for qs, qe, ks, ke in zip(q_bounds[:-1], q_bounds[1:], k_bounds[:-1], k_bounds[1:]):
        if qs == qe:
            continue
        q_seg = q[qs:qe].transpose(0, 1)
        if q_scale is not None:
            q_seg = q_seg * q_scale
        attn_mask = _bottom_right_mask(qe - qs, ke - ks, causal=causal, window_size=window_size, device=q.device)
        seg = torch.nn.functional.scaled_dot_product_attention(
            q_seg,
            k[ks:ke].transpose(0, 1),
            v[ks:ke].transpose(0, 1),
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=causal and attn_mask is None,
            scale=softmax_scale,
        ).transpose(0, 1)
        out[qs:qe].copy_(seg)
    return out


class FlashAttention(nn.Module):
    """Unified variable-length and batched attention with FA4/FA3/FA2 and SDPA fallback."""

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_lens: torch.Tensor | None = None,
        k_lens: torch.Tensor | None = None,
        dropout_p: float = 0.0,
        softmax_scale: float | None = None,
        q_scale: float | None = None,
        causal: bool = False,
        window_size: tuple[int, int] = (-1, -1),
        deterministic: bool = False,
        dtype: torch.dtype = torch.bfloat16,
        version: int | None = None,
    ) -> torch.Tensor:
        backend = _select_backend(q.device, dropout_p, version, q.size(-1), v.size(-1))
        out_dtype = q.dtype

        if backend is None:
            if q.ndim == 4:
                if q_lens is not None or k_lens is not None:
                    q_lens_eff = (
                        q_lens if q_lens is not None else torch.full((q.size(0),), q.size(1), dtype=torch.int32, device=q.device)
                    )
                    k_lens_eff = (
                        k_lens if k_lens is not None else torch.full((k.size(0),), k.size(1), dtype=torch.int32, device=k.device)
                    )
                    q_packed = torch.cat([row[:n] for row, n in zip(q, q_lens_eff.tolist())], dim=0)
                    k_packed = torch.cat([row[:n] for row, n in zip(k, k_lens_eff.tolist())], dim=0)
                    v_packed = torch.cat([row[:n] for row, n in zip(v, k_lens_eff.tolist())], dim=0)
                    qb = torch.cat([q_lens_eff.new_zeros([1]), q_lens_eff]).cumsum(0).tolist()
                    kb = torch.cat([k_lens_eff.new_zeros([1]), k_lens_eff]).cumsum(0).tolist()
                    packed_out = _sdpa_varlen(
                        q_packed, k_packed, v_packed,
                        q_bounds=qb, k_bounds=kb,
                        dropout_p=dropout_p, softmax_scale=softmax_scale, q_scale=q_scale,
                        causal=causal, window_size=window_size,
                    )
                    out = torch.zeros_like(q)
                    for i, (qs, qe) in enumerate(zip(qb[:-1], qb[1:])):
                        out[i, : qe - qs] = packed_out[qs:qe]
                    return out.to(out_dtype)

                q_b = q.transpose(1, 2)
                k_b = k.transpose(1, 2)
                v_b = v.transpose(1, 2)
                if q_scale is not None:
                    q_b = q_b * q_scale
                attn_mask = _bottom_right_mask(q.size(1), k.size(1), causal=causal, window_size=window_size, device=q.device)
                out = torch.nn.functional.scaled_dot_product_attention(
                    q_b, k_b, v_b,
                    attn_mask=attn_mask, dropout_p=dropout_p,
                    is_causal=causal and attn_mask is None, scale=softmax_scale,
                )
                return out.transpose(1, 2).contiguous().to(out_dtype)

            assert q.ndim == 3 and q_lens is not None
            k_lens_eff = q_lens if k_lens is None else k_lens
            qb = torch.cat([q_lens.new_zeros([1]), q_lens]).cumsum(0).tolist()
            kb = torch.cat([k_lens_eff.new_zeros([1]), k_lens_eff]).cumsum(0).tolist()
            return _sdpa_varlen(
                q, k, v,
                q_bounds=qb, k_bounds=kb,
                dropout_p=dropout_p, softmax_scale=softmax_scale, q_scale=q_scale,
                causal=causal, window_size=window_size,
            ).to(out_dtype)

        half_dtypes = (torch.float16, torch.bfloat16)

        def to_half(t: torch.Tensor) -> torch.Tensor:
            return t if t.dtype in half_dtypes else t.to(dtype)

        if q.ndim == k.ndim == v.ndim == 4 and q_lens is None and k_lens is None:
            qh, kh, vh = to_half(q), to_half(k), to_half(v)
            qh, kh = qh.to(vh.dtype), kh.to(vh.dtype)
            if q_scale is not None:
                qh = qh * q_scale
            kw = dict(q=qh, k=kh, v=vh, softmax_scale=softmax_scale, causal=causal, deterministic=deterministic)
            if backend == 4:
                kw.update(window_size=(None, None) if window_size == (-1, -1) else window_size, num_splits=1, return_lse=False)
                out = _fa4_func(**kw)
            elif backend == 3:
                out = _fa3_func(**kw)
            else:
                kw.update(dropout_p=dropout_p, window_size=window_size)
                out = _fa2_func(**kw)
            out = out[0] if isinstance(out, tuple) else out
            return out.to(out_dtype)

        q_is_packed = q.ndim == 3
        if q_is_packed:
            assert q_lens is not None
            b = len(q_lens)
            lq = int(q_lens.cpu().max())
            qh = to_half(q)
        else:
            b, lq = q.size(0), q.size(1)
            if q_lens is None:
                qh = to_half(q.flatten(0, 1))
                q_lens = torch.full((b,), lq, dtype=torch.int32, device=q.device)
            else:
                qh = to_half(torch.cat([u[:n] for u, n in zip(q, q_lens)]))

        if k.ndim == 3:
            assert k_lens is not None
            lk = int(k_lens.cpu().max())
            kh, vh = to_half(k), to_half(v)
        else:
            lk = k.size(1)
            if k_lens is None:
                kh, vh = to_half(k.flatten(0, 1)), to_half(v.flatten(0, 1))
                k_lens = torch.full((b,), lk, dtype=torch.int32, device=k.device)
            else:
                kh = to_half(torch.cat([u[:n] for u, n in zip(k, k_lens)]))
                vh = to_half(torch.cat([u[:n] for u, n in zip(v, k_lens)]))

        qh, kh = qh.to(vh.dtype), kh.to(vh.dtype)
        if q_scale is not None:
            qh = qh * q_scale

        cu_q = torch.cat([q_lens.new_zeros([1]), q_lens]).cumsum(0, dtype=torch.int32).to(qh.device, non_blocking=True)
        cu_k = torch.cat([k_lens.new_zeros([1]), k_lens]).cumsum(0, dtype=torch.int32).to(qh.device, non_blocking=True)

        if backend == 4:
            out = _fa4_varlen_func(
                q=qh, k=kh, v=vh, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
                seqused_q=None, seqused_k=None, max_seqlen_q=lq, max_seqlen_k=lk,
                softmax_scale=softmax_scale, causal=causal, deterministic=deterministic,
                window_size=(None, None) if window_size == (-1, -1) else window_size,
                num_splits=1, return_lse=False,
            )
        elif backend == 3:
            out = _fa3_varlen_func(
                q=qh, k=kh, v=vh, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
                seqused_q=None, seqused_k=None, max_seqlen_q=lq, max_seqlen_k=lk,
                softmax_scale=softmax_scale, causal=causal, deterministic=deterministic,
            )
        else:
            out = _fa2_varlen_func(
                q=qh, k=kh, v=vh, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
                max_seqlen_q=lq, max_seqlen_k=lk, dropout_p=dropout_p,
                softmax_scale=softmax_scale, causal=causal,
                window_size=window_size, deterministic=deterministic,
            )
        out = out[0] if isinstance(out, tuple) else out
        if q_is_packed:
            return out.to(out_dtype)
        return out.unflatten(0, (b, lq)).to(out_dtype)


def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_lens: torch.Tensor | None = None,
    k_lens: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    q_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    deterministic: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    version: int | None = None,
) -> torch.Tensor:
    return FlashAttention()(
        q, k, v,
        q_lens=q_lens, k_lens=k_lens, dropout_p=dropout_p,
        softmax_scale=softmax_scale, q_scale=q_scale, causal=causal,
        window_size=window_size, deterministic=deterministic, dtype=dtype, version=version,
    )
