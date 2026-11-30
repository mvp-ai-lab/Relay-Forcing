# SPDX-License-Identifier: Apache-2.0
"""Latent-causal LTX-2.5 grouped video decoder, crop dataset, and training loop."""

from __future__ import annotations

import functools
import hashlib
import json
import random
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import MethodType
from typing import Any

import torch
from einops import rearrange
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from common import dist
from common.checkpoint import TrainState, load_sharded_safetensors, save_sharded_safetensors
from common.ema import EMA
from common.fsdp import shard_fsdp2
from common.optim import build_adamw, build_cosine_scheduler, clip_and_step
from common.rng import Rng
from common.train import autocast, cli, should_stop, start_run
from models.ltx.loading import device_dtype
from models.ltx.vae import LTXVideoDecoder, LTXVideoEncoder, diffusion_decoder
from .train_ltx_offline_dit import LTXVideoTemporalLayout


class DecoderCropDataset:
    """Paired whole-group LTX latents and RGB clips for training LTXCausalGroupedVideoDecoder.

    Reads a JSONL manifest whose rows contain ``latents_path`` ([128, 5*G, H, W]) and
    ``video_path`` (MP4/PT of 33*G RGB frames). Holds out ``hash(video_path) % held_out_modulus == 0``.
    """

    SPATIAL_STRIDE = 32
    GROUP_LATENTS = 5
    GROUP_FRAMES = 33

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        groups: int,
        crop_height: int,
        crop_width: int,
        held_out_modulus: int = 64,
        split: str = "train",
    ) -> None:
        if groups < 1 or crop_height % self.SPATIAL_STRIDE != 0 or crop_width % self.SPATIAL_STRIDE != 0:
            raise ValueError("DecoderCropDataset requires positive groups and 32-pixel aligned crop sizes")
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        self.root = self.manifest_path.parent
        self.groups = int(groups)
        self.cell_h = crop_height // self.SPATIAL_STRIDE
        self.cell_w = crop_width // self.SPATIAL_STRIDE
        self.rows: list[dict[str, Any]] = []
        with self.manifest_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                vid_id = str(row["video_path"])
                digest = int(hashlib.sha256(vid_id.encode("utf-8")).hexdigest(), 16)
                held = (digest % held_out_modulus) == 0
                if (split == "val" and held) or (split == "train" and not held):
                    self.rows.append(row)
        if not self.rows:
            raise ValueError(f"No {split} rows in {self.manifest_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def load_crop(self, index: int, rng: random.Random) -> dict[str, Any]:
        row = self.rows[index]
        latents = torch.load((self.root / row["latents_path"]).resolve(), map_location="cpu", weights_only=True)
        vid_path = (self.root / row["video_path"]).resolve()
        if vid_path.suffix == ".pt":
            frames = torch.load(vid_path, map_location="cpu", weights_only=True)
        else:
            from decord import VideoReader

            vr = VideoReader(str(vid_path))
            frames = torch.from_numpy(vr.get_batch(range(len(vr))).asnumpy()).permute(3, 0, 1, 2)

        total_groups = latents.shape[1] // self.GROUP_LATENTS
        g0 = rng.randrange(total_groups - self.groups + 1)
        top = rng.randrange(latents.shape[2] - self.cell_h + 1)
        left = rng.randrange(latents.shape[3] - self.cell_w + 1)

        lat_crop = latents[
            :,
            g0 * self.GROUP_LATENTS : (g0 + self.groups) * self.GROUP_LATENTS,
            top : top + self.cell_h,
            left : left + self.cell_w,
        ].contiguous()
        rgb_crop = frames[
            :,
            g0 * self.GROUP_FRAMES : (g0 + self.groups) * self.GROUP_FRAMES,
            top * self.SPATIAL_STRIDE : (top + self.cell_h) * self.SPATIAL_STRIDE,
            left * self.SPATIAL_STRIDE : (left + self.cell_w) * self.SPATIAL_STRIDE,
        ].contiguous()
        return {
            "key": row.get("key", str(index)),
            "latents": lat_crop,
            "pixels": rgb_crop,
            "first_group": g0,
            "top": top,
            "left": left,
        }


def latent_segments(offset: int, count: int, group_latents: int, scale: int) -> list[tuple[int, int]]:
    """First and last frame of each latent among ``[offset, offset+count)`` at ``scale`` frames per latent.

    A group's first latent covers one frame at every temporal scale, every later latent ``scale`` frames.
    """
    segments, start = [], 0
    for latent in range(offset, offset + count):
        length = scale if latent % group_latents else 1
        segments.append((start, start + length - 1))
        start += length
    return segments


def drop_group_duplicates(x: torch.Tensor, starts: list[int], dim: int) -> torch.Tensor:
    """Drop the duplicate leading frame a temporal x2 upsample gives each group-start input frame."""
    if not starts:
        return x
    pieces, begin = [], 0
    for start in starts:
        pieces.append(x.narrow(dim, begin, 2 * start - begin))
        begin = 2 * start + 1
    pieces.append(x.narrow(dim, begin, x.shape[dim] - begin))
    return torch.cat(pieces, dim=dim)


@dataclass
class _Chunk:
    """The latents of the current decoder call, and whether modules cache context for the next call."""

    group_latents: int
    offset: int = 0
    count: int = 0
    cache: dict | None = None

    def segments(self, scale: int) -> list[tuple[int, int]]:
        return latent_segments(self.offset, self.count, self.group_latents, scale)

    def group_starts(self, scale: int) -> list[int]:
        return [
            first
            for latent, (first, _) in enumerate(self.segments(scale), start=self.offset)
            if latent % self.group_latents == 0
        ]

    def positions(self, scale: int, device: torch.device) -> torch.Tensor:
        """Float time positions of the chunk's frames at ``scale`` within the whole sequence."""
        groups, rest = divmod(self.offset, self.group_latents)
        first = groups * (1 + (self.group_latents - 1) * scale) + (1 + (rest - 1) * scale if rest else 0)
        return torch.arange(first, first + self.segments(scale)[-1][1] + 1, dtype=torch.float32, device=device)


_chunk = ContextVar("ltx_decoder_chunk")


def _group_pixel_shuffle_forward(self, x: torch.Tensor, drop_leading_frame: bool = True) -> torch.Tensor:
    """Channels-last linear pixel shuffle that drops the duplicate leading frame of every group start."""
    p1, p2, p3 = self.stride
    x = rearrange(self.proj(x), "b t h w (c p1 p2 p3) -> b (t p1) (h p2) (w p3) c", p1=p1, p2=p2, p3=p3)
    return drop_group_duplicates(x, _chunk.get().group_starts(self.time_scale), dim=1)


def _na3d(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kernel_size: tuple[int, int, int]) -> torch.Tensor:
    """Native neighborhood attention of ``(B,T,H,W,NH,HD)`` inputs whose queries are already scaled.

    This is the differentiable eager reference of ltx-core.
    """
    from ltx_core.model.video_vae.transformer.fallback_na import eager

    return eager.na3d(q, k, v, kernel_size=list(kernel_size), is_causal=None, scale=1.0)


def _latent_causal_attention(
    attn: torch.nn.Module, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, segments: list[tuple[int, int]]
) -> torch.Tensor:
    """Neighborhood attention ``(B,T,H,W,C)`` of the frames of ``segments``, each window ending by its latent's last
    frame.

    Native attention over the frames up to a latent's last one, starting early
    enough for every window of its frames, gives exactly those windows. Latents
    sharing that geometry run as one batch.
    """
    size = attn.kernel_size[0]
    layouts: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for index, (first, last) in enumerate(segments):
        start = max(0, min(first - size // 2, last + 1 - size))
        layouts.setdefault((last + 1 - start, first - start), []).append((index, start))
    batch = q.shape[0]
    outputs: list[torch.Tensor | None] = [None] * len(segments)
    for (length, skip), members in layouts.items():

        def windows(value):
            return torch.cat([value[:, start : start + length] for _, start in members]).to(v.dtype).contiguous()

        out = _na3d(windows(q), windows(k), windows(v), attn.kernel_size)[:, skip:]
        for position, (index, _) in enumerate(members):
            outputs[index] = out[position * batch : (position + 1) * batch]
    out = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)
    return out.reshape(*out.shape[:4], attn.dim)


def time_windows(segments: list[tuple[int, int]], kernel: int) -> tuple[tuple[int, int], ...]:
    """Key-frame range ``[start, stop)`` of every frame of ``segments``.

    It is the window native attention gives the frame over the frames up to its
    latent's last frame, as in ``_latent_causal_attention``.
    """
    windows = []
    for first, last in segments:
        start = max(0, min(first - kernel // 2, last + 1 - kernel))
        length = last + 1 - start
        size = min(kernel, length)
        for frame in range(first, last + 1):
            begin = start + min(max(frame - start - size // 2, 0), length - size)
            windows.append((begin, begin + size))
    return tuple(windows)


@functools.lru_cache(maxsize=256)
def _device_windows(windows: tuple[tuple[int, int], ...], device: torch.device) -> torch.Tensor:
    return torch.tensor(windows, dtype=torch.int32, device=device)


def _windowed_attention(
    block: torch.nn.Module, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, chunk: _Chunk
) -> torch.Tensor:
    """Latent-causal attention ``(B,T,H,W,C)`` of the chunk's frames over the keys and values of the cached frames
    followed by the chunk's frames.

    ``q`` and ``k`` carry RoPE at the frames' positions in the whole sequence.
    The block caches keys and values of its last ``kernel_t - 1`` frames, so
    earlier frames are never projected again. Inference on CUDA runs the Triton
    kernel with per-frame time windows. Otherwise the eager reference attends
    with zero queries for the cached frames and discards their outputs.
    """
    past = k.shape[1] - q.shape[1]
    attn = block.attn
    # RMSNorm under autocast can leave queries and keys in float32 while values stay in the compute dtype.
    q, k = q.to(v.dtype), k.to(v.dtype)
    if chunk.cache is not None:
        keep = max(0, k.shape[1] - attn.kernel_size[0] + 1)
        chunk.cache[block] = (k[:, keep:], v[:, keep:])
    segments = [(past + first, past + last) for first, last in chunk.segments(block.time_scale)]
    if (
        q.is_cuda
        and triton is not None
        and not (torch.is_grad_enabled() and any(value.requires_grad for value in (q, k, v)))
    ):
        windows = _device_windows(time_windows(segments, attn.kernel_size[0]), q.device)
        out = windowed_na3d(q, k, v, windows, attn.kernel_size[1:])
        return out.reshape(*out.shape[:4], attn.dim)
    if past:
        q = torch.cat((q.new_zeros(q.shape[0], past, *q.shape[2:]), q), dim=1)
    return _latent_causal_attention(attn, q, k, v, segments)


def _with_past(
    past: tuple[torch.Tensor, torch.Tensor] | None, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keys and values of the cached frames followed by the chunk's frames."""
    if past is None:
        return k, v
    return torch.cat((past[0], k), dim=1), torch.cat((past[1], v), dim=1)


def _det_attention_inputs(
    block: torch.nn.Module, x: torch.Tensor, positions: torch.Tensor, past: tuple[torch.Tensor, torch.Tensor] | None
):
    """Normed Q/K/V of a deterministic block, with full-volume absolute RoPE at time ``positions``.

    Keys and values follow the cached ``past`` ones. RoPE runs the body of
    ltx-core's opaque RoPE op, so autograd and compilation see through it.
    """
    from ltx_core.model.video_vae.transformer.det_attn_rope import (
        _apply_opaque_tiled_rope,
        _det_project_qkv,
        _rope_config,
    )

    attn = block.attn
    q, k, v = _det_project_qkv(attn, block.norm1(x))
    inv_freqs, num_tiles, compute_dtype = _rope_config(attn, x)

    def rope(value):
        return _apply_opaque_tiled_rope(
            value, attn.rope_dim_split, inv_freqs, num_tiles=num_tiles, compute_dtype=compute_dtype, t_pos=positions
        )

    return rope(q), *_with_past(past, rope(k), v)


def _swiglu(mlp: torch.nn.Module, y: torch.Tensor) -> torch.Tensor:
    """The native SwiGLU MLP with the gate and up projections in one GEMM."""
    gate, up = F.linear(y, torch.cat((mlp.w_gate.weight, mlp.w_up.weight))).chunk(2, dim=-1)
    return F.linear(F.silu(gate) * up, mlp.w_down.weight)


def _det_block_output(block: torch.nn.Module, x: torch.Tensor, attention: torch.Tensor) -> torch.Tensor:
    x = x + block.attn.proj(attention)
    return x + _swiglu(block.mlp, block.norm2(x))


def _diffusion_attention_inputs(
    block: torch.nn.Module,
    context: torch.Tensor,
    x: torch.Tensor,
    modulation: tuple[torch.Tensor, ...],
    positions: torch.Tensor,
    past: tuple[torch.Tensor, torch.Tensor] | None,
):
    """``x`` with the projected context, and its modulated, normed Q/K/V with nested RoPE at time ``positions``.

    Keys and values follow the cached ``past`` ones.
    """
    from ltx_core.model.video_vae.transformer.combined.attn import _apply_nested_full_volume_rope
    from ltx_core.model.video_vae.transformer.det_attn_rope import _det_project_qkv, _rope_config

    attn = block.attn
    scale_msa, shift_msa, _, _ = block._modulation(modulation)
    x = x + F.linear(context, block.context_proj.weight, block.context_proj.bias)
    q, k, v = _det_project_qkv(attn, block.norm1(x) * (1.0 + scale_msa) + shift_msa)
    inv_freqs, num_tiles, compute_dtype = _rope_config(attn, x)

    def rope(value):
        return _apply_nested_full_volume_rope(
            value, attn.rope_dim_split, inv_freqs, num_tiles=num_tiles, compute_dtype=compute_dtype, t_pos=positions
        )

    return x, rope(q), *_with_past(past, rope(k), v)


def _diffusion_block_output(
    block: torch.nn.Module, x: torch.Tensor, attention: torch.Tensor, modulation: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    _, _, scale_mlp, shift_mlp = block._modulation(modulation)
    x = x + block.attn.proj(attention)
    return x + _swiglu(block.mlp, block.norm2(x) * (1.0 + scale_mlp) + shift_mlp)


try:
    import triton
except ModuleNotFoundError:
    triton = None

if triton is not None:
    import triton.language as tl

    _NEG = tl.constexpr(-3.0e38)
    _LOG2E = tl.constexpr(1.4426950408889634)

    def _configs():
        # Frames that share their time window let smaller spatial tiles, whose rectangles waste less, fill the MMA.
        configs = []
        for bt, bh, bw in ((1, 8, 8), (2, 4, 8), (2, 8, 4), (4, 4, 4), (8, 2, 4), (8, 2, 2), (8, 1, 4), (4, 2, 4)):
            for block_n in (16, 32, 64):
                for warps, stages in ((2, 3), (4, 2), (4, 3)):
                    configs.append(
                        triton.Config(dict(BT=bt, BH=bh, BW=bw, BLOCK_N=block_n), num_warps=warps, num_stages=stages)
                    )
        return configs

    @triton.autotune(configs=_configs(), key=["T", "H", "W", "KH", "KW", "D"])
    @triton.jit
    def _windowed_na3d_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        out_ptr,
        windows_ptr,
        sq_b,
        sq_t,
        sq_h,
        sq_w,
        sq_n,
        sk_b,
        sk_t,
        sk_h,
        sk_w,
        sk_n,
        so_b,
        so_t,
        so_h,
        so_w,
        so_n,
        T,
        H,
        W,
        heads,
        KH: tl.constexpr,
        KW: tl.constexpr,
        D: tl.constexpr,
        PRECISION: tl.constexpr,
        BT: tl.constexpr,
        BH: tl.constexpr,
        BW: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        tile = tl.program_id(0)
        frame_block = tl.program_id(1)
        batch_head = tl.program_id(2)
        batch, head = batch_head // heads, batch_head % heads
        tiles_w = tl.cdiv(W, BW)
        tile_h, tile_w = tile // tiles_w, tile % tiles_w

        query = tl.arange(0, BT * BH * BW)
        frames = frame_block * BT + query // (BH * BW)
        rows = tile_h * BH + query % (BH * BW) // BW
        cols = tile_w * BW + query % BW
        valid = (frames < T) & (rows < H) & (cols < W)
        frames, rows, cols = tl.minimum(frames, T - 1), tl.minimum(rows, H - 1), tl.minimum(cols, W - 1)
        # Window starts of the queries, and of the tile's first query: the rectangle covering all windows.
        row_start = tl.minimum(tl.maximum(rows - KH // 2, 0), H - KH)
        col_start = tl.minimum(tl.maximum(cols - KW // 2, 0), W - KW)
        rect_row = tl.minimum(tl.maximum(tile_h * BH - KH // 2, 0), H - KH)
        rect_col = tl.minimum(tl.maximum(tile_w * BW - KW // 2, 0), W - KW)
        RW: tl.constexpr = BW + KW - 1
        RECT: tl.constexpr = (BH + KH - 1) * RW
        BLOCKS: tl.constexpr = (RECT + BLOCK_N - 1) // BLOCK_N

        dims = tl.arange(0, D)
        q_base = q_ptr + batch.to(tl.int64) * sq_b + head * sq_n
        q = tl.load(
            q_base + frames[:, None].to(tl.int64) * sq_t + rows[:, None] * sq_h + cols[:, None] * sq_w + dims[None, :]
        )
        time_start = tl.load(windows_ptr + 2 * frames)
        time_stop = tl.load(windows_ptr + 2 * frames + 1)
        first_frame = tl.min(time_start, 0)
        steps = (tl.max(time_stop, 0) - first_frame) * BLOCKS

        m = tl.full((BT * BH * BW,), _NEG, dtype=tl.float32)
        total = tl.zeros((BT * BH * BW,), dtype=tl.float32)
        acc = tl.zeros((BT * BH * BW, D), dtype=tl.float32)
        kv_base = batch.to(tl.int64) * sk_b + head * sk_n
        for step in range(0, steps):
            key_frame = first_frame + step // BLOCKS
            index = step % BLOCKS * BLOCK_N + tl.arange(0, BLOCK_N)
            key_rows = rect_row + index // RW
            key_cols = rect_col + index % RW
            present = (index < RECT) & (key_rows < H) & (key_cols < W)
            offsets = (
                kv_base
                + key_frame.to(tl.int64) * sk_t
                + tl.minimum(key_rows, H - 1)[:, None] * sk_h
                + tl.minimum(key_cols, W - 1)[:, None] * sk_w
                + dims[None, :]
            )
            k = tl.load(k_ptr + offsets)
            scores = tl.dot(q, tl.trans(k), input_precision=PRECISION) * _LOG2E
            seen = (
                ((key_rows[None, :] - row_start[:, None]).to(tl.uint32) < KH)
                & ((key_cols[None, :] - col_start[:, None]).to(tl.uint32) < KW)
                & present[None, :]
                & ((key_frame >= time_start) & (key_frame < time_stop))[:, None]
            )
            scores = tl.where(seen, scores, _NEG)
            m_next = tl.maximum(m, tl.max(scores, 1))
            decay = tl.exp2(m - m_next)
            p = tl.exp2(scores - m_next[:, None])
            total = total * decay + tl.sum(p, 1)
            v = tl.load(v_ptr + offsets)
            acc = acc * decay[:, None] + tl.dot(p.to(v.dtype), v, input_precision=PRECISION)
            m = m_next
        out = acc / total[:, None]
        out_base = out_ptr + batch.to(tl.int64) * so_b + head * so_n
        tl.store(
            out_base
            + frames[:, None].to(tl.int64) * so_t
            + rows[:, None] * so_h
            + cols[:, None] * so_w
            + dims[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=valid[:, None],
        )

    def windowed_na3d(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, windows: torch.Tensor, kernel_size: tuple[int, int]
    ) -> torch.Tensor:
        """Attention of ``q`` ``(B,T,H,W,NH,HD)``, scaled, over ``k``/``v`` ``(B,S,H,W,NH,HD)``.

        ``windows`` is an int32 ``(T, 2)`` CUDA tensor of key-frame ranges ``[start, stop)``
        and ``kernel_size`` the odd spatial window ``(KH, KW)``. As in NATTEN, a window
        no smaller than an axis covers the whole axis. Float32 inputs multiply in full
        precision rather than TF32.
        """
        batch, frames, height, width, heads, dim = q.shape
        if k.shape != v.shape or k.shape[0] != batch or k.shape[2:] != q.shape[2:]:
            raise ValueError("keys and values must share the queries' batch, space and heads")
        if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride() != k.stride():
            raise ValueError("windowed_na3d needs channel-contiguous inputs, values laid out like keys")
        kernel_h, kernel_w = min(kernel_size[0], height), min(kernel_size[1], width)
        out = torch.empty_like(q)

        def grid(meta):
            tiles = triton.cdiv(height, meta["BH"]) * triton.cdiv(width, meta["BW"])
            return tiles, triton.cdiv(frames, meta["BT"]), batch * heads

        _windowed_na3d_kernel[grid](
            q,
            k,
            v,
            out,
            windows,
            *q.stride()[:5],
            *k.stride()[:5],
            *out.stride()[:5],
            frames,
            height,
            width,
            heads,
            KH=kernel_h,
            KW=kernel_w,
            D=dim,
            PRECISION="ieee" if q.dtype == torch.float32 else "tf32",
        )
        return out


def _det_block(block, x, chunk):
    past = chunk.cache.get(block) if chunk.cache is not None else None
    q, k, v = _det_attention_inputs(block, x, chunk.positions(block.time_scale, x.device), past)
    return _det_block_output(block, x, _windowed_attention(block, q, k, v, chunk))


def _diff_block(block, context, x, modulation, chunk):
    past = chunk.cache.get(block) if chunk.cache is not None else None
    positions = chunk.positions(block.time_scale, x.device)
    x, q, k, v = _diffusion_attention_inputs(block, context, x, modulation, positions, past)
    return _diffusion_block_output(block, x, _windowed_attention(block, q, k, v, chunk), modulation)


def _block_forward(block, *args):
    args = (block, *args, _chunk.get())
    if block.gradient_checkpointing and torch.is_grad_enabled():
        return checkpoint(block.causal_forward, *args, use_reentrant=False)
    return block.causal_forward(*args)


class LTXCausalGroupedVideoDecoder(torch.nn.Module):
    def __init__(
        self,
        checkpoint_path=None,
        dtype="bfloat16",
        group_frames=33,
        chunk_latents=None,
        weights_path=None,
        tiled=False,
        *,
        decoder=None,
    ):
        super().__init__()
        if tiled:
            raise ValueError("Causal decoding requires a complete spatial grid")
        if decoder is None:
            if checkpoint_path is None:
                decoder = diffusion_decoder().to(dtype=getattr(torch, dtype))
            else:
                decoder = LTXVideoDecoder(checkpoint_path, dtype, tiled=False).decoder
        self.decoder = decoder
        self.temporal_layout = LTXVideoTemporalLayout(group_frames=group_frames)
        self.chunk_latents = self.temporal_layout.group_latents if chunk_latents is None else chunk_latents
        if self.chunk_latents < 1:
            raise ValueError("chunk_latents must be positive")
        self._install_attention()
        if weights_path is not None:
            path = Path(weights_path)
            if path.name == "model.safetensors.index.json":
                path = path.parent
            load_sharded_safetensors(self, path, dtype=getattr(torch, dtype), strict=True)

    @staticmethod
    def _bind_block(block, implementation, scale):
        block.time_scale = scale
        block.gradient_checkpointing = False
        block.causal_forward = implementation
        block.forward = MethodType(_block_forward, block)

    def _install_attention(self) -> None:
        from ltx_core.model.video_vae.transformer.apply import apply_diffvae_config
        from ltx_core.model.video_vae.transformer.config import DiffVAEBlockKind, DiffVAEConfig, NAttentionKind

        decoder = self.decoder
        if decoder.model_output_type != "x0" or decoder.default_inference_timesteps.numel() != 1:
            raise ValueError("causal diffusion decoding supports the single-step x0 decoder")
        apply_diffvae_config(
            decoder,
            DiffVAEConfig(
                block=DiffVAEBlockKind.COMBINED,
                w_chunks=1,
                natten_backend=None,
                attention=NAttentionKind.TRITON,
                compile_blocks=False,
                compile_det_stages=False,
            ),
        )
        if decoder.deferred_stage4_upsample:
            raise ValueError("causal diffusion decoding needs the combined stage-4 path")
        # The keyframe-stream tag feeds only keyframe decoding, which never runs here. As a buffer it keeps its
        # state-dict key and stays out of the optimizer, whose checkpoints hold no state for a gradient-free parameter.
        tag = decoder.type_emb.detach()
        del decoder.type_emb
        decoder.register_buffer("type_emb", tag)
        scale = 1
        for blocks, upsample in zip(decoder.det_stages, decoder.upsamples, strict=True):
            for block in blocks:
                self._bind_block(block, _det_block, scale)
            if upsample.stride[0] == 2:
                upsample.time_scale = scale
                upsample.forward = MethodType(_group_pixel_shuffle_forward, upsample)
                scale *= 2
        if scale != self.temporal_layout.stride:
            raise ValueError("decoder temporal upsampling does not match the codec stride")
        for block in decoder.diff_blocks:
            self._bind_block(block, _diff_block, scale)

    def set_gradient_checkpointing(self, enabled=True):
        for module in self.decoder.modules():
            if hasattr(module, "causal_forward"):
                module.gradient_checkpointing = enabled

    def _decode(self, latents, chunk, generator):
        token = _chunk.set(chunk)
        try:
            device, dtype = device_dtype(self.decoder)
            return self._decode_chunk(latents.to(device=device, dtype=dtype), chunk, generator)
        finally:
            _chunk.reset(token)

    def _decode_chunk(self, latents, chunk, generator):
        decoder = self.decoder
        context = decoder.forward_stage_4(decoder.forward_stages_1_to_3(latents), pad_trailing=False)
        batch, frames, height, width, _ = context.shape
        shape = (batch, decoder.out_channels, height * decoder.patch_size, width * decoder.patch_size)
        device = generator.device if generator is not None else context.device
        noise = torch.cat(
            [
                torch.randn(
                    (*shape[:2], last + 1 - first, *shape[2:]), generator=generator, dtype=context.dtype, device=device
                )
                for first, last in chunk.segments(self.temporal_layout.stride)
            ],
            dim=2,
        )
        if noise.shape[2] != frames:
            raise ValueError("stage-5 context does not cover the latents' frames")
        x = decoder._x_for_diff_step(noise.to(context.device))
        timestep = decoder.default_inference_timesteps.to(context.device).expand(batch)
        modulation = decoder.shared_adaln(
            decoder.t_embedder(decoder.timestep_scale_multiplier * timestep, hidden_dtype=x.dtype)
        )
        for block in decoder.diff_blocks:
            x = block(context, x, modulation)
        return decoder._pixels_from_stage5(x)

    def open_decoder(self, generator=None):
        return _DecoderStream(self, generator)

    def decode_stream(self, chunks, generator=None):
        stream = self.open_decoder(generator)
        for latents in chunks:
            yield stream.decode(latents)

    def forward(self, latents, generator=None):
        self.temporal_layout.pixel_frames(latents.size(2))
        if torch.is_grad_enabled():
            chunk = _Chunk(self.temporal_layout.group_latents, 0, latents.size(2))
            return self._decode(latents, chunk, generator)
        return torch.cat(list(self.decode_stream(latents.split(self.chunk_latents, 2), generator)), dim=2)


class _DecoderStream:
    def __init__(self, model, generator):
        self.model = model
        self.generator = generator
        self.offset = 0
        self.cache = {}

    @torch.no_grad()
    def decode(self, latents):
        chunk = _Chunk(self.model.temporal_layout.group_latents, self.offset, latents.size(2), self.cache.copy())
        rgb = self.model._decode(latents, chunk, self.generator).float().clamp(-1, 1)
        self.offset += chunk.count
        self.cache = chunk.cache
        return rgb

    def push(self, latents):
        rgb = self.decode(latents)
        return rgb.add(1).mul(127.5).round().to(torch.uint8).permute(0, 2, 3, 4, 1).contiguous()


FIELD_SHAPE = (3, 5)
FINE_SHAPE = (17, 30)
# Appearance parameters: both displacement fields (x and y pixels), colour log gains and biases, and the log gain of
# the detail above a DETAIL_BLUR box blur.
SIZES = (2 * FIELD_SHAPE[0] * FIELD_SHAPE[1], 2 * FINE_SHAPE[0] * FINE_SHAPE[1], 6, 1)
DETAIL_BLUR = 5


def draw_jumps(
    groups: int,
    probability: float,
    max_shift: float,
    colour: float,
    generator: torch.Generator,
    fine_shift: float = 0.0,
    detail: float = 0.0,
) -> torch.Tensor:
    """Per-group appearance parameters ``[G,sum(SIZES)]``.

    The first group keeps the original appearance. Every later group jumps with
    ``probability`` to a smooth field of uniform random amplitude up to
    ``max_shift`` pixels, a colour change of scale ``colour``, a texture-scale
    field of uniform random amplitude up to ``fine_shift`` pixels and a detail
    log gain of scale ``detail``, otherwise it keeps the previous group's
    appearance. A zero ``fine_shift`` or ``detail`` draws nothing, so the other
    draws do not depend on them.
    """
    appearances = torch.zeros(groups, sum(SIZES))
    for group in range(1, groups):
        if torch.rand((), generator=generator) < probability:
            amplitude = torch.rand((), generator=generator) * max_shift
            field = torch.randn(SIZES[0], generator=generator) * amplitude
            colours = torch.randn(6, generator=generator) * colour
            fine = torch.zeros(SIZES[1])
            if fine_shift:
                amplitude = torch.rand((), generator=generator) * fine_shift
                fine = torch.randn(SIZES[1], generator=generator) * amplitude
            gain = torch.randn(1, generator=generator) * detail if detail else torch.zeros(1)
            appearances[group] = torch.cat([field, fine, colours, gain])
        else:
            appearances[group] = appearances[group - 1]
    return appearances


def appear(frames: torch.Tensor, appearances: torch.Tensor) -> torch.Tensor:
    """``[T,3,H,W]`` frames in ``[-1,1]`` in per-frame appearances ``[T,sum(SIZES)]``."""
    count, _, height, width = frames.shape
    field, fine, colours, gain = appearances.to(frames).split(SIZES, dim=1)
    flow = F.interpolate(field.view(count, 2, *FIELD_SHAPE), size=(height, width), mode="bicubic", align_corners=True)
    if fine.any():
        flow = flow + F.interpolate(
            fine.view(count, 2, *FINE_SHAPE), size=(height, width), mode="bicubic", align_corners=True
        )
    ys = torch.linspace(-1 + 1 / height, 1 - 1 / height, height, device=frames.device, dtype=frames.dtype)
    xs = torch.linspace(-1 + 1 / width, 1 - 1 / width, width, device=frames.device, dtype=frames.dtype)
    grid = torch.stack(torch.meshgrid(ys, xs, indexing="ij")[::-1], dim=-1)
    grid = grid + torch.stack((flow[:, 0] * 2 / width, flow[:, 1] * 2 / height), dim=-1)
    moved = F.grid_sample(frames, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    if gain.any():
        blur = F.avg_pool2d(moved, DETAIL_BLUR, stride=1, padding=DETAIL_BLUR // 2, count_include_pad=False)
        moved = blur + (moved - blur) * gain.exp().view(count, 1, 1, 1)
    colours = colours.view(count, 6, 1, 1)
    return (moved * colours[:, :3].exp() + colours[:, 3:]).clamp(-1, 1)


def fade(frames: int, ramp: int) -> torch.Tensor:
    """Smoothstep weight ``[frames]`` of a group's new appearance, 0 at its first frame and 1 from frame ``ramp``."""
    position = (torch.arange(frames, dtype=torch.float32) / ramp).clamp(max=1)
    return position * position * (3 - 2 * position)


class SeamJumps:
    """Re-encode jumping groups of full-frame clips and build their faded targets on the training device."""

    def __init__(
        self,
        encoder_checkpoint: str,
        probability: float = 0.5,
        max_shift: float = 16.0,
        colour: float = 0.03,
        ramp_frames: int = 8,
        group_frames: int = 33,
        fine_shift: float = 0.0,
        detail: float = 0.0,
    ) -> None:
        self.encoder_checkpoint = encoder_checkpoint
        self.probability, self.max_shift, self.colour = float(probability), float(max_shift), float(colour)
        self.fine_shift, self.detail = float(fine_shift), float(detail)
        self.ramp, self.group_frames = int(ramp_frames), int(group_frames)
        self.encoder = None

    def _encode(self, frames: torch.Tensor) -> torch.Tensor:
        if self.encoder is None:
            self.encoder = LTXVideoEncoder(self.encoder_checkpoint).to(frames.device).eval().requires_grad_(False)
        with torch.no_grad():
            return self.encoder(frames.transpose(0, 1)[None])[0]

    def __call__(
        self, latents: torch.Tensor, frames: torch.Tensor, top: int, left: int, seed: int
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Latents ``[128,L,h,w]`` of a crop at latent cell ``(top, left)`` of uint8 full frames ``[3,F,H,W]``.

        Returns the crop's latents with every jumping group re-encoded, its
        ``[3,F,32h,32w]`` target in ``[-1,1]`` and the number of jumps.
        """
        groups = frames.shape[1] // self.group_frames
        group_latents = latents.shape[1] // groups
        height, width = latents.shape[2] * 32, latents.shape[3] * 32
        appearances = draw_jumps(
            groups,
            self.probability,
            self.max_shift,
            self.colour,
            torch.Generator().manual_seed(seed),
            self.fine_shift,
            self.detail,
        )
        weight = fade(self.group_frames, self.ramp).view(-1, 1)
        latents, targets, jumps = latents.clone(), [], 0
        for group in range(groups):
            span = slice(group * self.group_frames, (group + 1) * self.group_frames)
            full = frames[:, span].transpose(0, 1).float().div(127.5).sub(1)
            if appearances[group].any():
                new = appear(full, appearances[group].expand(len(full), -1))
                encoded = self._encode(new)[:, :, top : top + latents.shape[2], left : left + latents.shape[3]]
                latents[:, group * group_latents : (group + 1) * group_latents] = encoded.to(latents)
            previous = max(group - 1, 0)
            jumped = not torch.equal(appearances[group], appearances[previous])
            jumps += jumped
            mix = weight if jumped else torch.ones_like(weight)
            frame_appearances = appearances[previous] + (appearances[group] - appearances[previous]) * mix
            if frame_appearances.any():
                full = appear(full, frame_appearances)
            targets.append(full[:, :, top * 32 : top * 32 + height, left * 32 : left * 32 + width].transpose(0, 1))
        return latents, torch.cat(targets, dim=1), jumps


CHANGE_WINDOW = 17
CHANGE_FLOOR = 0.5 / 255


def frames_of(video: torch.Tensor) -> torch.Tensor:
    """``[B,3,F,H,W]`` video as ``[B*F,3,H,W]`` frames."""
    return video.transpose(1, 2).flatten(0, 1)


def boundary_masks(frames: int, group_frames: int, width: int) -> dict[str, torch.Tensor]:
    """Frame regions: ``width`` frames before and after each internal group boundary, and the rest."""
    index = torch.arange(frames)
    phase, group = index % group_frames, index // group_frames
    before = (group < frames // group_frames - 1) & (phase >= group_frames - width)
    after = (group > 0) & (phase < width)
    return dict(
        all=torch.ones(frames, dtype=torch.bool),
        before=before,
        after=after,
        boundary=before | after,
        interior=~(before | after),
    )


def latent_transitions(frames: int, group_frames: int, stride: int = LTXVideoTemporalLayout.stride) -> torch.Tensor:
    """Transitions ``[frames-1]`` into the last frame of each latent inside a group and into the next latent's first.

    A latent-causal decoder decodes a latent's last frames without the next
    latent, tends to hold them, and then jumps into the next latent's first frame.
    """
    phase = torch.arange(1, frames) % group_frames
    return (phase > 1) & ((phase % stride == 0) | (phase % stride == 1))


def transition_change(video: torch.Tensor, scales: tuple[int, ...] = (2, 4, 8)) -> torch.Tensor:
    """Per-transition ``[B,F-1,1+S]`` mean absolute change of a ``[B,3,F,H,W]`` video's 4x4 block means and of
    its detail above s x s block means."""
    change = video.diff(dim=2)
    bands = [F.avg_pool3d(change, (1, 4, 4))]
    bands += [
        change - F.interpolate(F.avg_pool3d(change, (1, scale, scale)), scale_factor=(1, scale, scale), mode="nearest")
        for scale in scales
    ]
    return torch.stack([band.abs().mean(dim=(1, 3, 4)) for band in bands], dim=-1)


def profile_deviation(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-step ``[B,T]`` absolute deviation of the log ratio of ``[B,T,S]`` statistics from its local mean.

    A softer frame, a held frame followed by a jump, or a seam pop moves single
    frames or transitions away from the ratio of their neighbours, while a
    uniformly softer decode keeps a constant ratio. The absolute deviation
    pushes a small deviation that every sample shares as hard as a large one.
    """
    ratio = ((prediction + CHANGE_FLOOR).log() - (target + CHANGE_FLOOR).log()).transpose(1, 2)
    local = F.avg_pool1d(ratio, CHANGE_WINDOW, stride=1, padding=CHANGE_WINDOW // 2, count_include_pad=False)
    return (ratio - local).abs().mean(dim=1)


def detail_energy(video: torch.Tensor, scales: tuple[int, ...] = (2, 4, 8)) -> torch.Tensor:
    """Per-frame ``[B*F,S]`` mean absolute detail of a ``[B,3,F,H,W]`` video above its s x s block means."""
    frames = frames_of(video)
    return torch.stack(
        [
            (frames - F.interpolate(F.avg_pool2d(frames, scale), scale_factor=scale, mode="nearest"))
            .abs()
            .mean(dim=(1, 2, 3))
            for scale in scales
        ],
        dim=1,
    )


def ssim(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per-image SSIM of ``[N,3,H,W]`` RGB in ``[0,1]``, 11x11 Gaussian window with sigma 1.5."""
    coords = torch.arange(11, device=x.device, dtype=torch.float32) - 5
    kernel = torch.exp(-coords.square() / 4.5)
    kernel = kernel / kernel.sum()
    window = (kernel[:, None] * kernel[None, :]).expand(x.shape[1], 1, 11, 11)

    def blur(value):
        return F.conv2d(value, window, groups=x.shape[1])

    mean_x, mean_y = blur(x), blur(y)
    var_x, var_y = blur(x * x) - mean_x.square(), blur(y * y) - mean_y.square()
    covariance = blur(x * y) - mean_x * mean_y
    c1, c2 = 0.01**2, 0.03**2
    value = (
        (2 * mean_x * mean_y + c1)
        * (2 * covariance + c2)
        / ((mean_x.square() + mean_y.square() + c1) * (var_x + var_y + c2))
    )
    return value.mean(dim=(1, 2, 3))


def regression_shortfall(
    prediction: torch.Tensor,
    reference: torch.Tensor,
    target: torch.Tensor,
    perceptual: torch.Tensor,
    network: torch.nn.Module,
    counted: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean per-frame relative shortfall of MSE, 1-SSIM and LPIPS behind the reference decode of the same target.

    Each error enters as a log ratio to the reference's, so a frame pays only where it is worse. ``counted``
    selects the ``[F]`` frames of each clip that enter the mean, all of them by default.
    """
    truth = frames_of(target.add(1).div(2))

    def log_errors(video, lpips_values):
        frames = frames_of(video.clamp(-1, 1).add(1).div(2))
        mse = (frames - truth).square().mean(dim=(1, 2, 3))
        return torch.stack([mse, 1 - ssim(frames, truth), lpips_values.flatten()]).clamp_min(1e-6).log()

    with torch.no_grad():
        reference_errors = log_errors(reference, network(frames_of(reference), frames_of(target)))
    shortfall = F.relu(log_errors(prediction, perceptual) - reference_errors).sum(dim=0)
    if counted is not None:
        shortfall = shortfall[counted.repeat(shortfall.numel() // counted.numel())]
    return shortfall.mean()


def seam_jump_losses(
    prediction,
    target,
    perceptual_network,
    *,
    group_frames=33,
    boundary_width=4,
    boundary_weight=1.0,
    latent_weight=1.0,
    reference=None,
    regression_skip=4,
):
    """Differentiable grouped training terms on [B,3,F,H,W] RGB in [-1,1]."""
    prediction = prediction.float()
    batch, frames = target.shape[0], target.shape[2]
    boundary = boundary_masks(frames, group_frames, boundary_width)["boundary"].to(target)
    weight = 1 + (boundary_weight - 1) * boundary
    weight = weight / weight.mean()
    transition = torch.maximum(weight[1:], weight[:-1])
    transition = transition * (1 + (latent_weight - 1) * latent_transitions(frames, group_frames).to(target))
    perceptual_frames = perceptual_network(frames_of(prediction), frames_of(target)).view(batch, frames)
    l1 = ((prediction - target).abs().mean(dim=(0, 1, 3, 4)) * weight).mean()
    perceptual = (perceptual_frames * weight).mean()
    temporal = (
        (prediction.diff(dim=2) - target.diff(dim=2)).abs().mean(dim=(0, 1, 3, 4)) * transition / transition.mean()
    ).mean()
    # Per-frame detail energy at several scales against the target's, which plain regression leaves too low.
    detail, target_detail = detail_energy(prediction), detail_energy(target)
    energy = (detail - target_detail).abs().mean()
    # Per-frame detail and per-transition change against the target's and their neighbours', which a softer or held
    # frame, a jump or a seam pop breaks while the per-pixel terms barely move.
    change = (
        profile_deviation(transition_change(prediction), transition_change(target)) * transition
    ).mean() / transition.mean() + (
        profile_deviation(detail.unflatten(0, (batch, frames)), target_detail.unflatten(0, (batch, frames))) * weight
    ).mean()
    terms = dict(l1=l1, lpips=perceptual, temporal=temporal, energy=energy, change=change)
    if reference is not None:
        counted = ~boundary_masks(frames, group_frames, regression_skip)["after"]
        terms["regression"] = regression_shortfall(
            prediction, reference, target, perceptual_frames, perceptual_network, counted.to(target.device)
        )
    return terms


def _batch(dataset, count: int, rng: Rng, jumps, device):
    samples = []
    for lane in range(count):
        draw = rng.fork(lane).python_random()
        index = draw.randrange(len(dataset))
        crop = dataset.load_crop(index, draw)
        latents = crop["latents"].to(device)
        if jumps is None:
            pixels = crop["pixels"].to(device).float().div_(127.5).sub_(1)
        else:
            video = dataset.root / dataset.rows[index]["video_path"]
            start = crop["first_group"] * dataset.GROUP_FRAMES
            stop = start + dataset.groups * dataset.GROUP_FRAMES
            if video.suffix == ".pt":
                frames = torch.load(video, map_location="cpu", weights_only=True)[:, start:stop]
            else:
                from decord import VideoReader

                rgb = VideoReader(str(video)).get_batch(range(start, stop)).asnumpy()
                frames = torch.from_numpy(rgb).permute(3, 0, 1, 2)
            latents, pixels, _ = jumps(latents, frames.to(device), crop["top"], crop["left"], draw.randrange(2**63))
        samples.append((latents, pixels))
    return tuple(torch.stack(column) for column in zip(*samples))


def _terms(model, reference, perceptual, latents, pixels, cfg: dict[str, Any], rng: Rng):
    pred = model(latents, generator=rng.torch_generator("cpu"))
    baseline = None
    if cfg.get("regression_weight", 3.0):
        with torch.no_grad():
            baseline = torch.cat([reference(group) for group in latents.split(5, dim=2)], dim=2)
    return seam_jump_losses(
        pred,
        pixels,
        perceptual,
        group_frames=cfg.get("group_frames", 33),
        boundary_width=cfg.get("boundary_width", 4),
        boundary_weight=cfg.get("boundary_weight", 2.0),
        latent_weight=cfg.get("latent_weight", 4.0),
        reference=baseline,
        regression_skip=cfg.get("regression_skip", 4),
    )


def run_causal_vae(cfg: dict[str, Any]):
    """Train and validate a decoder with paired spatial crops and held-out videos."""
    import lpips

    directory, logger, accum = start_run(cfg)
    device = dist.device()
    seed = cfg.get("seed", 20261010)
    fsdp = cfg.get("fsdp", {})
    group_frames = cfg.get("group_frames", 33)
    dataset_kwargs = dict(
        groups=cfg.get("groups", 3),
        crop_height=cfg.get("crop_height", 256),
        crop_width=cfg.get("crop_width", 384),
        held_out_modulus=cfg.get("held_out_modulus", 64),
    )
    manifest = Path(cfg["dataset"]) / cfg["manifest"]
    train = DecoderCropDataset(manifest, **dataset_kwargs)
    val_interval = cfg.get("val_interval", 500)
    held_out = DecoderCropDataset(manifest, split="val", **dataset_kwargs) if val_interval else None
    decoder_path = Path(cfg["decoder_base"]).expanduser()
    native_path = Path(cfg["reference_base"]).expanduser()
    model = LTXCausalGroupedVideoDecoder(str(decoder_path), dtype="float32", group_frames=group_frames).train()
    model.requires_grad_(True).set_gradient_checkpointing(cfg.get("grad_checkpointing", True))
    shadow = deepcopy(model).requires_grad_(False)
    shard_fsdp2(model, (), fsdp)
    shard_fsdp2(shadow, (), fsdp)
    ema = EMA(shadow, cfg.get("ema_decay", 0.99))
    reference = LTXVideoDecoder(str(native_path), tiled=False).to(device).requires_grad_(False).eval()
    perceptual = lpips.LPIPS(net="alex", verbose=False).to(device).eval().requires_grad_(False)
    jumps = None
    if cfg.get("jump_probability", 0.5):
        jumps = SeamJumps(
            str(native_path),
            cfg.get("jump_probability", 0.5),
            cfg.get("max_shift", 16.0),
            cfg.get("colour", 0.03),
            cfg.get("ramp_frames", 8),
            group_frames,
            cfg.get("fine_shift", 3.0),
            cfg.get("detail", 0.15),
        )
    opt = build_adamw([(model.parameters(), cfg["optim"])])
    schedule = build_cosine_scheduler(
        opt, cfg.get("schedule", {"warmup_steps": 50, "total_steps": 1000, "min_lr_ratio": 0.125})
    )
    state = TrainState(
        directory, modules={"decoder": model, "ema": shadow}, optimizers={"decoder": opt}, schedulers={"lr": schedule}
    )
    state.resume_if_present()
    steps = cfg.get("training_steps", 1000)
    weights = {
        "l1": cfg.get("l1_weight", 1.0),
        "lpips": cfg.get("lpips_weight", 1.0),
        "temporal": cfg.get("temporal_weight", 1.0),
        "energy": cfg.get("energy_weight", 2.0),
        "change": cfg.get("change_weight", 1.0),
        "regression": cfg.get("regression_weight", 3.0),
    }
    for step in range(state.step, steps):
        for micro in range(accum):
            rng = Rng(seed).fork("train", step, dist.rank(), micro)
            latents, pixels = _batch(train, cfg.get("micro_batch_size", 1), rng, jumps, device)
            with autocast(fsdp):
                terms = _terms(model, reference, perceptual, latents, pixels, cfg, rng.fork("decode"))
                loss = sum(weights[name] * value for name, value in terms.items())
            (loss / accum).backward()
            logger.add({name: value.detach().item() for name, value in terms.items()})
        stepped, norm = clip_and_step(opt, model.parameters(), max_norm=cfg.get("max_grad_norm", 1.0))
        if stepped:
            schedule.step()
            ema.update(model)
        logger.add({"grad_norm": norm})
        done = step + 1
        if val_interval and done % val_interval == 0:
            with torch.no_grad(), autocast(fsdp):
                for sample in range(cfg.get("val_samples", 16)):
                    rng = Rng(seed).fork("validation", dist.rank(), sample)
                    latents, pixels = _batch(held_out, 1, rng, None, device)
                    terms = _terms(shadow, reference, perceptual, latents, pixels, cfg, rng.fork("decode"))
                    logger.add({f"val/{name}": value.item() for name, value in terms.items()})
        stop = should_stop(logger, cfg.get("early_stop_hours"))
        if done % cfg.get("log_interval", 10) == 0 or stop or done == steps:
            logger.flush(done)
        if done % cfg.get("save_interval", 500) == 0 or stop or done == steps:
            save_sharded_safetensors(shadow, directory / "exports" / f"step-{done:08d}" / "ema")
            state.save(done)
        if stop:
            break
    logger.close()
    return state


run = run_causal_vae


if __name__ == "__main__":
    cli(run)
