# SPDX-License-Identifier: Apache-2.0
"""Wan 2.2 transformer with per-frame time embeddings and projective camera attention."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from models.attention import FlashAttention
from .checkpointing import maybe_checkpoint
from .prope import apply_tiled_projmat, prope_matrices


def sinusoidal_embedding_1d(dim, position):
    # preprocess
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)

    # calculation
    sinusoid = torch.outer(position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x


@torch.autocast("cuda", enabled=False)
def rope_params(max_seq_len, dim, theta=10000):
    assert dim % 2 == 0
    freqs = torch.outer(
        torch.arange(max_seq_len), 1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float64).div(dim))
    )
    freqs = torch.polar(torch.ones_like(freqs), freqs)
    return freqs


@torch.autocast("cuda", enabled=False)
def rope_apply(x, frame_positions, grid_size, freqs):
    r"""
    Args:
        x(Tensor): Shape [B, L, num_heads, C / num_heads], frame-major tokens
        frame_positions(Tensor): Shape [B, F], temporal RoPE index of each frame
        grid_size(tuple): (F, H, W) patch grid
        freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
    """
    b, s, n, c = *x.shape[:3], x.size(3) // 2
    f, h, w = grid_size
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    freqs = torch.cat(
        [
            freqs[0][frame_positions].view(b, f, 1, 1, -1).expand(b, f, h, w, -1),
            freqs[1][:h].view(1, 1, h, 1, -1).expand(b, f, h, w, -1),
            freqs[2][:w].view(1, 1, 1, w, -1).expand(b, f, h, w, -1),
        ],
        dim=-1,
    ).reshape(b, s, 1, -1)
    x = torch.view_as_complex(x.to(torch.float64).reshape(b, s, n, -1, 2))
    return torch.view_as_real(x * freqs).flatten(3).float()


class WanRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return self._norm(x.float()).type_as(x) * self.weight

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


class WanLayerNorm(nn.LayerNorm):
    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        weight = self.weight.float() if self.weight is not None else None
        bias = self.bias.float() if self.bias is not None else None
        return F.layer_norm(x.float(), self.normalized_shape, weight, bias, self.eps).type_as(x)


class WanSelfAttention(nn.Module):
    def __init__(self, dim, num_heads, qk_norm=True, eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qk_norm = qk_norm
        self.eps = eps

        # layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

        self.flash_attention = FlashAttention()

    def forward(self, x, positions, grid, freqs, matrices, lengths, causal):
        shape = (*x.shape[:2], self.num_heads, self.head_dim)
        x = x.to(self.q.weight.dtype)
        q = self.norm_q(self.q(x)).view(shape)
        k = self.norm_k(self.k(x)).view(shape)
        v = self.v(x).view(shape)
        if causal is not None:
            out = causal.attend(self, q, k, v, positions, grid, freqs, matrices, rope_apply)
        else:
            q = rope_apply(q, positions, grid, freqs).to(v.dtype)
            k = rope_apply(k, positions, grid, freqs).to(v.dtype)
            if matrices is not None:
                pt, inverse, projection = matrices
                q = apply_tiled_projmat(q, pt)
                k = apply_tiled_projmat(k, inverse)
                v = apply_tiled_projmat(v, inverse)
            if lengths is None:
                out = self.flash_attention(q, k, v)
            else:
                packed = [torch.cat([row[:n] for row, n in zip(t, lengths)]) for t in (q, k, v)]
                lens = torch.tensor(lengths, dtype=torch.int32)
                out = self.flash_attention(*packed, q_lens=lens, k_lens=lens)
                out = torch.stack(
                    [F.pad(row, (0, 0, 0, 0, 0, x.size(1) - n)) for row, n in zip(out.split(lengths), lengths)]
                )
            if matrices is not None:
                out = apply_tiled_projmat(out, projection)
        return self.o(out.flatten(2))


class WanCrossAttention(WanSelfAttention):
    def forward(self, x, context):
        shape = (x.size(0), -1, self.num_heads, self.head_dim)
        x = x.to(self.q.weight.dtype)
        q = self.norm_q(self.q(x)).view(shape)
        k = self.norm_k(self.k(context)).view(shape)
        v = self.v(context).view(shape)
        return self.o(self.flash_attention(q, k, v).flatten(2))


def _modulate(x, shift, scale):
    return (x.unflatten(1, (shift.size(1), -1)) * (1 + scale) + shift).flatten(1, 2)


def _gate(x, gate):
    return (x.unflatten(1, (gate.size(1), -1)) * gate).flatten(1, 2)


class WanAttentionBlock(nn.Module):
    def __init__(self, dim, ffn_dim, heads, qk_norm, cross_attn_norm, eps, layer):
        super().__init__()
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = WanSelfAttention(dim, heads, qk_norm=qk_norm, eps=eps)
        self.self_attn.causal_layer = layer
        self.norm3 = WanLayerNorm(dim, eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WanCrossAttention(dim, heads, qk_norm=qk_norm, eps=eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(self, x, time_projection, positions, grid, freqs, matrices, lengths, context, causal):
        with torch.autocast("cuda", dtype=torch.float32, enabled=x.is_cuda):
            e = (self.modulation.unsqueeze(0) + time_projection).unsqueeze(2).unbind(3)
        query = _modulate(self.norm1(x).float(), e[0], e[1])
        y = self.self_attn(query, positions, grid, freqs, matrices, lengths, causal)
        with torch.autocast("cuda", dtype=torch.float32, enabled=x.is_cuda):
            x = x + _gate(y, e[2])
        if causal is not None and causal.cache is not None:
            x = x + causal.cross_attention(self.cross_attn, self.self_attn.causal_layer, self.norm3(x), context)
        else:
            x = x + self.cross_attn(self.norm3(x), context)
        hidden = _modulate(self.norm2(x).float(), e[3], e[4])
        y = self.ffn(hidden.to(self.ffn[0].weight.dtype))
        with torch.autocast("cuda", dtype=torch.float32, enabled=x.is_cuda):
            return x + _gate(y, e[5])


class Head(nn.Module):
    def __init__(self, dim, out_dim, patch_size, eps):
        super().__init__()
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, math.prod(patch_size) * out_dim)
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, time, return_pre_proj=False):
        with torch.autocast("cuda", dtype=torch.float32, enabled=x.is_cuda):
            shift, scale = (self.modulation.unsqueeze(0) + time.unsqueeze(2)).unsqueeze(2).unbind(3)
            query = _modulate(self.norm(x), shift, scale)
            return query if return_pre_proj else self.head(query)


@dataclass
class WanFeatures:
    taps: tuple[Tensor, ...]
    time_projection: Tensor
    grid: tuple[int, int, int]
    pre_proj: Tensor | None
    velocity: Tensor | None


class WanModel(nn.Module):
    def __init__(
        self,
        patch_size=(1, 2, 2),
        text_len=512,
        in_dim=48,
        dim=3072,
        ffn_dim=14336,
        freq_dim=256,
        text_dim=4096,
        out_dim=48,
        num_heads=24,
        num_layers=30,
        qk_norm=True,
        cross_attn_norm=True,
        eps=1e-6,
    ):
        super().__init__()
        if patch_size[0] != 1 or dim % num_heads or (dim // num_heads) % 4:
            raise ValueError("Wan requires a temporal patch of one and four channels per PRoPE tile")
        self.patch_size = tuple(patch_size)
        self.dim, self.ffn_dim, self.freq_dim, self.out_dim = dim, ffn_dim, freq_dim, out_dim
        self.text_len, self.num_heads, self.eps = text_len, num_heads, eps
        self.patch_embedding = nn.Conv3d(in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(nn.Linear(text_dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim))
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.camera_null_embedding = nn.Parameter(torch.zeros(dim))
        self.blocks = nn.ModuleList(
            [WanAttentionBlock(dim, ffn_dim, num_heads, qk_norm, cross_attn_norm, eps, i) for i in range(num_layers)]
        )
        self.head = Head(dim, out_dim, patch_size, eps)
        width = dim // num_heads
        axis = 2 * (width // 6)
        # Keep complex frequencies outside dtype casts and meta checkpoint materialization.
        with torch.device("cpu"):
            self.freqs = torch.cat([rope_params(1024, d) for d in (width - 2 * axis, axis, axis)], dim=1)
        self.gradient_checkpointing = False
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for embedding in (self.text_embedding, self.time_embedding):
            for m in embedding:
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=0.02)
        nn.init.zeros_(self.head.head.weight)

    def set_gradient_checkpointing(self, enabled):
        self.gradient_checkpointing = enabled

    def embed_times(self, times):
        with torch.autocast("cuda", dtype=torch.float32, enabled=times.is_cuda):
            embedding = (
                sinusoidal_embedding_1d(self.freq_dim, times.reshape(-1)).reshape(*times.shape, self.freq_dim).float()
            )
            if not times.is_cuda:
                embedding = embedding.to(self.time_embedding[0].weight.dtype)
            return self.time_embedding(embedding)

    def unpatchify(self, patches, grid):
        x = patches.reshape(patches.size(0), *grid, *self.patch_size, self.out_dim)
        x = torch.einsum("bfhwpqrc->bcfphqwr", x)
        return x.reshape(x.size(0), self.out_dim, *[n * p for n, p in zip(grid, self.patch_size)])

    def forward(
        self,
        x,
        timesteps,
        context,
        frame_positions,
        viewmats=None,
        intrinsics=None,
        *,
        frame_lengths=None,
        camera_present=None,
        tap_layers: tuple[int, ...] = (),
        return_pre_proj: bool = False,
        stop_after_layer: int | None = None,
        causal_packing=None,
    ):
        stop = len(self.blocks) if stop_after_layer is None else stop_after_layer
        if not 1 <= stop <= len(self.blocks) or any(i < 1 or i > stop for i in tap_layers):
            raise ValueError("tap and stop layers must lie in the executed 1-based block range")
        x = self.patch_embedding(x.to(self.patch_embedding.weight.dtype))
        grid = tuple(x.shape[2:])
        x = x.flatten(2).transpose(1, 2)
        lengths = None if frame_lengths is None else [n * grid[1] * grid[2] for n in frame_lengths]
        matrices = None
        if viewmats is None:
            x = x + self.camera_null_embedding
        else:
            matrices = prope_matrices(viewmats, intrinsics)
            if camera_present is not None:
                identity = torch.eye(4, dtype=viewmats.dtype, device=x.device)
                matrices = tuple(torch.where(camera_present[:, None, None, None], m, identity) for m in matrices)
                x = x + (~camera_present)[:, None, None] * self.camera_null_embedding.to(x)
        self.freqs = self.freqs.to(x.device)
        positions = frame_positions.expand(x.size(0), -1)
        if causal_packing is not None:
            causal_packing, positions = causal_packing.prepare(positions, grid, self.dim // self.num_heads)
        with torch.autocast("cuda", dtype=torch.float32, enabled=x.is_cuda):
            time = self.embed_times(timesteps)
            time_projection = self.time_projection(time).unflatten(2, (6, self.dim))
        context = self.text_embedding(
            torch.stack([F.pad(row, (0, 0, 0, self.text_len - len(row))) for row in context]).to(
                self.text_embedding[0].weight.dtype
            )
        )
        captured = {}
        for i, block in enumerate(self.blocks, 1):
            x = maybe_checkpoint(
                block,
                x,
                time_projection,
                positions,
                grid,
                self.freqs,
                matrices,
                lengths,
                context,
                causal_packing,
                enabled=self.gradient_checkpointing,
            )
            if i in tap_layers:
                captured[i] = x
            if i == stop:
                break
        if causal_packing is not None and causal_packing.update:
            causal_packing.cache.commit(causal_packing.current, None if matrices is None else matrices[1])
        query = velocity = None
        if stop_after_layer is None:
            with torch.autocast("cuda", dtype=torch.float32, enabled=x.is_cuda):
                query = self.head(x, time, return_pre_proj=True)
                inp = query if query.is_cuda else query.to(self.head.head.weight.dtype)
                projected = self.head.head(inp)
            velocity = self.unpatchify(projected, grid)
        if tap_layers or return_pre_proj or stop_after_layer is not None:
            return WanFeatures(
                tuple(captured[i] for i in tap_layers),
                time_projection,
                grid,
                query if return_pre_proj else None,
                velocity,
            )
        return velocity
