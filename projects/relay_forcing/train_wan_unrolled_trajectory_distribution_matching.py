# SPDX-License-Identifier: Apache-2.0
"""Stage 4 (Wan2.2-TI2V-5B): Trajectory head, APT discriminator, and unrolled trajectory DMD + APT GAN."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint

from common import dist
from common.checkpoint import TrainState, load_sharded_safetensors, save_sharded_safetensors
from common.ema import EMA
from common.flow import ddim_step, flow_to_noise, flow_to_x0, sample_logit_normal_shifted, sample_uniform_shifted
from common.fsdp import shard_fsdp2
from common.optim import build_adamw, clip_and_step
from common.rng import Rng
from common.train import autocast, cli, should_stop, start_run
from models.attention import FlashAttention
from models.wan.dit import WanLayerNorm, WanModel, WanRMSNorm
from .infer import (
    validate_during_training,
    StreamLayout,
    Unroll,
    WAN_FAMILY,
    Window,
    build_denoiser,
    check_checkpoint_coverage,
    is_relay_checkpoint,
    load_denoiser,
    load_text_encoder,
    read_spec,
)
from .prepare_data import ClipWindowCursor, open_clip_pool
from .train_wan_bidirectional_relay_continuation import (
    WanRelayModel,
    masked_mse,
    null_text,
    target_mask,
    target_mean,
)
from .train_wan_homogeneous_dmd import frozen, predict_cfg, scaled_camera, score_input, stage_rows
from .train_wan_self_history_rehearsal import rehearse_history


RopePair = tuple[Tensor, Tensor]


def step_rope(values: Tensor, frequencies: RopePair) -> Tensor:
    """Apply ordinal RoPE across denoising-step slots."""
    cosine, sine = frequencies
    first, second = values.chunk(2, dim=-1)
    return values * cosine[:, None] + torch.cat((-second, first), dim=-1) * sine[:, None]


def modulate(values: Tensor, shift: Tensor, scale: Tensor, indices: Tensor) -> Tensor:
    return (values * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)).to(values.dtype)


def gated(values: Tensor, gate: Tensor, residual: Tensor, indices: Tensor) -> Tensor:
    return (values + gate.index_select(0, indices) * residual).to(values.dtype)


class StepDynamicConv(nn.Module):
    """Two-tap causal convolution along the denoising-step axis with channel groups.

    Parameter names ``base_kernel`` and ``kernel_projection`` match released ``drafter.*`` weights.
    """

    def __init__(self, hidden_size: int, group_size: int = 16) -> None:
        super().__init__()
        if hidden_size % group_size != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must divide group_size ({group_size})")
        self.hidden_size = hidden_size
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        self.base_kernel = nn.Parameter(torch.empty(2, 2, hidden_size))
        self.kernel_projection = nn.Linear(hidden_size, 4 * self.num_groups, bias=False)

    def _convolve(self, hidden: Tensor, dynamic: Tensor, base: Tensor) -> Tensor:
        physical, slots, _ = hidden.shape
        blocks = hidden.view(physical, slots, self.num_groups, self.group_size)
        dynamic = dynamic.view(physical, slots, 2, self.num_groups, 1)
        output = torch.zeros_like(blocks)
        for offset in range(2):
            values = blocks if offset == 0 else F.pad(blocks[:, :-offset], (0, 0, 0, 0, offset, 0))
            output = output + base[offset].view(1, 1, self.num_groups, self.group_size) * values
            output = torch.addcmul(output, dynamic[:, :, offset], values)
        return output.view_as(hidden)

    def prepare(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        kernels = self.kernel_projection(hidden).view(*hidden.shape[:-1], 2, 2, self.num_groups)
        return self._convolve(hidden, kernels[..., 0, :, :], self.base_kernel[0]), kernels[..., 1, :, :]

    def finish(self, hidden: Tensor, kernel: Tensor) -> Tensor:
        return self._convolve(hidden, kernel, self.base_kernel[1])


def wan_rope_frequencies(frame_positions, grid_size, frequencies):
    """The native Wan F/H/W complex multipliers, before packed current-token selection."""
    batch = frame_positions.shape[0]
    frames, height, width = grid_size
    half = frequencies.shape[1]
    temporal, vertical, horizontal = frequencies.split([half - 2 * (half // 3), half // 3, half // 3], dim=1)
    return torch.cat(
        [
            temporal[frame_positions].view(batch, frames, 1, 1, -1).expand(batch, frames, height, width, -1),
            vertical[:height].view(1, 1, height, 1, -1).expand(batch, frames, height, width, -1),
            horizontal[:width].view(1, 1, 1, width, -1).expand(batch, frames, height, width, -1),
        ],
        dim=-1,
    ).flatten(1, 3)


def _complex_rope(values, frequencies):
    original = values.dtype
    rotated = torch.view_as_complex(values.to(torch.float64).reshape(*values.shape[:-1], -1, 2))
    return torch.view_as_real(rotated * frequencies[:, None]).flatten(-2).float().to(original)


class WanTrajectoryHeadLayer(nn.Module):
    """One FSDP unit with per-slot AdaLN, cross/step attention and native Wan norms and FFN."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        norm_eps=1.0e-6,
        group_size=16,
        *,
        ffn_dim,
        step_attention=True,
        two_tap_conv=True,
    ):
        super().__init__()
        self.hidden_size, self.num_heads, self.head_dim = hidden_size, num_heads, head_dim
        self.norm_attention, self.norm_mlp = (
            WanLayerNorm(hidden_size, eps=norm_eps, elementwise_affine=True) for _ in range(2)
        )
        self.cross_q, self.cross_out = (nn.Linear(hidden_size, hidden_size, bias=False) for _ in range(2))
        self.cross_kv = nn.Linear(hidden_size, 2 * hidden_size, bias=False)
        self.cross_q_norm, self.cross_k_norm = (WanRMSNorm(hidden_size, eps=norm_eps) for _ in range(2))
        self.step_attention = bool(step_attention)
        if self.step_attention:
            self.step_qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
            self.step_out = nn.Linear(hidden_size, hidden_size, bias=False)
            self.step_q_norm, self.step_k_norm = (WanRMSNorm(hidden_size, eps=norm_eps) for _ in range(2))
        self.attention_conv, self.mlp_conv = (
            StepDynamicConv(hidden_size, group_size) if two_tap_conv else None for _ in range(2)
        )
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, hidden_size)
        )
        self.adaln_proj = nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        self.flash = FlashAttention()
        self.gradient_checkpointing = False

    def _forward(
        self,
        query,
        context,
        adaln_input,
        indices,
        query_rope,
        context_rope,
        ordinal_rope,
        q_lens,
        k_lens,
        physical,
        slots,
    ):
        dim, heads, width = self.hidden_size, self.num_heads, self.head_dim
        # KV preparation belongs inside this layer's forward: FSDP must unshard
        # its projection before it is read. It is computed once for all slots.
        key, value = self.cross_kv(context).split(dim, dim=-1)
        key = _complex_rope(self.cross_k_norm(key).view(-1, heads, width), context_rope)
        value = value.view(-1, heads, width)
        sa, ca, ga, sm, cm, gm = self.adaln_proj(adaln_input).chunk(6, dim=-1)
        hidden = modulate(self.norm_attention(query), sa, ca, indices).view(physical, slots, dim)
        if self.attention_conv is not None:
            hidden, finish = self.attention_conv.prepare(hidden)
        q = _complex_rope(self.cross_q_norm(self.cross_q(hidden.flatten(0, 1))).view(-1, heads, width), query_rope)
        # Match native attention: the wrapper converts Q/K/V to its BF16
        # kernel dtype and restores the query dtype. The anchor residual stays
        # at its original precision, including FP32 final-AdaLN inputs.
        cross = self.flash(q, key, value, q_lens=q_lens, k_lens=k_lens, dropout_p=0.0, causal=False)
        hidden = hidden + self.cross_out(cross.flatten(1)).view_as(hidden)
        if self.step_attention:
            q, key, value = self.step_qkv(hidden.flatten(0, 1)).split(dim, dim=-1)
            q = step_rope(self.step_q_norm(q).view(-1, heads, width), ordinal_rope)
            key = step_rope(self.step_k_norm(key).view(-1, heads, width), ordinal_rope)
            q, key, value = (x.view(physical, slots, heads, width).transpose(1, 2) for x in (q, key, value))
            scores = torch.einsum("phsd,phtd->phst", q, key).float()
            weights = torch.softmax(scores * (width**-0.5), dim=-1).to(value.dtype)
            attended = torch.einsum("phst,phtd->phsd", weights, value).transpose(1, 2).reshape(physical * slots, dim)
            hidden = hidden + self.step_out(attended).view_as(hidden)
        if self.attention_conv is not None:
            hidden = self.attention_conv.finish(hidden, finish)
        query = gated(query, ga, hidden.flatten(0, 1), indices)
        hidden = modulate(self.norm_mlp(query), sm, cm, indices).view(physical, slots, dim)
        if self.mlp_conv is not None:
            hidden, finish = self.mlp_conv.prepare(hidden)
        hidden = self.mlp(hidden.flatten(0, 1)).view_as(hidden)
        if self.mlp_conv is not None:
            hidden = self.mlp_conv.finish(hidden, finish)
        return gated(query, gm, hidden.flatten(0, 1), indices)

    def forward(self, *args):
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(self._forward, *args, use_reentrant=False)
        return self._forward(*args)


class WanTrajectoryHead(nn.Module):
    """Fuse packed Wan taps and refine future slots with optional step attention and two-tap convolutions."""

    def __init__(
        self,
        hidden_size,
        num_heads,
        head_dim,
        *,
        ffn_dim,
        num_layers=5,
        block_size=4,
        num_taps=8,
        norm_eps=1.0e-6,
        group_size=16,
        step_attention=True,
        two_tap_conv=True,
    ):
        super().__init__()
        if hidden_size != num_heads * head_dim or num_layers < 1 or block_size < 1 or num_taps < 1:
            raise ValueError("invalid Wan drafter dimensions, block size or depth")
        self.hidden_size, self.block_size, self.num_taps = hidden_size, block_size, num_taps
        self.fusion_projection = nn.Linear(hidden_size * num_taps, hidden_size, bias=False)
        self.fusion_norm = WanLayerNorm(hidden_size, eps=norm_eps, elementwise_affine=True)
        self.layers = nn.ModuleList(
            [
                WanTrajectoryHeadLayer(
                    hidden_size,
                    num_heads,
                    head_dim,
                    norm_eps,
                    group_size,
                    ffn_dim=ffn_dim,
                    step_attention=step_attention,
                    two_tap_conv=two_tap_conv,
                )
                for _ in range(num_layers)
            ]
        )
        buffer_device = "cpu" if self.fusion_projection.weight.is_meta else self.fusion_projection.weight.device
        self.register_buffer(
            "ordinal_inv_freq",
            10000.0 ** (-torch.arange(0, head_dim, 2, device=buffer_device).float() / head_dim),
            persistent=False,
        )

    def set_gradient_checkpointing(self, enabled):
        for layer in self.layers:
            layer.gradient_checkpointing = enabled

    @torch.no_grad()
    def reset_parameters(self, generator=None):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=1 / math.sqrt(module.in_features), generator=generator)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, StepDynamicConv):
                module.base_kernel.zero_()
                module.base_kernel[:, 0].fill_(1.0)
        for layer in self.layers:
            nn.init.zeros_(layer.adaln_proj.weight)
            nn.init.zeros_(layer.adaln_proj.bias)
            for conv in (layer.attention_conv, layer.mlp_conv):
                if conv is not None:
                    nn.init.zeros_(conv.kernel_projection.weight)
        width = self.layers[0].head_dim
        self.ordinal_inv_freq.copy_(
            10000 ** (-torch.arange(0, width, 2, dtype=torch.float32, device=self.ordinal_inv_freq.device) / width)
        )
        for module in self.modules():
            if isinstance(module, (WanRMSNorm, WanLayerNorm)):
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if getattr(module, "bias", None) is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self, taps, anchor_query, context_rope, query_rope, query_timesteps, q_lengths, k_lengths, time_embedder
    ):
        if len(taps) != self.num_taps:
            raise ValueError("wrong number of drafter taps")
        physical, dim = anchor_query.shape
        slots = self.block_size
        if query_timesteps.shape != (physical, slots):
            raise ValueError("one time is required per drafter slot")
        context = self.fusion_norm(self.fusion_projection(torch.cat(tuple(taps), dim=-1)))
        unique, indices = torch.unique(query_timesteps.reshape(-1), return_inverse=True)
        adaln = F.silu(time_embedder(unique)).to(anchor_query.dtype)
        query = anchor_query[:, None].expand(physical, slots, dim).reshape(-1, dim)
        query_rope = query_rope.repeat_interleave(slots, dim=0)
        positions = torch.arange(slots, device=query.device).repeat(physical)
        half = positions.float()[:, None] * self.ordinal_inv_freq[None]
        full = torch.cat((half, half), dim=-1)
        ordinal = full.cos().to(query.dtype), full.sin().to(query.dtype)
        for layer in self.layers:
            query = layer(
                query,
                context,
                adaln,
                indices,
                query_rope,
                context_rope,
                ordinal,
                q_lengths * slots,
                k_lengths,
                physical,
                slots,
            )
        out = query.view(physical, slots, dim)
        return out if slots == 1 else out[:, 1:]


class WanLinearTrajectoryHead(nn.Module):
    """Independent zero-initialized linear velocity residuals from the anchor's final AdaLN hidden."""

    def __init__(self, hidden_size, out_features, block_size):
        super().__init__()
        if block_size < 2:
            raise ValueError("linear drafting requires at least two slots")
        self.block_size = block_size
        self.projections = nn.ModuleList([nn.Linear(hidden_size, out_features) for _ in range(block_size - 1)])

    def reset_parameters(self, generator=None):
        for projection in self.projections:
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)

    def set_gradient_checkpointing(self, enabled=True):
        pass

    def forward(self, anchor_query):
        return torch.stack([projection(anchor_query) for projection in self.projections], dim=1)


class WanAptDiscriminatorBlock(nn.Module):
    """Wan pre-norm query-to-current cross-attention and GELU FFN, without RoPE or camera AdaLN."""

    def __init__(self, dim, num_heads, ffn_dim, norm_eps=1.0e-6):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        self.norm_attention, self.norm_context, self.norm_ff = (WanLayerNorm(dim, eps=norm_eps) for _ in range(3))
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        self.q_norm, self.k_norm = (WanRMSNorm(dim, eps=norm_eps) for _ in range(2))
        self.ff = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim))
        self.scale_shift_table = nn.Parameter(torch.empty(6, dim))
        self.flash = FlashAttention()

    def forward(self, query, context, timestep, counts):
        with torch.autocast("cuda", enabled=False):
            shift_attn, scale_attn, gate_attn, shift_ff, scale_ff, gate_ff = (
                self.scale_shift_table[None, None] + timestep[:, None]
            ).unbind(2)
        hidden = self.norm_attention(query).float() * (1 + scale_attn) + shift_attn
        q = self.q_norm(self.q(hidden.to(self.q.weight.dtype))).unflatten(-1, (self.num_heads, self.head_dim))
        context = self.norm_context(context)
        key = self.k_norm(self.k(context)).unflatten(-1, (self.num_heads, self.head_dim))
        value = self.v(context).unflatten(-1, (self.num_heads, self.head_dim))
        query_lengths = torch.full((query.size(0),), query.size(1), dtype=torch.int32, device=query.device)
        key_lengths = torch.tensor(counts, dtype=torch.int32, device=query.device)
        key, value = (torch.cat([row[:n] for row, n in zip(tensor, counts, strict=True)]) for tensor in (key, value))
        attended = self.flash(
            q.flatten(0, 1), key, value, q_lens=query_lengths, k_lens=key_lengths, dropout_p=0.0, causal=False
        )
        attended = self.o(attended.flatten(1)).unflatten(0, query.shape[:2])
        with torch.autocast("cuda", enabled=False):
            query = query + attended * gate_attn
        hidden = self.norm_ff(query).float() * (1 + scale_ff) + shift_ff
        hidden = self.ff(hidden.to(self.ff[0].weight.dtype))
        with torch.autocast("cuda", enabled=False):
            return query + hidden * gate_ff


class WanAptDiscriminator(nn.Module):
    """Independent queries/blocks per 1-based tap, concatenated to one zero-initialized window logit."""

    def __init__(self, dim, num_heads, ffn_dim, taps, *, num_queries=1, norm_eps=1.0e-6, seed=1028):
        super().__init__()
        self.taps = tuple(taps)
        if (
            not self.taps
            or tuple(sorted(set(self.taps))) != self.taps
            or any(type(tap) is not int or tap < 1 for tap in self.taps)
        ):
            raise ValueError("Wan APT taps must be increasing unique positive 1-based indices")
        if type(num_queries) is not int or num_queries < 1:
            raise ValueError("Wan APT num_queries must be a positive integer")
        if dim % num_heads:
            raise ValueError("Wan APT hidden size must divide its head count")
        self.dim, self.num_queries, self.seed = dim, num_queries, int(seed)
        self.queries = nn.ParameterList([nn.Parameter(torch.empty(num_queries, dim)) for _ in self.taps])
        self.blocks = nn.ModuleList([WanAptDiscriminatorBlock(dim, num_heads, ffn_dim, norm_eps) for _ in self.taps])
        width = len(self.taps) * num_queries * dim
        self.final_norm = nn.LayerNorm(width, eps=norm_eps)
        self.logit = nn.Linear(width, 1)
        self.gradient_checkpointing = False
        if not any(parameter.is_meta for parameter in self.parameters()):
            self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        generator = torch.Generator(device=self.logit.weight.device).manual_seed(self.seed)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, generator=generator)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif (
                isinstance(module, (WanRMSNorm, WanLayerNorm, nn.LayerNorm))
                and getattr(module, "weight", None) is not None
            ):
                nn.init.ones_(module.weight)
                if getattr(module, "bias", None) is not None:
                    nn.init.zeros_(module.bias)
        for query in self.queries:
            nn.init.normal_(query, std=0.02, generator=generator)
        for block in self.blocks:
            block.scale_shift_table.zero_()
            block.scale_shift_table[2].fill_(1.0)
            block.scale_shift_table[5].fill_(1.0)
        self.logit.weight.zero_()
        self.logit.bias.zero_()

    def set_gradient_checkpointing(self, enabled):
        self.gradient_checkpointing = bool(enabled)

    def forward(self, features, timestep, current_mask, lengths, grid_size):
        if len(features) != len(self.taps):
            raise ValueError("Wan APT features must match configured taps")
        batch, tokens, dim = features[0].shape
        if current_mask.shape != (batch, tokens) or current_mask.dtype != torch.bool:
            raise ValueError("Wan APT current mask must be boolean[B,N]")
        valid = (
            torch.arange(tokens, device=current_mask.device)[None]
            < current_mask.new_tensor(lengths, dtype=torch.long)[:, None]
        )
        mask = current_mask & valid
        counts = mask.sum(1).tolist()
        if any(count == 0 for count in counts):
            raise ValueError("Every Wan APT window requires current tokens")
        first = mask.long().argmax(1) // (grid_size[1] * grid_size[2])
        time = timestep[torch.arange(batch, device=first.device), first]
        if time.shape != (batch, 6, dim):
            raise ValueError("Wan APT expects native six-component time projection at the first C frame")
        outputs = []
        for query, feature, block in zip(self.queries, features, self.blocks, strict=True):
            if feature.shape != (batch, tokens, self.dim):
                raise ValueError("Wan APT taps must share[B,N,D] geometry")
            context = pad_sequence(
                [row[selected] for row, selected in zip(feature, mask, strict=True)], batch_first=True
            )
            query = query[None].expand(batch, -1, -1)
            output = (
                checkpoint(block, query, context, time, counts, use_reentrant=False)
                if self.gradient_checkpointing and torch.is_grad_enabled()
                else block(query, context, time, counts)
            )
            outputs.append(output.flatten(1))
        return self.logit(self.final_norm(torch.cat(outputs, dim=1))).squeeze(-1)


class WanTrajectoryRelayModel(WanRelayModel):
    """WanRelayModel equipped with a multi-step trajectory head (Stage 4 / 1.58 NFE inference)."""

    def __init__(self, spec: dict, **trunk_options):
        super().__init__(spec, **trunk_options)
        self.drafter = None
        head = spec.get("head")
        if self.unroll.slots > 1 and head is None:
            raise ValueError("unroll.slots > 1 requires a trajectory head")
        if head is not None and head.get("type", "parallel") == "parallel":
            taps = tuple(head["taps"])
            if max(taps) > len(self.blocks):
                raise ValueError("trajectory head tap exceeds trunk depth")
            self.drafter = WanTrajectoryHead(
                self.dim,
                self.num_heads,
                self.dim // self.num_heads,
                ffn_dim=self.ffn_dim,
                num_layers=head["layers"],
                block_size=self.unroll.slots,
                num_taps=len(taps),
                norm_eps=self.eps,
                group_size=head.get("group_size", 16),
                step_attention=head.get("step_attention", True),
                two_tap_conv=head.get("two_tap_conv", True),
            )
        elif head is not None and head.get("type") == "linear":
            if head["slots"] != self.unroll.slots:
                raise ValueError("linear head slots must match the sampling lattice")
            self.drafter = WanLinearTrajectoryHead(self.dim, self.head.head.out_features, head["slots"])
        if self.drafter is not None and not self.patch_embedding.weight.is_meta:
            seed = head.get("seed", 0) if head else 0
            self.drafter.reset_parameters(torch.Generator(device=self.patch_embedding.weight.device).manual_seed(seed))

    def parameters_of(self, part: str):
        if part == "head":
            if self.drafter is not None:
                yield from self.drafter.parameters()
            return
        for name, parameter in self.named_parameters():
            if name.startswith("drafter."):
                continue
            owner = "camera" if name == "camera_null_embedding" else "trunk"
            if owner == part:
                yield parameter

    def shard_units(self):
        yield from self.blocks
        if isinstance(self.drafter, WanTrajectoryHead):
            yield from self.drafter.layers

    def set_gradient_checkpointing(self, enabled):
        super().set_gradient_checkpointing(enabled)
        if self.drafter is not None:
            self.drafter.set_gradient_checkpointing(enabled)

    def predict_slots(self, x: Tensor, slot_times: Tensor, window: Window, cond: dict, *, trunk_grad: bool):
        return self(x, slot_times.expand(x.size(0), -1), window, cond, trunk_grad=trunk_grad)

    def forward(self, x, times, window, cond, *, trunk_grad=True):
        if times.ndim != 2 or self.drafter is None:
            t = times[:, 0] if times.ndim == 2 else times
            with nullcontext() if trunk_grad else torch.no_grad():
                velocity = super().forward(x, t, window, cond)
            return velocity[:, None] if times.ndim == 2 else velocity
        if times.shape != (x.size(0), self.unroll.slots):
            raise ValueError("slot_times must have one entry per sample and slot")
        head = self.spec.get("head")
        taps = tuple(head["taps"]) if head and head.get("type", "parallel") == "parallel" else ()
        mask = window.target[:, None, :, None, None]
        with nullcontext() if trunk_grad else torch.no_grad():
            inputs = self._native_inputs(x, times[:, 0], window, cond)
            result = super(WanRelayModel, self).forward(**inputs, tap_layers=taps, return_pre_proj=True)
        spatial = result.grid[1] * result.grid[2]
        targets = window.target.repeat_interleave(spatial, dim=1)
        valid = window.valid.repeat_interleave(spatial, dim=1)
        query = result.pre_proj[targets]
        q_lengths = targets.sum(1, dtype=torch.int32)
        if torch.any(q_lengths == 0):
            raise ValueError("each drafted window requires at least one target frame")
        projection = self.head.head

        def project(hidden):
            with torch.autocast("cuda", dtype=torch.float32, enabled=hidden.is_cuda):
                inp = hidden if hidden.is_cuda else hidden.to(projection.weight.dtype)
                if trunk_grad:
                    return projection(inp)
                return F.linear(inp, projection.weight.detach(), projection.bias.detach())

        if isinstance(self.drafter, WanLinearTrajectoryHead):
            with torch.autocast("cuda", dtype=torch.float32, enabled=query.is_cuda):
                inp = query if query.is_cuda else query.to(projection.weight.dtype)
                future = project(query)[:, None] + self.drafter(inp)
        else:

            def embed_times(values):
                with nullcontext() if trunk_grad else torch.no_grad():
                    return self.embed_times(values)

            rope = wan_rope_frequencies(inputs["frame_positions"], result.grid, self.freqs)
            hidden = self.drafter(
                [tap[valid] for tap in result.taps],
                query,
                rope[valid],
                rope[targets],
                (times.float() * 1000).repeat_interleave(q_lengths.long(), dim=0),
                q_lengths,
                valid.sum(1, dtype=torch.int32),
                embed_times,
            )
            future = project(hidden)
        outputs = [] if self.unroll.slots == 1 else [result.velocity.masked_fill(~mask, 0)]
        for patches in future.unbind(1):
            full = patches.new_zeros(*targets.shape, patches.size(-1))
            full[targets] = patches
            outputs.append(self.unpatchify(full, result.grid))
        return torch.stack(outputs, dim=1)


class WanCritic(nn.Module):
    def __init__(self, denoiser: WanRelayModel, taps: tuple[int, ...] = (15,)):
        super().__init__()
        if max(taps) > len(denoiser.blocks):
            raise ValueError("discriminator tap exceeds trunk depth")
        self.denoiser = denoiser
        self.discriminator_heads = WanAptDiscriminator(
            denoiser.dim, denoiser.num_heads, denoiser.ffn_dim, taps, norm_eps=denoiser.eps
        )

    def logits(self, x, t, window, cond):
        return self(x, t, window, cond, mode="logits")

    def forward(self, x, times, window, cond, *, mode: Literal["anchor", "logits"] = "anchor"):
        if mode == "anchor":
            return self.denoiser(x, times, window, cond)
        if mode != "logits":
            raise ValueError(f"Unknown WanCritic mode: {mode!r}")
        taps = self.discriminator_heads.taps
        features = WanModel.forward(
            self.denoiser,
            **self.denoiser._native_inputs(x, times, window, cond),
            tap_layers=taps,
            stop_after_layer=max(taps),
        )
        spatial = features.grid[1] * features.grid[2]
        return self.discriminator_heads(
            features.taps,
            features.time_projection,
            window.target.repeat_interleave(spatial, 1),
            [n * spatial for n in window.lengths],
            features.grid,
        )

    def parameters_of_discriminator(self):
        return self.discriminator_heads.parameters()

    def shard_units(self):
        yield from self.denoiser.shard_units()
        yield self.discriminator_heads

    def set_gradient_checkpointing(self, enabled):
        self.denoiser.set_gradient_checkpointing(enabled)
        self.discriminator_heads.set_gradient_checkpointing(enabled)


def _keys(root: Path):
    index = root / "model.safetensors.index.json"
    if index.exists():
        return json.loads(index.read_text())["weight_map"].keys()
    files = list(root.glob("*.safetensors")) if root.is_dir() else [root]
    if len(files) != 1:
        raise ValueError(f"Expected an index or one safetensors file in {root}")
    with safe_open(files[0], framework="pt", device="cpu") as handle:
        return handle.keys()


def load_wan_trajectory_student(
    path: str | Path,
    spec: dict[str, Any],
    *,
    initialize_head: bool,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
):
    """Load a Wan Stage 3 (or Stage 4) denoiser, optionally attaching a freshly initialized trajectory head."""
    if not initialize_head or spec.get("head") is None:
        return load_denoiser(path, device=device, dtype=dtype, override_spec=spec)
    root = Path(path).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"Student checkpoint not found: {root}")
    model = build_denoiser(spec, device="meta")
    missing, unexpected = load_sharded_safetensors(model, root, dtype=dtype, strict=False)
    check_checkpoint_coverage(missing, unexpected, {k for k in model.state_dict() if k.startswith("drafter.")})
    seed = spec["head"].get("seed", 0)
    model.drafter.to_empty(device="cpu").reset_parameters(torch.Generator().manual_seed(seed))
    return model.to(device=device, dtype=dtype)


def load_wan_critic(
    path: str | Path,
    apt: dict[str, Any] | None,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
    override_spec: dict[str, Any] | None = None,
):
    root = Path(path).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"Critic checkpoint not found: {root}")
    is_relay = is_relay_checkpoint(root)
    if not is_relay:
        trunk = load_denoiser(root, dtype=dtype, override_spec=override_spec)
    else:
        trunk = build_denoiser(override_spec or read_spec(root), device="meta")
    taps = tuple(apt["taps"]) if apt else None
    with torch.device("meta"):
        model = WanCritic(trunk, taps) if taps else WanCritic(trunk)
    trained = False
    if is_relay:
        keys = _keys(root)
        trained = any(k.startswith("discriminator_heads.") for k in keys)
        mapping = {k: "denoiser." + k for k in keys if not k.startswith(("denoiser.", "discriminator_heads."))}
        missing, unexpected = load_sharded_safetensors(model, root, key_map=mapping, dtype=dtype, strict=trained)
        if not trained:
            check_checkpoint_coverage(
                missing, unexpected, {k for k in model.state_dict() if k.startswith("discriminator_heads.")}
            )
    if not trained:
        model.discriminator_heads.to_empty(device="cpu").reset_parameters()
    return model.to(device=device, dtype=dtype)


def _trajectory_velocities(net, x: Tensor, nodes: Tensor, window: Window, cond: dict, *, trunk_grad: bool) -> Tensor:
    if net.spec.get("head") is None:
        return net(x, nodes[:, 0], window, cond).float()[:, None]
    return net.predict_slots(x, nodes[:, :-1], window, cond, trunk_grad=trunk_grad).float()


@torch.no_grad()
def rollout_trajectory(
    net,
    context: Tensor,
    window: Window,
    student_cond: dict,
    critic_cond: dict,
    unroll: Unroll,
    rng: Rng,
) -> dict[str, Any]:
    context = context.detach().float()
    mask = target_mask(window.target)
    x = torch.where(mask, rng.normal(context.shape, device=context.device), context)
    xts, x0s = [], []
    for block in unroll.blocks(device=x.device):
        nodes = block.expand(len(x), -1)
        velocities = _trajectory_velocities(net, x, nodes, window, student_cond, trunk_grad=False)
        for slot, velocity in enumerate(velocities.unbind(1)):
            t, s = nodes[:, slot], nodes[:, slot + 1]
            xts.append(x.detach())
            x0s.append(torch.where(mask, flow_to_x0(x, velocity, t), context).detach())
            x = torch.where(mask, ddim_step(x, velocity, t, s), context)
    return {
        "window": window,
        "student_cond": student_cond,
        "critic_cond": critic_cond,
        "unroll": unroll,
        "context": context,
        "xts": tuple(xts),
        "x0s": tuple(x0s),
        "final": x,
        "gt_target": context,
    }


@torch.enable_grad()
def replay_trajectory_stage(net, rollout: dict[str, Any], stage, *, trunk_grad: bool) -> tuple[Tensor, Tensor]:
    unroll = rollout["unroll"]
    stage = torch.as_tensor(stage, device=rollout["final"].device).expand(len(rollout["final"]))
    block = stage // unroll.slots
    slot_index = stage % unroll.slots
    nodes = unroll.blocks(device=stage.device)[block]
    x = stage_rows(rollout["xts"], block * unroll.slots).detach()
    velocities = _trajectory_velocities(net, x, nodes, rollout["window"], rollout["student_cond"], trunk_grad=trunk_grad)
    mask = target_mask(rollout["window"].target)
    xts, x0s = [], []
    for slot, velocity in enumerate(velocities.unbind(1)):
        t = nodes[:, slot]
        xts.append(x)
        x0s.append(torch.where(mask, flow_to_x0(x, velocity, t), rollout["context"]))
        x = torch.where(mask, ddim_step(x, velocity, t, nodes[:, slot + 1]), rollout["context"])
    return stage_rows(xts, slot_index), stage_rows(x0s, slot_index) + 0.0 * velocities.sum()


def trajectory_dmd_draw(dmd_cfg: dict[str, Any], rollout: dict[str, Any], rng: Rng) -> tuple[Tensor, Tensor]:
    batch, device = len(rollout["final"]), rollout["final"].device
    time = sample_uniform_shifted(
        batch,
        shift=dmd_cfg.get("time_shift", 5.0),
        generator=rng.fork("time").torch_generator(),
        device=device,
    )
    unroll = rollout["unroll"]
    if dmd_cfg.get("score_path", "ode") == "renoise":
        return rng.fork("stage").randint(0, unroll.steps, (batch,), device=device), time
    nodes = unroll.nodes(device=device)
    stage = (nodes[:-1] > time[:, None]).sum(1).sub(1).clamp_min(0)
    return stage, time.clamp(nodes[stage + 1], torch.nextafter(nodes[stage], nodes[stage + 1]))


def _trajectory_dmd_noise(dmd_cfg: dict[str, Any], rollout: dict[str, Any], xt: Tensor, x0: Tensor, stage: Tensor, rng: Rng):
    if dmd_cfg.get("score_path", "ode") == "ode":
        return flow_to_noise(xt, x0, rollout["unroll"].nodes(device=xt.device)[stage])
    return rng.fork("dmd_noise").normal(x0.shape, device=x0.device)


def trajectory_dmd_critic_loss(
    dmd_cfg: dict[str, Any], rollout: dict[str, Any], stage: Tensor, time: Tensor, critic, rng: Rng
) -> tuple[Tensor, dict[str, float]]:
    w = rollout["window"]
    with torch.no_grad():
        x0 = stage_rows(rollout["x0s"], stage) if dmd_cfg.get("score_path", "ode") == "ode" else rollout["final"]
        noise = _trajectory_dmd_noise(dmd_cfg, rollout, stage_rows(rollout["xts"], stage), x0, stage, rng)
        noisy = score_input(rollout, x0, noise, time)
    loss = masked_mse(critic(noisy, time, w, rollout["critic_cond"]), noise - x0, w.target)
    return loss, {"velocity": loss.detach().item()}


def trajectory_dmd_generator_loss(
    dmd_cfg: dict[str, Any],
    rollout: dict[str, Any],
    stage: Tensor,
    time: Tensor,
    xt: Tensor,
    x0: Tensor,
    critic,
    teacher,
    rng: Rng,
) -> tuple[Tensor, dict[str, float]]:
    w, cond = rollout["window"], rollout["critic_cond"]
    with torch.no_grad():
        noise = _trajectory_dmd_noise(dmd_cfg, rollout, xt, x0, stage, rng)
        noisy = score_input(rollout, x0, noise, time)
        fake_v = critic(noisy, time, w, cond).float()
        real_v = predict_cfg(dmd_cfg["real"], teacher, noisy, time, w, cond)
        f, real_x0 = (flow_to_x0(noisy, v, time).double() for v in (fake_v, real_v))
        norm = target_mean((x0.double() - real_x0).abs(), w.target).clamp_min(dmd_cfg.get("eps", 1e-5))
        grad = (f - real_x0) / norm[:, None, None, None, None]
        target = x0.double() - grad
    loss = 0.5 * masked_mse(x0.double(), target, w.target)
    return loss, {"dmd": loss.detach().item(), "dmd_norm": norm.mean().item()}


def _draw_gan_noise(gan_cfg: dict[str, Any], rollout: dict[str, Any], rng: Rng) -> tuple[Tensor, Tensor]:
    final = rollout["final"]
    q = sample_uniform_shifted(
        len(final),
        shift=None,
        generator=rng.fork("gan_time").torch_generator(),
        device=final.device,
        clamp_min=gan_cfg.get("q_min", 0.02),
        clamp_max=gan_cfg.get("q_max", 0.98),
    )
    return q, rng.fork("gan_noise").normal(final.shape, device=final.device)


def _gan_loss(gan_cfg: dict[str, Any], logits: Tensor, role: str, stage: Tensor) -> tuple[Tensor, dict[str, float]]:
    signed = (logits if role == "fake" else -logits).float().reshape(stage.shape)
    if gan_cfg.get("loss_type", "non_saturating") == "non_saturating":
        values = F.softplus(signed)
    else:
        values = signed if role == "gen" else F.relu(1 + signed)
    stages = gan_cfg.get("stages", (4, 5, 6, 7))
    if stages is not None:
        values = values * torch.isin(stage, stage.new_tensor(tuple(stages)))
    weight = gan_cfg.get("lambda_g", 0.1) if role == "gen" else gan_cfg.get("lambda_d", 0.1)
    value = weight * values.mean()
    return value, {f"{role}_gan_loss": value.detach().item()}


def apt_gan_critic_losses(
    gan_cfg: dict[str, Any], rollout: dict[str, Any], fake_stage: Tensor, critic, rng: Rng
) -> Iterator[tuple[Tensor, dict[str, float]]]:
    fake = (
        stage_rows(rollout["x0s"], fake_stage)
        if gan_cfg.get("fake_source", "fake_fitting") == "fake_fitting"
        else rollout["final"]
    )
    q, noise = _draw_gan_noise(gan_cfg, rollout, rng)
    for role, x in (("fake", fake), ("real", rollout["gt_target"])):
        logits = critic.logits(score_input(rollout, x.detach(), noise, q), q, rollout["window"], rollout["critic_cond"])
        yield _gan_loss(gan_cfg, logits, role, fake_stage)


def apt_gan_generator_loss(
    gan_cfg: dict[str, Any], rollout: dict[str, Any], gen_stage: Tensor, x0: Tensor, critic, rng: Rng
) -> tuple[Tensor, dict[str, float]]:
    q, noise = _draw_gan_noise(gan_cfg, rollout, rng)
    with frozen(critic):
        logits = critic.logits(score_input(rollout, x0, noise, q), q, rollout["window"], rollout["critic_cond"])
    return _gan_loss(gan_cfg, logits, "gen", gen_stage)


def run_wan_unrolled_trajectory_distribution_matching(cfg: dict[str, Any]):
    """Train Stage 4 Wan2.2-TI2V-5B unrolled trajectory DMD with trajectory head and optional APT GAN."""
    if cfg["family"] != WAN_FAMILY:
        raise ValueError(f"Expected family={WAN_FAMILY!r}, got {cfg['family']!r}")
    objectives = cfg["objectives"]
    dmd_list = [obj for obj in objectives if obj["type"] == "dmd"]
    if len(dmd_list) != 1:
        raise ValueError("Trajectory DMD training requires exactly one objective with type='dmd'")
    dmd_cfg = dmd_list[0]
    gan_cfg = next((obj for obj in objectives if obj["type"] == "apt_gan"), None)
    ttur = cfg.get("critic_steps_per_gen", 1)
    if ttur < 1:
        raise ValueError("critic_steps_per_gen must be positive")

    directory, logger, accum = start_run(cfg)
    device = dist.device()
    fsdp = cfg.get("fsdp", {})
    seed = cfg.get("seed", 20260928)
    layout = StreamLayout(**cfg["layout"])
    unroll = Unroll(**cfg["unroll"])
    head = cfg.get("head")
    spec = {
        "family": WAN_FAMILY,
        "layout": cfg["layout"],
        "unroll": cfg["unroll"],
        "context_mode": "relay",
    }
    if head is not None:
        spec["head"] = head
    critic_spec = {
        "family": WAN_FAMILY,
        "layout": cfg["layout"],
        "unroll": {"anchors": 4, "shift": 5.0},
        "context_mode": "relay",
    }
    student = load_wan_trajectory_student(
        cfg["student"],
        spec,
        initialize_head=bool(cfg.get("initialize_head", False)),
        dtype=torch.float32,
    ).train()
    trainable_parts = set(cfg["trainable_parts"])
    all_parts = ("trunk", "camera", "head") if head is not None else ("trunk", "camera")
    for part in all_parts:
        for p in student.parameters_of(part):
            p.requires_grad_(part in trainable_parts)
    student.set_gradient_checkpointing(cfg.get("grad_checkpointing", True))
    shadow = deepcopy(student).requires_grad_(False)
    shard_fsdp2(student, student.shard_units(), fsdp)
    shard_fsdp2(shadow, shadow.shard_units(), fsdp)
    ema = EMA(shadow, cfg.get("ema_decay", 0.98))
    student_opt = build_adamw(
        [(student.parameters_of(part), cfg["head_optim"] if part == "head" else cfg["trunk_optim"]) for part in all_parts]
    )
    teacher = load_denoiser(cfg["teacher"], override_spec=critic_spec, dtype=torch.float32).eval().requires_grad_(False)
    shard_fsdp2(teacher, teacher.shard_units(), fsdp)
    enable_gan = gan_cfg is not None
    if enable_gan:
        critic = load_wan_critic(cfg["fake"], cfg.get("apt"), override_spec=critic_spec, dtype=torch.float32).train()
        critic.requires_grad_(True).set_gradient_checkpointing(cfg.get("grad_checkpointing", True))
        shard_fsdp2(critic, critic.shard_units(), fsdp)
        critic_opt = build_adamw(
            [(critic.denoiser.parameters(), cfg["fake_optim"]), (critic.parameters_of_discriminator(), cfg["disc_optim"])]
        )
        trained_critic = critic
    else:
        critic = load_denoiser(cfg["fake"], override_spec=critic_spec, dtype=torch.float32).train()
        critic.requires_grad_(True).set_gradient_checkpointing(cfg.get("grad_checkpointing", True))
        shard_fsdp2(critic, critic.shard_units(), fsdp)
        critic_opt = build_adamw([(critic.parameters(), cfg["fake_optim"])])
        trained_critic = critic
    state = TrainState(
        directory,
        modules={"student": student, "ema": shadow, "critic": trained_critic},
        optimizers={"student": student_opt, "critic": critic_opt},
    )
    pool = open_clip_pool(WAN_FAMILY, cfg["dataset"])
    cursor = ClipWindowCursor(pool, layout, batch_size=cfg["micro_batch_size"], seed=seed, rank=dist.rank())
    encoder = load_text_encoder(WAN_FAMILY, cfg.get("models_dir", "checkpoints"), device=device)
    negative = null_text(encoder, cfg)
    state.meta["gen_updates"] = 0
    if state.resume_if_present():
        saved = torch.load(state.latest_step_dir() / f"rank_{dist.rank():04d}.pt", weights_only=False, map_location="cpu")
        cursor.load_state_dict(saved["cursor"])
    gen_updates = int(state.meta.get("gen_updates", 0))
    if cfg.get("val_before_train", False) and state.step == 0:
        validate_during_training(cfg, shadow, encoder, logger, directory, 0, raw_model=student)
    steps = cfg["training_steps"]
    cam_scale = cfg.get("student_camera_scale", 0.8)
    rehearsal_shift = cfg.get("rehearsal_shift", 0.6)
    max_norm = cfg.get("max_grad_norm", 10.0)
    trunk_grad = bool(trainable_parts - {"head"})
    for step in range(state.step, steps):
        root = Rng(seed).fork(dist.rank(), step)
        rollouts = []
        for micro in range(accum):
            rng = root.fork(micro, "rollout")
            batch = cursor.next_batch(device=device)
            cond = {"text": batch["text"], "null_text": negative, "camera": batch["camera"]}
            student_cond = scaled_camera(cond, cam_scale)
            context = batch["latents"].float()
            with autocast(fsdp):
                tau = torch.cat(
                    [
                        sample_logit_normal_shifted(
                            1,
                            shift=rehearsal_shift,
                            generator=Rng(seed).fork("rehearsal_tau", key).torch_generator(),
                            device=device,
                        )
                        for key in batch["clip_ids"]
                    ]
                )
                context = rehearse_history(student, context, batch["window"], student_cond, tau, rng.fork("history"))
                rollout = rollout_trajectory(student, context, batch["window"], student_cond, cond, unroll, rng.fork("noise"))
            rollouts.append(rollout)

        for micro, rollout in enumerate(rollouts):
            rng = root.fork(micro, "fake")
            stage, time = trajectory_dmd_draw(dmd_cfg, rollout, rng)
            with autocast(fsdp):
                loss, metrics = trajectory_dmd_critic_loss(dmd_cfg, rollout, stage, time, trained_critic, rng)
                (loss / accum).backward()
                logger.add(metrics)
                if gan_cfg is not None:
                    for g_loss, g_metrics in apt_gan_critic_losses(gan_cfg, rollout, stage, trained_critic, rng):
                        (g_loss / accum).backward()
                        logger.add(g_metrics)
        _, norm = clip_and_step(critic_opt, trained_critic.parameters(), max_norm=max_norm)
        logger.add({"critic_grad_norm": norm})

        done = step + 1
        if done % ttur == 0:
            with frozen(trained_critic):
                for micro, rollout in enumerate(rollouts):
                    rng = root.fork(micro, "gen")
                    stage, time = trajectory_dmd_draw(dmd_cfg, rollout, rng)
                    with autocast(fsdp):
                        xt, x0 = replay_trajectory_stage(student, rollout, stage, trunk_grad=trunk_grad)
                        loss, metrics = trajectory_dmd_generator_loss(
                            dmd_cfg, rollout, stage, time, xt, x0, trained_critic, teacher, rng
                        )
                        terms = [loss]
                        logger.add(metrics)
                        if gan_cfg is not None:
                            g_loss, g_metrics = apt_gan_generator_loss(gan_cfg, rollout, stage, x0, trained_critic, rng)
                            terms.append(g_loss)
                            logger.add(g_metrics)
                        (sum(terms) / accum).backward()
            stepped, norm = clip_and_step(student_opt, student.parameters(), max_norm=max_norm)
            if stepped:
                ema.update(student)
                gen_updates += 1
            logger.add({"student_grad_norm": norm})

        stop = should_stop(logger, cfg.get("early_stop_hours"))
        if done % cfg.get("log_interval", 10) == 0 or stop or done == steps:
            logger.flush(done)
        if done % cfg.get("save_interval", 50) == 0 or stop or done == steps:
            export = directory / "exports" / f"step-{done:08d}"
            save_sharded_safetensors(shadow, export / "ema", spec_data=spec)
            save_sharded_safetensors(trained_critic, export / "critic", spec_data=critic_spec)
            state.save(
                done,
                extra_meta={"gen_updates": gen_updates},
                per_rank_state={"cursor": cursor.state_dict()},
            )
        val_interval = cfg.get("val_interval", 50)
        if val_interval and done >= cfg.get("val_start_step", 0) and done % val_interval == 0:
            validate_during_training(cfg, shadow, encoder, logger, directory, done, raw_model=student)
        if stop:
            break
    logger.close()
    return state


run = run_wan_unrolled_trajectory_distribution_matching


if __name__ == "__main__":
    cli(run)
