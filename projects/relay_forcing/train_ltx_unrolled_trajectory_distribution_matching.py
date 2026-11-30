# SPDX-License-Identifier: Apache-2.0
"""Stage 4 (LTX-2.3-22B): Trajectory head, APT discriminator, and unrolled trajectory DMD + APT GAN."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

from common import dist
from common.checkpoint import TrainState, load_sharded_safetensors, save_sharded_safetensors
from common.ema import EMA
from common.flow import ddim_step, flow_to_noise, flow_to_x0, sample_logit_normal_shifted, sample_uniform_shifted
from common.fsdp import shard_fsdp2
from common.optim import build_adamw, clip_and_step
from common.rng import Rng
from common.train import autocast, cli, should_stop, start_run
from models.attention import FlashAttention
from models.ltx.checkpointing import maybe_checkpoint
from models.ltx.transformer.attention import Attention
from models.ltx.transformer.feed_forward import FeedForward
from models.ltx.transformer.rope import apply_split_rotary_emb
from models.ltx.transformer.transformer import rms_norm
from .infer import (
    validate_during_training,
    LTX_FAMILY,
    StreamLayout,
    Unroll,
    Window,
    build_denoiser,
    check_checkpoint_coverage,
    is_relay_checkpoint,
    load_denoiser,
    load_text_encoder,
    read_spec,
)
from .prepare_data import ClipWindowCursor, open_clip_pool
from .train_ltx_bidirectional_relay_continuation import LTXRelayModel, guided_fit_loss
from .train_ltx_homogeneous_dmd import frozen, predict_guided_fit, scaled_camera, score_input, stage_rows
from .train_ltx_offline_dit import masked_mse, null_text, target_mask, target_mean
from .train_ltx_self_history_rehearsal import rehearse_history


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


Rope = tuple[torch.Tensor, torch.Tensor]


def _spatial_rope(values: torch.Tensor, frequencies: Rope) -> torch.Tensor:
    values = values.unsqueeze(0).transpose(1, 2)
    return apply_split_rotary_emb(values, *frequencies).transpose(1, 2).squeeze(0)


class LTXTrajectoryHeadLayer(nn.Module):
    """One FSDP unit with per-slot AdaLN, cross/step attention and native LTX FFN."""

    def __init__(self, hidden_size: int, num_heads: int, head_dim: int, norm_eps=1.0e-6, group_size=16):
        super().__init__()
        self.hidden_size, self.num_heads, self.head_dim = hidden_size, num_heads, head_dim
        self.norm_attention, self.norm_mlp = (nn.RMSNorm(hidden_size, eps=norm_eps) for _ in range(2))
        self.cross_q, self.cross_out = (nn.Linear(hidden_size, hidden_size, bias=False) for _ in range(2))
        self.cross_kv = nn.Linear(hidden_size, 2 * hidden_size, bias=False)
        self.cross_q_norm, self.cross_k_norm = (nn.RMSNorm(head_dim, eps=norm_eps) for _ in range(2))
        self.step_qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.step_out = nn.Linear(hidden_size, hidden_size, bias=False)
        self.step_q_norm, self.step_k_norm = (nn.RMSNorm(head_dim, eps=norm_eps) for _ in range(2))
        self.attention_conv, self.mlp_conv = (StepDynamicConv(hidden_size, group_size) for _ in range(2))
        self.mlp = FeedForward(hidden_size, hidden_size)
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
        key = _spatial_rope(self.cross_k_norm(key.view(-1, heads, width)), context_rope)
        value = value.view(-1, heads, width)
        sa, ca, ga, sm, cm, gm = self.adaln_proj(adaln_input).chunk(6, dim=-1)
        hidden = modulate(self.norm_attention(query), sa, ca, indices).view(physical, slots, dim)
        hidden, finish = self.attention_conv.prepare(hidden)
        q = _spatial_rope(self.cross_q_norm(self.cross_q(hidden.flatten(0, 1)).view(-1, heads, width)), query_rope)
        # Match native LTX attention: the wrapper converts Q/K/V to its BF16
        # kernel dtype and restores the query dtype. The anchor residual stays
        # at its original precision, including FP32 final-AdaLN inputs.
        cross = self.flash(q, key, value, q_lens=q_lens, k_lens=k_lens, dropout_p=0.0, causal=False)
        hidden = hidden + self.cross_out(cross.flatten(1)).view_as(hidden)
        q, key, value = self.step_qkv(hidden.flatten(0, 1)).split(dim, dim=-1)
        q = step_rope(self.step_q_norm(q.view(-1, heads, width)), ordinal_rope)
        key = step_rope(self.step_k_norm(key.view(-1, heads, width)), ordinal_rope)
        q, key, value = (x.view(physical, slots, heads, width).transpose(1, 2) for x in (q, key, value))
        scores = torch.einsum("phsd,phtd->phst", q, key).float()
        weights = torch.softmax(scores * (width**-0.5), dim=-1).to(value.dtype)
        attended = torch.einsum("phst,phtd->phsd", weights, value).transpose(1, 2).reshape(physical * slots, dim)
        hidden = hidden + self.step_out(attended).view_as(hidden)
        query = gated(query, ga, self.attention_conv.finish(hidden, finish).flatten(0, 1), indices)
        hidden = modulate(self.norm_mlp(query), sm, cm, indices).view(physical, slots, dim)
        hidden, finish = self.mlp_conv.prepare(hidden)
        hidden = self.mlp(hidden.flatten(0, 1)).view_as(hidden)
        return gated(query, gm, self.mlp_conv.finish(hidden, finish).flatten(0, 1), indices)

    def forward(self, *args):
        return maybe_checkpoint(self._forward, *args, enabled=self.gradient_checkpointing and self.training)


class LTXTrajectoryHead(nn.Module):
    """Fuse aligned packed video taps, refine k slots, and return only future hidden rows."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        num_layers=7,
        block_size=4,
        num_taps=8,
        norm_eps=1.0e-6,
        group_size=16,
        timestep_scale=1000.0,
    ):
        super().__init__()
        if hidden_size != num_heads * head_dim or block_size < 2 or num_layers < 1:
            raise ValueError("invalid LTX drafter dimensions, block size or depth")
        self.hidden_size, self.block_size, self.num_taps = hidden_size, block_size, num_taps
        self.timestep_scale = float(timestep_scale)
        self.fusion_projection = nn.Linear(num_taps * hidden_size, hidden_size, bias=False)
        self.fusion_norm = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.layers = nn.ModuleList(
            [LTXTrajectoryHeadLayer(hidden_size, num_heads, head_dim, norm_eps, group_size) for _ in range(num_layers)]
        )

    @torch.no_grad()
    def reset_parameters(self, generator: torch.Generator | None = None):
        """Deterministically initialize real CPU parameters and identity residual paths."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=1 / math.sqrt(module.in_features), generator=generator)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.RMSNorm):
                nn.init.ones_(module.weight)
            elif isinstance(module, StepDynamicConv):
                module.base_kernel.zero_()
                module.base_kernel[:, 0].fill_(1.0)
        for layer in self.layers:
            nn.init.zeros_(layer.adaln_proj.weight)
            nn.init.zeros_(layer.adaln_proj.bias)
            nn.init.zeros_(layer.attention_conv.kernel_projection.weight)
            nn.init.zeros_(layer.mlp_conv.kernel_projection.weight)

    def set_gradient_checkpointing(self, enable=True):
        for layer in self.layers:
            layer.gradient_checkpointing = bool(enable)

    def forward(
        self,
        taps: Sequence[torch.Tensor],
        anchor_query,
        context_rope: Rope,
        query_rope: Rope,
        query_sigmas,
        q_lengths,
        k_lengths,
        time_embedder,
    ):
        if len(taps) != self.num_taps:
            raise ValueError("drafter tap count differs from its configured fusion")
        physical, slots, dim = anchor_query.shape[0], self.block_size, self.hidden_size
        if query_sigmas.shape != (physical, slots):
            raise ValueError("every physical query requires one sigma per drafter slot")
        context = self.fusion_norm(self.fusion_projection(torch.cat(tuple(taps), dim=-1)))
        unique, indices = torch.unique(query_sigmas.reshape(-1), return_inverse=True)
        adaln = F.silu(time_embedder(unique * self.timestep_scale, hidden_dtype=anchor_query.dtype)).to(
            anchor_query.dtype
        )
        query = anchor_query[:, None].expand(physical, slots, dim).reshape(-1, dim)
        query_rope = tuple(freq.repeat_interleave(slots, dim=2) for freq in query_rope)
        positions = torch.arange(slots, device=query.device).repeat(physical)
        half = (
            positions.float()[:, None]
            * (
                10000
                ** (
                    -torch.arange(0, self.layers[0].head_dim, 2, device=query.device, dtype=torch.float32)
                    / self.layers[0].head_dim
                )
            )[None]
        )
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
        return query.view(physical, slots, dim)[:, 1:]


class LTXAptDiscriminatorBlock(nn.Module):
    """One LTX-style query-to-C cross-attention and FFN block, with no spatial positional encoding."""

    def __init__(self, hidden_size, heads, head_dim, *, norm_eps=1.0e-6):
        super().__init__()
        self.norm_eps = norm_eps
        self.attention = Attention(
            query_dim=hidden_size, heads=heads, dim_head=head_dim, context_dim=hidden_size, norm_eps=norm_eps
        )
        self.ff = FeedForward(hidden_size, dim_out=hidden_size)
        self.scale_shift_table = nn.Parameter(torch.empty(6, hidden_size))

    def forward(self, query, context, timestep, counts):
        values = self.scale_shift_table[None, None].to(timestep) + timestep[:, None]
        shift_attn, scale_attn, gate_attn, shift_ff, scale_ff, gate_ff = values.unbind(2)
        hidden = rms_norm(query, eps=self.norm_eps) * (1 + scale_attn) + shift_attn
        hidden = self.attention(
            hidden,
            context=rms_norm(context, eps=self.norm_eps),
            query_lengths=[query.size(1)] * query.size(0),
            key_lengths=counts,
        )
        query = query + hidden * gate_attn
        hidden = rms_norm(query, eps=self.norm_eps) * (1 + scale_ff) + shift_ff
        return query + self.ff(hidden) * gate_ff


class LTXAptDiscriminator(nn.Module):
    """One window logit from one or more configurable 1-based taps and learned queries."""

    def __init__(self, hidden_size, heads, head_dim, taps, *, num_queries=1, norm_eps=1.0e-6, seed=1028):
        super().__init__()
        self.taps = tuple(taps)
        if (
            not self.taps
            or tuple(sorted(set(self.taps))) != self.taps
            or any(not isinstance(tap, int) or isinstance(tap, bool) or tap < 1 for tap in self.taps)
        ):
            raise ValueError("APT discriminator taps must be increasing, unique positive 1-based indices")
        if not isinstance(num_queries, int) or isinstance(num_queries, bool) or num_queries < 1:
            raise ValueError("APT num_queries must be a positive integer")
        self.hidden_size, self.num_queries, self.seed = hidden_size, num_queries, int(seed)
        self.queries = nn.ParameterList([nn.Parameter(torch.empty(num_queries, hidden_size)) for _ in self.taps])
        self.blocks = nn.ModuleList(
            [LTXAptDiscriminatorBlock(hidden_size, heads, head_dim, norm_eps=norm_eps) for _ in self.taps]
        )
        width = len(self.taps) * num_queries * hidden_size
        self.final_norm = nn.LayerNorm(width, eps=norm_eps)
        self.logit = nn.Linear(width, 1)
        self._enable_gradient_checkpointing = False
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
            elif isinstance(module, (nn.RMSNorm, nn.LayerNorm)) and module.weight is not None:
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

    def set_gradient_checkpointing(self, enable):
        self._enable_gradient_checkpointing = bool(enable)

    def forward(self, features, timesteps, current_mask, lengths):
        if len(features) != len(self.taps) or len(timesteps) != len(self.taps):
            raise ValueError("APT features/timesteps must match configured taps")
        batch, tokens = features[0].shape[:2]
        if current_mask.shape != (batch, tokens) or current_mask.dtype != torch.bool:
            raise ValueError("APT current mask must be boolean [B,N]")
        valid = (
            torch.arange(tokens, device=current_mask.device)[None]
            < current_mask.new_tensor(lengths, dtype=torch.long)[:, None]
        )
        mask = current_mask & valid
        counts = mask.sum(1).tolist()
        if any(count == 0 for count in counts):
            raise ValueError("every APT discriminator window requires current tokens")
        first = mask.long().argmax(1)
        rows = torch.arange(batch, device=mask.device)
        outputs = []
        for index, (feature, time, block) in enumerate(zip(features, timesteps, self.blocks, strict=True)):
            if feature.shape != (batch, tokens, self.hidden_size):
                raise ValueError("all APT tap features must have matching [B,N,D] geometry")
            context = pad_sequence(
                [row[selected] for row, selected in zip(feature, mask, strict=True)], batch_first=True
            )
            # C has one GAN timestep per sample; history times never modulate a query.
            time = time[:, 0] if time.size(1) == 1 else time[rows, first]
            time = time.unflatten(-1, (-1, self.hidden_size))[:, :6]
            query = self.queries[index][None].expand(batch, -1, -1)
            output = maybe_checkpoint(block, query, context, time, counts, enabled=self._enable_gradient_checkpointing)
            outputs.append(output.flatten(1))
        joined = torch.cat(outputs, dim=1)
        return self.logit(self.final_norm(joined)).squeeze(-1)


# 95th-percentile trajectory translation radius (max_i ||c_i - c_0||_2 over latent
# representative camera frames, in distilled student units = raw training data x 0.8)
# measured across the 10,080 15s LTX training clips. Because LTX windows rebase poses to
# the latest history frame, clamping inference trajectories whose radius exceeds this
# bound (s = min(1, R_p95 / R)) keeps sink-to-current offsets within the distilled
# student's training distribution on 60s rollouts while leaving all 15s SANA-WM-Bench
# trajectories (max R = 11.14) untouched.
LTX_CAMERA_RADIUS_P95 = 14.32087952865518


class LTXTrajectoryRelayModel(LTXRelayModel):
    """LTXRelayModel equipped with a multi-step trajectory head (Stage 4 / 1.58 NFE inference)."""

    def __init__(
        self,
        spec: dict | None = None,
        *,
        camera_adaln_dim=256,
        fps=24.0,
        camera_radius_limit: float | None = LTX_CAMERA_RADIUS_P95,
        **dit,
    ):
        default_spec = {
            "family": LTX_FAMILY,
            "head": {"type": "parallel", "layers": 7, "taps": [1, 7, 13, 19, 25, 31, 37, 43], "group_size": 16, "seed": 1019},
            "layout": {"sink": 1, "recent": 2, "chunk": 3, "stride": 8, "group_latents": 5},
            "unroll": {"anchors": 1, "slots": 8, "shift": 5.0},
            "context_mode": "relay",
        }
        super().__init__(spec or default_spec, camera_adaln_dim=camera_adaln_dim, fps=fps, **dit)
        self.camera_radius_limit = camera_radius_limit
        self.drafter = None
        head = self.spec.get("head")
        if self.unroll.slots > 1 and head is None:
            raise ValueError("unroll.slots > 1 requires a trajectory head")
        if head is not None:
            if head.get("type", "parallel") != "parallel" or not (
                head.get("step_attention", True) and head.get("two_tap_conv", True)
            ):
                raise ValueError("LTX requires a parallel head with step attention and two-tap convolution")
            taps = tuple(head["taps"])
            if max(taps) > len(self.transformer_blocks):
                raise ValueError("Trajectory head tap exceeds trunk depth")
            self.drafter = LTXTrajectoryHead(
                self.inner_dim,
                self.num_attention_heads,
                self.attention_head_dim,
                num_layers=head["layers"],
                block_size=self.unroll.slots,
                num_taps=len(taps),
                norm_eps=self.norm_out.eps,
                group_size=head.get("group_size", 16),
                timestep_scale=self.timestep_scale_multiplier,
            )
            device = self.drafter.fusion_projection.weight.device
            if device.type != "meta":
                self.drafter.reset_parameters(torch.Generator(device=device).manual_seed(head.get("seed", 1019)))

    def _camera_radius_indices(self, num_frames: int, device: torch.device) -> torch.Tensor:
        if self.temporal.group_frames is not None:
            groups = (num_frames + self.temporal.group_frames - 1) // self.temporal.group_frames
            n_latents = groups * self.temporal.group_latents
        else:
            n_latents = 1 + (num_frames - 1) // self.temporal.stride
        indices = self.temporal.frame_bounds(torch.arange(n_latents, device=device))[..., 0]
        return indices[indices < num_frames]

    def clamp_camera_radius(self, camera: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Clamp inference camera translations so max distance from frame 0 stays within ``camera_radius_limit``.

        Rotations, intrinsics, and frame 0's origin are preserved. Trajectories already within the
        training p95 radius (including all 15s SANA-WM-Bench clips) are returned unchanged.
        """
        if self.camera_radius_limit is None:
            return camera
        c2w = camera["c2w"]
        if c2w.shape[1] <= 1:
            return camera
        with torch.autocast(device_type=c2w.device.type, enabled=False):
            indices = self._camera_radius_indices(c2w.shape[1], c2w.device)
            centres = c2w[:, indices, :3, 3].double()
            radius = (centres - centres[:, :1]).norm(dim=-1).amax(dim=-1)
            over = radius > self.camera_radius_limit * (1.0 + 1e-5)
            if not over.any():
                return camera
            scale = torch.where(over, self.camera_radius_limit / radius.clamp_min(1e-8), torch.ones_like(radius))
            c2w_clamped = c2w.clone()
            origin = c2w_clamped[:, :1, :3, 3].double()
            translations = c2w_clamped[:, :, :3, 3].double()
            c2w_clamped[:, :, :3, 3] = (origin + (translations - origin) * scale[:, None, None]).to(c2w.dtype)
        return {**camera, "c2w": c2w_clamped}

    def parameters_of(self, part: str):
        if part == "head":
            if self.drafter is not None:
                yield from self.drafter.parameters()
            return
        for name, parameter in self.named_parameters():
            if name.startswith("drafter."):
                continue
            owner = "camera" if "camera_adaln_" in name else "trunk"
            if owner == part:
                yield parameter

    def shard_units(self):
        yield from self.transformer_blocks
        if self.drafter is not None:
            yield from self.drafter.layers

    def set_gradient_checkpointing(self, enabled: bool):
        super().set_gradient_checkpointing(enabled)
        if self.drafter is not None:
            self.drafter.set_gradient_checkpointing(enabled)

    def predict_slots(self, x, slot_times, window, cond, *, trunk_grad: bool):
        return self(x, slot_times.expand(x.size(0), -1), window, cond, trunk_grad=trunk_grad)

    def forward(self, x, times, window, cond, *, trunk_grad=True):
        if times.ndim == 1 or self.drafter is None:
            t = times[:, 0] if times.ndim == 2 else times
            with nullcontext() if trunk_grad else torch.no_grad():
                velocity = super().forward(x, t, window, cond)
            return velocity[:, None] if times.ndim == 2 else velocity
        slot_times = times
        if slot_times.shape != (x.size(0), self.unroll.slots):
            raise ValueError("slot_times must contain one time per sample and trajectory slot")
        with nullcontext() if trunk_grad else torch.no_grad():
            out, target, lengths = self._window_forward(
                x, slot_times[:, 0], window, cond, tap_layers=tuple(self.spec["head"]["taps"]), return_pre_proj=True
            )
        valid = torch.arange(target.size(1), device=x.device) < torch.tensor(lengths, device=x.device)[:, None]
        counts = target.sum(1, dtype=torch.int32)
        if (counts == 0).any():
            raise ValueError("Every trajectory requires at least one target token")

        def pack_rope(mask):
            return tuple(freq.transpose(1, 2)[mask].transpose(0, 1)[None] for freq in out.rope)

        def embed(times, hidden_dtype):
            with nullcontext() if trunk_grad else torch.no_grad():
                return self.adaln_single.emb(times, hidden_dtype=hidden_dtype)

        future = self.drafter(
            [tap[valid] for tap in out.taps],
            out.pre_proj[target],
            pack_rope(valid),
            pack_rope(target),
            slot_times.repeat_interleave(counts.long(), dim=0),
            counts,
            torch.tensor(lengths, dtype=torch.int32, device=x.device),
            embed,
        )
        velocity = (
            self.proj_out(future)
            if trunk_grad
            else F.linear(future, self.proj_out.weight.detach(), self.proj_out.bias.detach())
        )
        slots = out.velocity.new_zeros((*target.shape, slot_times.size(1), velocity.size(-1)))
        slots[target] = torch.cat((out.velocity[target][:, None], velocity), dim=1)
        return slots.permute(0, 2, 3, 1).unflatten(-1, x.shape[2:])


class LTXCritic(nn.Module):
    def __init__(self, denoiser: LTXRelayModel, taps: tuple[int, ...] = (24,), **options):
        super().__init__()
        if max(taps) > len(denoiser.transformer_blocks):
            raise ValueError("APT tap exceeds trunk depth")
        self.denoiser = denoiser
        self.discriminator_heads = LTXAptDiscriminator(
            denoiser.inner_dim, denoiser.num_attention_heads, denoiser.attention_head_dim, taps, **options
        )

    def logits(self, x, t, window, cond):
        return self(x, t, window, cond, mode="logits")

    def forward(self, x, t, window, cond, *, mode: Literal["anchor", "logits"] = "anchor"):
        if mode == "anchor":
            return self.denoiser(x, t, window, cond)
        if mode != "logits":
            raise ValueError(f"Unknown LTXCritic mode: {mode!r}")
        taps = self.discriminator_heads.taps
        out, target, lengths = self.denoiser._window_forward(
            x, t, window, cond, tap_layers=taps, stop_after_layer=max(taps)
        )
        self.discriminator_heads.set_gradient_checkpointing(self.denoiser.gradient_checkpointing)
        return self.discriminator_heads(out.taps, (out.timestep,) * len(taps), target, lengths)

    def parameters_of_discriminator(self):
        return self.discriminator_heads.parameters()

    def shard_units(self):
        yield from self.denoiser.shard_units()
        yield self.discriminator_heads

    def set_gradient_checkpointing(self, enabled: bool):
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


def load_ltx_trajectory_student(
    path: str | Path,
    spec: dict[str, Any],
    *,
    initialize_head: bool,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
):
    """Load an LTX Stage 3 (or Stage 4) denoiser, optionally attaching a freshly initialized trajectory head."""
    if not initialize_head:
        return load_denoiser(path, device=device, dtype=dtype, override_spec=spec)
    root = Path(path).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"Student checkpoint not found: {root}")
    model = build_denoiser(spec, device="meta")
    missing, unexpected = load_sharded_safetensors(model, root, dtype=dtype, strict=False)
    check_checkpoint_coverage(missing, unexpected, {k for k in model.state_dict() if k.startswith("drafter.")})
    seed = spec["head"].get("seed", 1019)
    model.drafter.to_empty(device="cpu").reset_parameters(torch.Generator().manual_seed(seed))
    return model.to(device=device, dtype=dtype)


def load_ltx_critic(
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
        model = LTXCritic(trunk, taps) if taps else LTXCritic(trunk)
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
        velocities = net.predict_slots(x, nodes[:, :-1], window, student_cond, trunk_grad=False).float()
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
    velocities = net.predict_slots(x, nodes[:, :-1], rollout["window"], rollout["student_cond"], trunk_grad=trunk_grad).float()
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
    nodes = rollout["unroll"].nodes(device=device)
    stage = (nodes[:-1] > time[:, None]).sum(1).sub(1).clamp_min(0)
    return stage, time.clamp(nodes[stage + 1], torch.nextafter(nodes[stage], nodes[stage + 1]))


def trajectory_dmd_critic_losses(
    dmd_cfg: dict[str, Any], rollout: dict[str, Any], stage: Tensor, time: Tensor, critic
) -> Iterator[tuple[Tensor, dict[str, float]]]:
    with torch.no_grad():
        x0 = stage_rows(rollout["x0s"], stage)
        noise = flow_to_noise(stage_rows(rollout["xts"], stage), x0, rollout["unroll"].nodes(device=x0.device)[stage])
        noisy = score_input(rollout, x0, noise, time)
    yield from guided_fit_loss(dmd_cfg["fake"], critic, noisy, time, noise - x0, rollout["window"], rollout["critic_cond"])


def trajectory_dmd_generator_loss(
    dmd_cfg: dict[str, Any],
    rollout: dict[str, Any],
    stage: Tensor,
    time: Tensor,
    xt: Tensor,
    x0: Tensor,
    critic,
    teacher,
) -> tuple[Tensor, dict[str, float]]:
    w, cond = rollout["window"], rollout["critic_cond"]
    with torch.no_grad():
        noise = flow_to_noise(xt, x0, rollout["unroll"].nodes(device=xt.device)[stage])
        noisy = score_input(rollout, x0, noise, time)
        fake_v = predict_guided_fit(dmd_cfg["fake"], critic, noisy, time, w, cond)
        real_v = teacher(noisy, time, w, cond).float()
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
    fake = stage_rows(rollout["x0s"], fake_stage)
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


def run_ltx_unrolled_trajectory_distribution_matching(cfg: dict[str, Any]):
    """Train Stage 4 LTX-2.3-22B unrolled trajectory DMD with trajectory head and APT GAN."""
    if cfg["family"] != LTX_FAMILY:
        raise ValueError(f"Expected family={LTX_FAMILY!r}, got {cfg['family']!r}")
    objectives = cfg["objectives"]
    dmd_cfg = next(obj for obj in objectives if obj["type"] == "dmd")
    gan_cfg = next(obj for obj in objectives if obj["type"] == "apt_gan")
    ttur = cfg.get("critic_steps_per_gen", 5)
    if ttur < 1:
        raise ValueError("critic_steps_per_gen must be positive")

    directory, logger, accum = start_run(cfg)
    device = dist.device()
    fsdp = cfg.get("fsdp", {})
    seed = cfg.get("seed", 20261017)
    layout = StreamLayout(**cfg["layout"])
    unroll = Unroll(**cfg["unroll"])
    spec = {
        "family": LTX_FAMILY,
        "head": cfg["head"],
        "layout": cfg["layout"],
        "unroll": cfg["unroll"],
        "context_mode": "relay",
    }
    critic_spec = {
        "family": LTX_FAMILY,
        "layout": cfg["layout"],
        "unroll": {"anchors": 4, "shift": 5.0},
        "context_mode": "relay",
    }
    student = load_ltx_trajectory_student(
        cfg["student"],
        spec,
        initialize_head=bool(cfg.get("initialize_head", True)),
        dtype=torch.float32,
    ).train()
    trainable_parts = set(cfg["trainable_parts"])
    all_parts = ("trunk", "camera", "head")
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
    critic = load_ltx_critic(cfg["fake"], cfg["apt"], override_spec=critic_spec, dtype=torch.float32).train()
    critic.requires_grad_(True).set_gradient_checkpointing(cfg.get("grad_checkpointing", True))
    shard_fsdp2(critic, critic.shard_units(), fsdp)
    critic_opt = build_adamw(
        [(critic.denoiser.parameters(), cfg["fake_optim"]), (critic.parameters_of_discriminator(), cfg["disc_optim"])]
    )
    state = TrainState(
        directory,
        modules={"student": student, "ema": shadow, "critic": critic},
        optimizers={"student": student_opt, "critic": critic_opt},
    )
    pool = open_clip_pool(LTX_FAMILY, cfg["dataset"])
    cursor = ClipWindowCursor(pool, layout, batch_size=cfg["micro_batch_size"], seed=seed, rank=dist.rank())
    encoder = load_text_encoder(LTX_FAMILY, cfg.get("models_dir", "checkpoints"), device=device)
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
                for loss, metrics in trajectory_dmd_critic_losses(dmd_cfg, rollout, stage, time, critic):
                    (loss / accum).backward()
                    logger.add(metrics)
                for loss, metrics in apt_gan_critic_losses(gan_cfg, rollout, stage, critic, rng):
                    (loss / accum).backward()
                    logger.add(metrics)
        _, norm = clip_and_step(critic_opt, critic.parameters(), max_norm=max_norm)
        logger.add({"critic_grad_norm": norm})

        done = step + 1
        if done % ttur == 0:
            with frozen(critic):
                for micro, rollout in enumerate(rollouts):
                    rng = root.fork(micro, "gen")
                    stage, time = trajectory_dmd_draw(dmd_cfg, rollout, rng)
                    with autocast(fsdp):
                        xt, x0 = replay_trajectory_stage(student, rollout, stage, trunk_grad=trunk_grad)
                        loss, metrics = trajectory_dmd_generator_loss(
                            dmd_cfg, rollout, stage, time, xt, x0, critic, teacher
                        )
                        g_loss, g_metrics = apt_gan_generator_loss(gan_cfg, rollout, stage, x0, critic, rng)
                        ((loss + g_loss) / accum).backward()
                        logger.add(metrics)
                        logger.add(g_metrics)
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
            save_sharded_safetensors(critic, export / "critic", spec_data=critic_spec)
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


run = run_ltx_unrolled_trajectory_distribution_matching


if __name__ == "__main__":
    cli(run)
