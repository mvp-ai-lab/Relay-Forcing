# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .checkpointing import maybe_checkpoint
from .transformer.adaln import AdaLayerNormSingle
from .transformer.modality import Modality
from .transformer.rope import LTXRopeType, generate_freq_grid_np, precompute_freqs_cis
from .transformer.transformer import VideoTransformerBlock


@dataclass(frozen=True)
class VideoOutput:
    velocity: Tensor | None
    pre_proj: Tensor | None
    taps: tuple[Tensor, ...]
    rope: tuple[Tensor, Tensor]
    timestep: Tensor


class LTXDiT(nn.Module):
    def __init__(
        self,
        *,
        num_attention_heads=32,
        attention_head_dim=128,
        num_layers=48,
        in_channels=128,
        out_channels=128,
        cross_attention_dim=None,
        norm_eps=1e-6,
        timestep_scale_multiplier=1000,
    ):
        super().__init__()
        self.inner_dim = width = num_attention_heads * attention_head_dim
        self.num_attention_heads = num_attention_heads
        self.attention_head_dim = attention_head_dim
        self.timestep_scale_multiplier = timestep_scale_multiplier
        self.gradient_checkpointing = False
        if cross_attention_dim not in (None, width):
            raise ValueError("The LTX-2.3 text connector must project into the trunk width")
        self.patchify_proj = nn.Linear(in_channels, width)
        self.adaln_single = AdaLayerNormSingle(width, 9)
        self.prompt_adaln_single = AdaLayerNormSingle(width, 2)
        self.transformer_blocks = nn.ModuleList(
            VideoTransformerBlock(width, num_attention_heads, attention_head_dim, width, norm_eps)
            for _ in range(num_layers)
        )
        self.scale_shift_table = nn.Parameter(torch.zeros(2, width))
        self.norm_out = nn.LayerNorm(width, eps=norm_eps, elementwise_affine=False)
        self.proj_out = nn.Linear(width, out_channels)

    def set_gradient_checkpointing(self, enabled: bool):
        self.gradient_checkpointing = enabled

    def forward(
        self,
        video: Modality,
        *,
        lengths=None,
        tap_layers: tuple[int, ...] = (),
        return_pre_proj: bool = False,
        stop_after_layer: int | None = None,
        camera_adaln=None,
    ) -> VideoOutput:
        depth = len(self.transformer_blocks) if stop_after_layer is None else stop_after_layer
        if not 1 <= depth <= len(self.transformer_blocks) or any(not 1 <= i <= depth for i in tap_layers):
            raise ValueError("Tap and stop indices must be reachable 1-based block numbers")
        x = self.patchify_proj(video.latent)
        batch, tokens = x.shape[:2]
        lengths = (tokens,) * batch if lengths is None else lengths

        def embed(module, times):
            return [
                v.reshape(batch, -1, v.size(-1))
                for v in module((times * self.timestep_scale_multiplier).flatten(), hidden_dtype=video.latent.dtype)
            ]

        timestep, embedded = embed(self.adaln_single, video.timesteps)
        prompt, _ = embed(self.prompt_adaln_single, video.sigma)
        rope = precompute_freqs_cis(
            video.positions,
            self.inner_dim,
            video.latent.dtype,
            use_middle_indices_grid=True,
            num_attention_heads=self.num_attention_heads,
            rope_type=LTXRopeType.SPLIT,
            freq_grid_generator=generate_freq_grid_np,
        )
        text_lengths = (video.context.size(1),) * batch
        mask = None
        if video.context_mask is not None:
            keep = video.context_mask.bool()
            counts = keep.sum(1)
            if torch.equal(keep, torch.arange(keep.size(1), device=x.device) < counts[:, None]):
                text_lengths = counts.tolist()
            else:
                mask = (keep.long() - 1).to(x.dtype)[:, None, None, :] * torch.finfo(x.dtype).max
        taps = {}
        for number, block in enumerate(self.transformer_blocks, 1):
            camera = camera_adaln[number - 1] if isinstance(camera_adaln, (list, tuple)) else camera_adaln
            x = maybe_checkpoint(
                block,
                x,
                timestep,
                prompt,
                video.context,
                rope,
                lengths,
                text_lengths,
                mask,
                camera,
                enabled=self.gradient_checkpointing,
            )
            if number in tap_layers:
                taps[number] = x
            if number == depth:
                break
        pre_proj = velocity = None
        if stop_after_layer is None:
            shift, scale = (self.scale_shift_table.to(x) + embedded[:, :, None]).unbind(2)
            pre_proj = self.norm_out(x) * (1 + scale) + shift
            velocity = self.proj_out(pre_proj)
        return VideoOutput(
            velocity, pre_proj if return_pre_proj else None, tuple(taps[i] for i in tap_layers), rope, timestep
        )
