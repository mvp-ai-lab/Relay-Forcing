# SPDX-License-Identifier: Apache-2.0
"""Frozen native LTX-2.3/2.5 codecs, including the LTX-2.5 diffusion decoder.

Video latents remain in each checkpoint's normalized space. The
official metadata selects the conv or diffusion video decoder, its prediction
type and sampling steps.
"""

from __future__ import annotations

import torch

from .loading import build_component, checkpoint_metadata, device_dtype


def diffusion_decoder():
    """Build the LTX-2.5 single-step x0 architecture for a complete decoder export."""
    from ltx_core.model.video_vae.diffusion_video_decoder import DiffusionVideoDecoder

    return DiffusionVideoDecoder(
        stage_channels=(2048, 1024, 512, 512, 256),
        stage_depths=(4, 6, 4, 2, 8),
        stage_kernels=((3, 7, 7), (3, 7, 7), (3, 5, 5), (3, 5, 5), (11, 11, 11)),
        stage5_kernel=(11, 11, 11),
        default_num_inference_steps=1,
        timestep_scale_multiplier=1000.0,
        model_output_type="x0",
    )


class LTXVideoEncoder(torch.nn.Module):
    stride = (8, 32, 32)
    z_dim = 128

    def __init__(self, checkpoint_path: str, dtype: str = "bfloat16") -> None:
        super().__init__()
        from ltx_core.model.video_vae import VAE_ENCODER_COMFY_KEYS_FILTER, VideoEncoderConfigurator

        self.encoder = build_component(VideoEncoderConfigurator, checkpoint_path, VAE_ENCODER_COMFY_KEYS_FILTER, dtype)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """Normalized ``[B,128,1+(F-1)/8,H/32,W/32]`` from RGB ``[-1,1]``."""
        if pixels.ndim != 5 or pixels.shape[1] != 3:
            raise ValueError("LTX video pixels must be [B,3,F,H,W]")
        if (pixels.shape[2] - 1) % 8 or pixels.shape[3] % 32 or pixels.shape[4] % 32:
            raise ValueError("LTX video needs 1+8k frames and spatial multiples of 32")
        device, dtype = device_dtype(self.encoder)
        return self.encoder(pixels.to(device=device, dtype=dtype))

    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        return self(image.unsqueeze(2))


class LTXVideoDecoder(torch.nn.Module):
    def __init__(self, checkpoint_path: str, dtype: str = "bfloat16", tiled: bool = True) -> None:
        super().__init__()
        from ltx_core.model.video_vae import (
            VideoDecoderConfigurator,
            is_diffusion_video_vae,
            video_decoder_sd_ops_for_checkpoint,
        )

        module_ops = ()
        self.diffusion_tiling_geometry = None
        if is_diffusion_video_vae(checkpoint_path):
            from ltx_core.model.video_vae import diffvae_tiling_geometry_from_vae_config
            from ltx_core.model.video_vae.transformer import DiffVAEMode, build_diffvae_mode_op

            module_ops = (build_diffvae_mode_op(DiffVAEMode.CHUNKED_EAGER, None),)
            self.diffusion_tiling_geometry = diffvae_tiling_geometry_from_vae_config(
                checkpoint_metadata(checkpoint_path)["config"]["vae"],
            )
        self.decoder = build_component(
            VideoDecoderConfigurator,
            checkpoint_path,
            video_decoder_sd_ops_for_checkpoint(checkpoint_path),
            dtype,
            module_ops,
        )
        self.tiled = tiled

    def forward(self, latents: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        """Decode normalized latents to RGB ``[B,3,F,H,W]`` in ``[-1,1]``."""
        from ltx_core.tiling import TileSizeConfig

        device, dtype = device_dtype(self.decoder)
        tiling = TileSizeConfig.default() if self.tiled else None
        if self.tiled and self.diffusion_tiling_geometry is not None:
            from ltx_core.devices import activation_budget_bytes
            from ltx_core.model.video_vae.diffusion_tiling import recommended_decode_tiling_config
            from ltx_core.model.video_vae.transformer import DiffVAEMode

            # DiffVAE needs its own halo/memory-aware layout, as in the native
            # pipeline. ConvVAE's fixed overlap is too small for these kernels.
            scale = self.decoder.video_downscale_factors
            tiling = recommended_decode_tiling_config(
                **self.diffusion_tiling_geometry,
                height=latents.shape[-2] * scale.height,
                width=latents.shape[-1] * scale.width,
                num_frames=(latents.shape[2] - 1) * scale.time + 1,
                mode=DiffVAEMode.CHUNKED_EAGER,
                free_bytes=activation_budget_bytes(device),
                model_bytes=sum(value.numel() * value.element_size() for value in self.decoder.parameters()),
                element_size=torch.finfo(dtype).bits // 8,
            )
        videos = []
        for latent in latents.split(1):
            chunks = self.decoder.decode_video(latent.to(device=device, dtype=dtype), tiling, generator)
            rgb = torch.cat(list(chunks), dim=0).permute(3, 0, 1, 2)
            videos.append(rgb.float().mul(2).sub(1))
        return torch.stack(videos)
