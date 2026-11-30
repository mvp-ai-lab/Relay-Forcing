# SPDX-License-Identifier: Apache-2.0
"""Offline LTX-2.3 camera-controlled DiT (Plucker-AdaLN branch) and offline camera pretraining."""

from __future__ import annotations

import math
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from common import dist
from common.checkpoint import TrainState, save_sharded_safetensors
from common.ema import EMA
from common.flow import ddim_step, flow_add_noise, sample_uniform_shifted, trailing_nodes
from common.fsdp import shard_fsdp2
from common.optim import build_adamw, build_cosine_scheduler, clip_and_step
from common.rng import Rng, local_seed
from common.train import autocast, cli, should_stop, start_run
from common.video import read_image, write_video
from models.ltx.dit import LTXDiT
from models.ltx.transformer.modality import Modality
from models.ltx.types import VideoLatentShape
from .infer import LTX_FAMILY, load_camera_track, load_codec, load_text_encoder
from .prepare_data import open_clip_pool


@dataclass(frozen=True)
class LTXVideoTemporalLayout:
    stride: int = 8
    group_frames: int | None = None

    def __post_init__(self):
        if self.stride < 1 or (
            self.group_frames is not None and (self.group_frames < 1 or (self.group_frames - 1) % self.stride)
        ):
            raise ValueError("LTX groups require 1 + stride*k RGB frames")

    @property
    def group_latents(self):
        return None if self.group_frames is None else 1 + (self.group_frames - 1) // self.stride

    def latent_frames(self, pixel_frames: int) -> int:
        if pixel_frames < 1:
            raise ValueError("positive RGB frame count required")
        if self.group_frames is not None:
            if pixel_frames % self.group_frames:
                raise ValueError("independent LTX encoding requires complete RGB groups")
            return pixel_frames // self.group_frames * self.group_latents
        if (pixel_frames - 1) % self.stride:
            raise ValueError("native LTX video requires 1 + stride*k RGB frames")
        return 1 + (pixel_frames - 1) // self.stride

    def pixel_frames(self, latent_frames: int) -> int:
        if latent_frames < 1:
            raise ValueError("positive latent frame count required")
        if self.group_frames is not None:
            if latent_frames % self.group_latents:
                raise ValueError("independent LTX decoding requires complete latent groups")
            return latent_frames // self.group_latents * self.group_frames
        return 1 + (latent_frames - 1) * self.stride

    def pixel_bounds(self, latent_frames: int) -> torch.Tensor:
        """CPU integer [start, end) intervals for every latent, without receptive-field claims."""
        self.pixel_frames(latent_frames)
        return self.frame_bounds(torch.arange(latent_frames))

    def camera_indices(self, pixel_frames: int) -> torch.Tensor:
        return self.pixel_bounds(self.latent_frames(pixel_frames))[:, 0]

    def frame_bounds(self, indices: torch.Tensor) -> torch.Tensor:
        """Absolute RGB frame intervals for arbitrary native latent indices."""
        indices = indices.clamp_min(0)
        offset = 0
        if self.group_latents is not None:
            offset = (indices // self.group_latents) * self.group_frames
            indices = indices % self.group_latents
        bounds = torch.stack((indices, indices + 1), -1)
        return (bounds * self.stride + 1 - self.stride).clamp_min(0) + torch.as_tensor(offset, device=indices.device)[
            ..., None
        ]

    def positions(self, shape, fps: float, spatial_stride=(32, 32), device=None):
        """Per-token physical bounds, preserving one global timeline across groups."""
        from models.ltx.patchifiers import VideoLatentPatchifier

        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("positive finite fps required")
        bounds = VideoLatentPatchifier(1).get_patch_grid_bounds(shape, device=device).clone()
        bounds[:, 0] = self.pixel_bounds(shape.frames).to(bounds).repeat_interleave(shape.height * shape.width, dim=0)
        bounds[:, 1] *= spatial_stride[0]
        bounds[:, 2] *= spatial_stride[1]
        positions = bounds.float()
        positions[:, 0] /= fps
        return positions


def inverse_pose(poses):
    rotation = poses[..., :3, :3].transpose(-1, -2)
    inverse = torch.zeros_like(poses)
    inverse[..., :3, :3] = rotation
    inverse[..., :3, 3] = -torch.einsum("...ij,...j->...i", rotation, poses[..., :3, 3])
    inverse[..., 3, 3] = 1
    return inverse


def clip_camera(camera: dict, frame_indices: torch.Tensor, height: int, width: int):
    """Sample pixel cameras for a full clip and express poses relative to frame 0."""
    c2w, intrinsics, cam_present = camera["c2w"], camera["intrinsics"], camera["present"]
    with torch.autocast(device_type=c2w.device.type, enabled=False):
        rows = torch.arange(frame_indices.size(0), device=frame_indices.device)[:, None]
        poses = c2w[rows, frame_indices].float()
        relative = inverse_pose(c2w[:, :1].float()) @ poses
        relative = torch.where((frame_indices == 0)[..., None, None], torch.eye(4, device=poses.device), relative)
        views = inverse_pose(relative)
        fx, fy, cx, cy = intrinsics[rows, frame_indices].float().unbind(-1)
        k = torch.zeros_like(views[..., :3, :3])
        k[..., 0, 0], k[..., 0, 2] = fx / width, cx / width
        k[..., 1, 1], k[..., 1, 2] = fy / height, cy / height
        k[..., 2, 2] = 1
        present = cam_present[:, None].expand(-1, frame_indices.size(1))
        k = torch.where(present[..., None, None], k, torch.eye(3, device=k.device))
        return views, k, present


@torch.autocast("cuda", enabled=False)
def plucker_rays(
    viewmats: torch.Tensor,
    intrinsics: torch.Tensor,
    latent_shape: Sequence[int],
) -> torch.Tensor:
    """Return ``[B, 6, F, H, W]`` world-space rays at native latent pixel centers."""
    frames, height, width = latent_shape
    if viewmats.ndim != 4 or viewmats.shape[1:] != (frames, 4, 4):
        raise ValueError("viewmats must have shape [B, F, 4, 4] matching latent_shape")
    if intrinsics.shape != (*viewmats.shape[:2], 3, 3):
        raise ValueError("intrinsics must have shape [B, F, 3, 3] matching viewmats")
    dtype = torch.float64 if torch.float64 in (viewmats.dtype, intrinsics.dtype) else torch.float32
    viewmats = viewmats.to(dtype)
    intrinsics = intrinsics.to(dtype)
    rows, columns = torch.meshgrid(
        (torch.arange(height, device=viewmats.device, dtype=dtype) + 0.5) / height,
        (torch.arange(width, device=viewmats.device, dtype=dtype) + 0.5) / width,
        indexing="ij",
    )
    pixels = torch.stack([columns, rows, torch.ones_like(rows)], dim=-1)
    camera_directions = torch.einsum("bfij,hwj->bfhwi", torch.linalg.inv(intrinsics), pixels)
    camera_to_world = viewmats[..., :3, :3].transpose(-1, -2)
    directions = F.normalize(torch.einsum("bfij,bfhwj->bfhwi", camera_to_world, camera_directions), dim=-1)
    origins = -torch.einsum("bfij,bfj->bfi", camera_to_world, viewmats[..., :3, 3])
    moments = torch.linalg.cross(origins[:, :, None, None].expand_as(directions), directions, dim=-1)
    return torch.cat([moments, directions], dim=-1).permute(0, 4, 1, 2, 3).contiguous()


class PluckerAdalnEncoder(nn.Module):
    """Per-pixel Plücker rays -> one normalized feature per video token."""

    init_seed = 1019

    def __init__(self, dim: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(6, 64, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(128, dim, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(dim, dim, 3, padding=1),
        )
        self.norm = nn.RMSNorm(dim, eps=1e-6)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with local_seed(self.init_seed):
            for module in (*self.layers, self.norm):
                if hasattr(module, "reset_parameters"):
                    module.reset_parameters()

    def forward(
        self,
        viewmats: torch.Tensor,
        intrinsics: torch.Tensor,
        latent_shape: Sequence[int],
        *,
        camera_present: torch.Tensor | None = None,
    ) -> torch.Tensor:
        frames, height, width = latent_shape
        rays = plucker_rays(viewmats, intrinsics, (frames, 4 * height, 4 * width))
        if camera_present is not None:
            present = camera_present[:, None] if camera_present.ndim == 1 else camera_present
            rays = torch.where(present[:, None, :, None, None], rays, 0.0)
        rays = rays.transpose(1, 2).flatten(0, 1).to(self.layers[0].weight)
        features = self.norm(self.layers(rays).permute(0, 2, 3, 1))
        return features.reshape(viewmats.size(0), -1, features.size(-1))


class CameraAdalnHead(nn.Linear):
    """Zero-initialized bias-free ``dim -> 4*hidden`` camera adaLN deltas."""

    def __init__(self, dim: int, hidden_size: int):
        super().__init__(dim, 4 * hidden_size, bias=False)

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.weight)


class LTXCameraDiT(LTXDiT):
    """Offline camera-controlled LTX-2.3 DiT with Plucker-AdaLN camera conditioning."""

    def __init__(
        self,
        *,
        stride: int = 8,
        group_frames: int | None = 33,
        camera_adaln_dim: int = 256,
        fps: float = 24.0,
        **dit,
    ):
        super().__init__(**dit)
        self.temporal = LTXVideoTemporalLayout(stride, group_frames)
        self.fps = fps
        self.camera_adaln_encoder = PluckerAdalnEncoder(camera_adaln_dim)
        for block in self.transformer_blocks:
            block.camera_adaln_head = CameraAdalnHead(camera_adaln_dim, self.inner_dim)

    def forward(self, x, t, cond):
        batch, _, num_latents, _, _ = x.shape
        shape = VideoLatentShape.from_torch_shape(x.shape)
        spatial = shape.height * shape.width
        target_frames = torch.arange(num_latents, device=x.device)[None] > 0
        target = target_frames.expand(batch, -1).repeat_interleave(spatial, dim=1)
        text_tokens, text_mask = cond["text"]
        video = Modality(
            x.flatten(2).transpose(1, 2),
            t,
            t[:, None] * target,
            self.temporal.positions(shape, self.fps, device=x.device),
            text_tokens,
            text_mask,
        )
        starts = self.temporal.pixel_bounds(num_latents)[:, 0].to(x.device)[None].expand(batch, -1)
        views, intrinsics, present = clip_camera(cond["camera"], starts, shape.height * 32, shape.width * 32)
        features = self.camera_adaln_encoder(views, intrinsics, shape[2:], camera_present=present)
        output = super().forward(video, camera_adaln=features)
        return (output.velocity * target[..., None]).transpose(1, 2).unflatten(-1, x.shape[2:])

    def parameters_of(self, part: str):
        for name, parameter in self.named_parameters():
            owner = "camera" if "camera_adaln_" in name else "trunk"
            if owner == part:
                yield parameter

    def shard_units(self):
        yield from self.transformer_blocks


def load_ltx_offline_dit(
    path: str | Path,
    *,
    stride: int = 8,
    group_frames: int | None = 33,
    dtype: torch.dtype = torch.float32,
) -> LTXCameraDiT:
    """Load upstream LTX-2.3 DiT weights into LTXCameraDiT and initialize the camera branch."""
    root = Path(path).expanduser()
    weight_file = root if root.is_file() else root / "ltx-2.3-22b-dev.safetensors"
    if not weight_file.exists():
        raise FileNotFoundError(f"Base LTX-2.3 checkpoint not found: {weight_file}")
    with torch.device("meta"):
        model = LTXCameraDiT(stride=stride, group_frames=group_frames)
    expected = model.state_dict()
    with safe_open(weight_file, framework="pt", device="cpu") as handle:
        weights = {}
        for k in handle.keys():
            key = k.removeprefix("model.diffusion_model.").removeprefix("model.")
            if key in expected:
                weights[key] = handle.get_tensor(k)
    missing, unexpected = model.load_state_dict(weights, strict=False, assign=True)
    camera_keys = {k for k in expected if "camera_adaln_" in k}
    if set(missing) != camera_keys or unexpected:
        raise ValueError(
            f"Incomplete base LTX-2.3 coverage: missing={sorted(set(missing) ^ camera_keys)[:8]}, "
            f"unexpected={list(unexpected)[:8]}"
        )
    for module in [model.camera_adaln_encoder, *(b.camera_adaln_head for b in model.transformer_blocks)]:
        module.to_empty(device="cpu").reset_parameters()
    return model.to(dtype=dtype)


def target_mask(mask: torch.Tensor) -> torch.Tensor:
    return mask[:, None, :, None, None]


def target_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    elements = mask.sum(1) * values.size(1) * values.size(3) * values.size(4)
    return values.masked_fill(~target_mask(mask), 0).flatten(1).sum(1) / elements.clamp_min(1)


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    dtype = torch.promote_types(torch.promote_types(pred.dtype, target.dtype), torch.float32)
    error = (pred.to(dtype) - target.to(dtype)).masked_fill(~target_mask(mask), 0)
    return target_mean(error.square(), mask).mean()


def cat_text(items: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    max_t = max(t.shape[1] for t, _ in items)
    toks, masks = [], []
    for t, m in items:
        pad = max_t - t.shape[1]
        toks.append(F.pad(t, (0, 0, 0, pad)) if pad else t)
        masks.append(F.pad(m, (0, pad), value=False) if pad else m)
    return torch.cat(toks, dim=0), torch.cat(masks, dim=0)


def null_text(encoder, cfg: dict[str, Any]):
    with torch.no_grad():
        neg = cfg.get("negative_prompt", "")
        if neg:
            return encoder.encode([neg] * cfg["micro_batch_size"])
        return encoder.null_embedding(cfg["micro_batch_size"])


def _drop_conditions(spec: dict[str, Any], cond: dict[str, Any], rng: Rng) -> dict[str, Any]:
    full = float(spec.get("full", 0.8))
    no_camera = float(spec.get("no_camera", 0.1))
    null = float(spec.get("null", 0.1))
    if min(full, no_camera, null) < 0 or not math.isclose(full + no_camera + null, 1.0):
        raise ValueError("condition probabilities must be nonnegative and sum to one")
    cam = cond["camera"]
    draw = rng.uniform((len(cam["present"]),), device=cam["present"].device)
    tokens, masks = cat_text((cond["text"], cond["null_text"]))
    text_tok, null_tok = tokens.chunk(2)
    text_mask, null_mask = masks.chunk(2)
    keep = draw < full + no_camera
    new_text = (torch.where(keep[:, None, None], text_tok, null_tok), torch.where(keep[:, None], text_mask, null_mask))
    new_cam = {**cam, "present": cam["present"] & (draw < full)}
    return {**cond, "text": new_text, "camera": new_cam}


def _sample_clip_batch(pool, batch_size: int, rng: Rng, device: torch.device) -> dict[str, Any]:
    clips = [pool[i] for i in rng.randint(0, len(pool), (batch_size,)).tolist()]
    latents = torch.stack([c["latents"] for c in clips], dim=0).to(device)
    max_t = max(c["text_tokens"].shape[0] for c in clips)
    text_dim = clips[0]["text_tokens"].shape[1]
    tokens = torch.zeros((batch_size, max_t, text_dim), dtype=clips[0]["text_tokens"].dtype)
    masks = torch.zeros((batch_size, max_t), dtype=torch.bool)
    for row, c in enumerate(clips):
        n = c["text_tokens"].shape[0]
        tokens[row, :n] = c["text_tokens"]
        masks[row, :n] = c["text_mask"]
    c2w = torch.stack([c["c2w"] for c in clips], dim=0).to(device)
    intrinsics = torch.stack([c["intrinsics"] for c in clips], dim=0).to(device)
    present = torch.ones((batch_size,), dtype=torch.bool, device=device)
    return {
        "latents": latents,
        "text": (tokens.to(device), masks.to(device)),
        "camera": {"c2w": c2w, "intrinsics": intrinsics, "present": present},
    }


@torch.no_grad()
def _validate_offline(cfg: dict[str, Any], model: LTXCameraDiT, encoder, directory: Path, step: int) -> None:
    from .infer import load_eval_cases

    cases = load_eval_cases(cfg.get("eval_cases", "projects/relay_forcing/configs/eval/ltx_15s.yaml"))
    device = dist.device()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    codec = load_codec(LTX_FAMILY, cfg.get("models_dir", "checkpoints"), device=device, dtype=dtype)
    nodes = trailing_nodes(25, shift=cfg.get("time_shift", 5.0)).to(device=device, dtype=torch.float32)
    out_root = directory / "validation" / f"step-{step:08d}" / "ema"
    was_training = model.training
    model.eval()
    try:
        for i in range(dist.rank(), len(cases), dist.world_size()):
            case = cases[i]
            image = read_image(case["image_path"], height=case["height"], width=case["width"]).to(device)
            first = codec.encode_image(image)
            track = load_camera_track(
                case["camera_path"],
                num_frames=case["num_frames"],
                height=case["height"],
                width=case["width"],
                calibration_hw=case.get("calibration_hw"),
            )
            camera = {k: v.to(device) for k, v in track.items()}
            text = encoder.encode([case["prompt"]])
            cond = {"text": text, "null_text": encoder.null_embedding(1), "camera": camera}
            num_latents = model.temporal.latent_frames(case["num_frames"])
            noise = Rng(case["seed"]).normal(
                (1, first.size(1), num_latents - 1, first.size(3), first.size(4)), device=device, dtype=first.dtype
            )
            x = torch.cat([first, noise], dim=2).float()
            with autocast(cfg.get("fsdp", {})):
                for t, s in zip(nodes[:-1], nodes[1:]):
                    v = model(x.to(first.dtype), t.expand(1), cond).float()
                    x[:, :, 1:] = ddim_step(x[:, :, 1:], v[:, :, 1:], t.expand(1), s.expand(1))
            decoder = codec.open_seeded_decoder(Rng(case["seed"]).fork("decoder").seed)
            video = decoder.push(x.to(first.dtype))[0]
            write_video(out_root / f"{case['case_id']}.mp4", video, fps=case["fps"])
        dist.barrier()
    finally:
        model.train(was_training)


def run_ltx_offline_dit(cfg: dict[str, Any]):
    """Train the offline LTX-2.3 Plucker-AdaLN camera branch while keeping the base DiT frozen."""
    if cfg["family"] != LTX_FAMILY:
        raise ValueError("train_ltx_offline_dit expects family='ltx-2.3-22b'")
    directory, logger, accum = start_run(cfg)
    device = dist.device()
    fsdp = cfg.get("fsdp", {})
    seed = cfg.get("seed", 20261015)
    net = load_ltx_offline_dit(
        cfg["student"],
        stride=cfg.get("stride", 8),
        group_frames=cfg.get("group_frames", 33),
        dtype=torch.float32,
    ).train()
    for p in net.parameters_of("trunk"):
        p.requires_grad_(False)
    for p in net.parameters_of("camera"):
        p.requires_grad_(True)
    net.set_gradient_checkpointing(cfg.get("grad_checkpointing", True))
    shadow = deepcopy(net).requires_grad_(False)
    shard_fsdp2(net, net.shard_units(), fsdp)
    shard_fsdp2(shadow, shadow.shard_units(), fsdp)
    ema = EMA(shadow, cfg.get("ema_decay", 0.99))
    opt = build_adamw([(net.parameters(), cfg["optim"])])
    schedule = build_cosine_scheduler(opt, cfg["schedule"])
    pool = open_clip_pool(LTX_FAMILY, cfg["dataset"], translation_scale=cfg.get("translation_scale", 1.0))
    encoder = load_text_encoder(LTX_FAMILY, cfg.get("models_dir", "checkpoints"), device=device)
    negative = null_text(encoder, cfg)
    state = TrainState(
        directory, modules={"student": net, "ema": shadow}, optimizers={"student": opt}, schedulers={"lr": schedule}
    )
    state.resume_if_present()
    steps = cfg["training_steps"]
    dropout_cfg = cfg["fitting"]
    for step in range(state.step, steps):
        for micro in range(accum):
            rng = Rng(seed).fork(dist.rank(), step, micro)
            batch = _sample_clip_batch(pool, cfg["micro_batch_size"], rng.fork("batch"), device)
            cond = _drop_conditions(
                dropout_cfg,
                {"text": batch["text"], "null_text": negative, "camera": batch["camera"]},
                rng.fork("condition"),
            )
            clean = batch["latents"].float()
            target_frames = torch.arange(clean.size(2), device=device)[None].expand(len(clean), -1) > 0
            with autocast(fsdp):
                time = sample_uniform_shifted(
                    len(clean),
                    shift=cfg.get("time_shift", 5.0),
                    generator=rng.fork("time").torch_generator(),
                    device=device,
                )
                noise = rng.fork("noise").normal(clean.shape, device=device)
                noisy = torch.where(target_mask(target_frames), flow_add_noise(clean, noise, time), clean)
                loss = masked_mse(net(noisy, time, cond), noise - clean, target_frames)
                (loss / accum).backward()
                logger.add({"velocity": loss.detach().item()})
        stepped, norm = clip_and_step(opt, net.parameters(), max_norm=cfg.get("max_grad_norm", 1.0))
        if stepped:
            schedule.step()
            ema.update(net)
        logger.add({"grad_norm": norm})
        done = step + 1
        stop = should_stop(logger, cfg.get("early_stop_hours"))
        if done % cfg.get("log_interval", 10) == 0 or stop or done == steps:
            logger.flush(done)
        if done % cfg.get("save_interval", 1000) == 0 or stop or done == steps:
            save_sharded_safetensors(shadow, directory / "exports" / f"step-{done:08d}" / "ema")
            state.save(done)
        val_interval = cfg.get("val_interval", 1000)
        if val_interval and done >= cfg.get("val_start_step", 0) and done % val_interval == 0:
            _validate_offline(cfg, shadow, encoder, directory, done)
        if stop:
            break
    logger.close()
    return state


run = run_ltx_offline_dit


if __name__ == "__main__":
    cli(run)
