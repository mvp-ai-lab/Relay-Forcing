# SPDX-License-Identifier: Apache-2.0
"""Stage 1 (LTX-2.3-22B): Bidirectional relay continuation with guided-fit velocity loss and rank-384 LoRA."""

from __future__ import annotations

import math
from collections.abc import Iterator
from copy import deepcopy
from typing import Any

import torch
from safetensors import safe_open
from torch import Tensor, nn

from common import dist
from common.checkpoint import TrainState, save_sharded_safetensors
from common.ema import EMA
from common.flow import flow_add_noise, sample_uniform_shifted
from common.fsdp import shard_fsdp2
from common.optim import build_adamw, build_cosine_scheduler, clip_and_step
from common.rng import Rng
from common.train import autocast, cli, should_stop, start_run
from models.ltx.transformer.modality import Modality
from models.ltx.types import VideoLatentShape
from .infer import LTX_FAMILY, StreamLayout, Unroll, Window, load_denoiser, load_text_encoder, validate_during_training
from .prepare_data import ClipWindowCursor, open_clip_pool
from .train_ltx_offline_dit import (
    LTXCameraDiT,
    LTXVideoTemporalLayout,
    inverse_pose,
    null_text,
    target_mask,
    target_mean,
)


def local_bounds(temporal: LTXVideoTemporalLayout, indices: torch.Tensor) -> torch.Tensor:
    durations = temporal.frame_bounds(indices).diff(dim=-1).squeeze(-1) * (indices >= 0)
    ends = durations.cumsum(-1)
    return torch.stack((ends - durations, ends), -1)


def window_positions(temporal: LTXVideoTemporalLayout, shape, indices: torch.Tensor, fps: float) -> torch.Tensor:
    from models.ltx.patchifiers import VideoLatentPatchifier

    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Window fps must be finite and positive")
    bounds = VideoLatentPatchifier(1).get_patch_grid_bounds(shape, device=indices.device).float()
    bounds[:, 0] = local_bounds(temporal, indices).repeat_interleave(shape.height * shape.width, dim=1) / fps
    bounds[:, 1:] *= 32
    return bounds


def window_camera(camera: dict, window: Window, frame_indices: torch.Tensor, height: int, width: int):
    """Sample pixel cameras, convert calibration to unit coordinates, and rebase to latest history."""
    c2w, intrinsics, cam_present = camera["c2w"], camera["intrinsics"], camera["present"]
    with torch.autocast(device_type=c2w.device.type, enabled=False):
        rows = torch.arange(frame_indices.size(0), device=frame_indices.device)[:, None]
        poses = c2w[rows, frame_indices].float()
        relative = inverse_pose(c2w[:, :1].float()) @ poses
        relative = torch.where((frame_indices == 0)[..., None, None], torch.eye(4, device=poses.device), relative)
        views = inverse_pose(relative)
        slots = torch.arange(window.indices.size(1), device=views.device)[None]
        latest = torch.where(window.history, slots, -1).amax(1)
        latest = torch.where(latest >= 0, latest, window.valid.sum(1) - 1)
        views = views @ torch.linalg.inv(views[rows[:, 0], latest])[:, None]
        fx, fy, cx, cy = intrinsics[rows, frame_indices].float().unbind(-1)
        k = torch.zeros_like(views[..., :3, :3])
        k[..., 0, 0], k[..., 0, 2] = fx / width, cx / width
        k[..., 1, 1], k[..., 1, 2] = fy / height, cy / height
        k[..., 2, 2] = 1
        present = cam_present[:, None] & (window.target | (window.indices == 0) | (slots == latest[:, None]))
        k = torch.where(present[..., None, None], k, torch.eye(3, device=k.device))
        return views, k, present


class LTXRelayModel(LTXCameraDiT):
    """Sliding-window bidirectional relay DiT built on top of offline LTXCameraDiT."""

    def __init__(self, spec: dict | None = None, *, camera_adaln_dim: int = 256, fps: float = 24.0, **dit):
        self.spec = spec or {
            "family": LTX_FAMILY,
            "layout": {"sink": 1, "recent": 2, "chunk": 3, "stride": 8, "group_latents": 5},
            "unroll": {"anchors": 25, "shift": 5.0},
            "context_mode": "relay",
        }
        if self.spec["family"] != LTX_FAMILY:
            raise ValueError("Expected an LTX model specification")
        self.layout = StreamLayout(**self.spec["layout"])
        self.unroll = Unroll(**self.spec.get("unroll", {"anchors": 25, "shift": 5.0}))
        super().__init__(
            stride=self.layout.stride,
            group_frames=self.layout.group_frames,
            camera_adaln_dim=camera_adaln_dim,
            fps=fps,
            **dit,
        )

    def _window_forward(self, x, t, window, cond, **options):
        shape = VideoLatentShape.from_torch_shape(x.shape)
        spatial = shape.height * shape.width
        target = window.target.repeat_interleave(spatial, dim=1)
        lengths = tuple(n * spatial for n in window.lengths)
        text_tokens, text_mask = cond["text"]
        video = Modality(
            x.flatten(2).transpose(1, 2),
            t,
            t[:, None] * target,
            window_positions(self.temporal, shape, window.indices, self.fps),
            text_tokens,
            text_mask,
        )
        starts = self.temporal.frame_bounds(window.indices)[..., 0]
        views, intrinsics, present = window_camera(cond["camera"], window, starts, shape.height * 32, shape.width * 32)
        features = self.camera_adaln_encoder(views, intrinsics, shape[2:], camera_present=present)
        output = super(LTXCameraDiT, self).forward(video, lengths=lengths, camera_adaln=features, **options)
        return output, target, lengths

    def forward(self, x, t, window, cond):
        output, target, _ = self._window_forward(x, t, window, cond)
        return (output.velocity * target[..., None]).transpose(1, 2).unflatten(-1, x.shape[2:])


def without_camera(cond: dict[str, Any]) -> dict[str, Any]:
    cam = cond["camera"]
    return {
        **cond,
        "camera": {"c2w": cam["c2w"], "intrinsics": cam["intrinsics"], "present": torch.zeros_like(cam["present"])},
    }


def without_text(cond: dict[str, Any]) -> dict[str, Any]:
    return {**cond, "text": cond["null_text"]}


def guidance_branches(cond: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    text_only = without_camera(cond)
    return without_text(text_only), text_only, cond


def guided_fit_weights(spec: dict[str, Any], cond: dict[str, Any]):
    text = cond["text"][1].any(1)
    camera = cond["camera"]["present"]
    zeros = torch.zeros_like(text, dtype=torch.float32)
    a, b = 1.0 / float(spec["text"]), 1.0 / float(spec["camera"])
    w0, w1, wf = spec.get("weights", (0.1, 0.5, 1.0))
    return (
        (1.0, (), text * w0 + (~text & camera) * (w0 + w1)),
        (a, (1 - a,), (text & camera) * w1),
        (
            torch.where(camera, b, torch.where(text, a, 1.0)),
            (torch.where(text, 1 - a, torch.where(camera, 1 - b, zeros)), (text & camera) * (a - b)),
            wf,
        ),
    )


def combine_guided(raw: Tensor, own, coefficients, anchors) -> Tensor:
    def column(weight):
        return torch.as_tensor(weight, device=raw.device, dtype=torch.float32).reshape(-1, 1, 1, 1, 1)

    value = column(own) * raw.float()
    for coefficient, anchor in zip(coefficients, anchors):
        value = value + column(coefficient) * anchor.detach().float()
    return value


def guided_fit_loss(
    fitting: dict[str, Any],
    net,
    x_t: Tensor,
    t: Tensor,
    target_v: Tensor,
    window: Window,
    cond: dict[str, Any],
) -> Iterator[tuple[Tensor, dict[str, float]]]:
    anchors = []
    for name, branch, (own, coeff, weight) in zip(
        ("null", "text", "full"), guidance_branches(cond), guided_fit_weights(fitting, cond)
    ):
        raw = net(x_t, t, window, branch)
        fitted = combine_guided(raw, own, coeff, anchors)
        anchors.append(raw.detach())
        error = (fitted - target_v.float()).masked_fill(~target_mask(window.target), 0)
        loss = (weight * target_mean(error.square(), window.target)).mean()
        yield loss, {f"velocity/{name}": loss.detach().item()}


def select_parts(net, parts):
    allowed = set(parts)
    for part in ("trunk", "camera"):
        for p in net.parameters_of(part):
            p.requires_grad_(part in allowed)


@torch.no_grad()
def install_lora(net, rank: int, source=None):
    from peft import LoraConfig, inject_adapter_in_model

    if source is None:
        targets = [
            name
            for name, mod in net.named_modules()
            if isinstance(mod, nn.Linear) and name.startswith("transformer_blocks.") and "camera" not in name
        ]
        inject_adapter_in_model(LoraConfig(r=rank, lora_alpha=rank, target_modules=targets, bias="none"), net)
        return
    with safe_open(source, framework="pt", device="cpu") as weights:
        entries, ranks = {}, {}
        for key in weights.keys():
            if not key.endswith(".lora_A.weight"):
                continue
            prefix = key.removesuffix(".lora_A.weight")
            name = prefix.removeprefix("model.diffusion_model.").removeprefix("diffusion_model.")
            if any("audio" in part or part.startswith("av_ca_") for part in name.split(".")):
                continue
            down = weights.get_tensor(key)
            if down.size(0) > rank:
                raise ValueError(f"{name} factor rank exceeds configured rank {rank}")
            entries[name] = (down, weights.get_tensor(prefix + ".lora_B.weight"))
            ranks[name] = down.size(0)
    lora_cfg = LoraConfig(
        r=rank, lora_alpha=rank, rank_pattern=ranks, alpha_pattern=ranks, target_modules=list(ranks), bias="none"
    )
    inject_adapter_in_model(lora_cfg, net)
    for name, (down, up) in entries.items():
        layer = net.get_submodule(name)
        layer.lora_A["default"].weight.copy_(down)
        layer.lora_B["default"].weight.copy_(up)


def export_lora_merged(net, directory):
    from peft.tuners.lora import Linear as PeftLoraLinear

    def _full_cpu(tensor):
        return (tensor.full_tensor() if hasattr(tensor, "full_tensor") else tensor).cpu().float()

    def merge_lora(module, state, prefix, metadata):
        for name, layer in module.named_modules():
            if isinstance(layer, PeftLoraLinear):
                weight = _full_cpu(state.pop(f"{name}.base_layer.weight"))
                up = _full_cpu(state.pop(f"{name}.lora_B.default.weight"))
                down = _full_cpu(state.pop(f"{name}.lora_A.default.weight"))
                state[f"{name}.weight"] = weight + up @ down
                b_key = f"{name}.base_layer.bias"
                if b_key in state:
                    state[f"{name}.bias"] = state.pop(b_key)

    hook = net.register_state_dict_post_hook(merge_lora)
    try:
        save_sharded_safetensors(net, directory, spec_data=net.spec)
    finally:
        hook.remove()


def run_ltx_bidirectional_relay_continuation(cfg: dict[str, Any]):
    """Train Stage 1 LTX-2.3-22B bidirectional relay continuation (camera + rank-384 LoRA, guided-fit)."""
    if cfg["family"] != LTX_FAMILY:
        raise ValueError(f"Expected family={LTX_FAMILY!r}, got {cfg['family']!r}")
    directory, logger, accum = start_run(cfg)
    device = dist.device()
    fsdp = cfg.get("fsdp", {})
    seed = cfg.get("seed", 20261017)
    layout = StreamLayout(**cfg["layout"])
    spec = {
        "family": LTX_FAMILY,
        "layout": cfg["layout"],
        "unroll": {"anchors": 25, "shift": 5.0},
        "context_mode": "relay",
    }
    net = load_denoiser(cfg["student"], override_spec=spec, dtype=torch.float32).train()
    select_parts(net, cfg["trainable_parts"])
    install_lora(net, cfg["lora_rank"], cfg.get("lora_base"))
    net.set_gradient_checkpointing(cfg.get("grad_checkpointing", True))
    shadow = deepcopy(net).requires_grad_(False)
    shard_fsdp2(net, net.shard_units(), fsdp)
    shard_fsdp2(shadow, shadow.shard_units(), fsdp)
    ema = EMA(shadow, cfg.get("ema_decay", 0.99))
    opt = build_adamw([(net.parameters(), cfg["optim"])])
    schedule = build_cosine_scheduler(opt, cfg["schedule"])
    pool = open_clip_pool(LTX_FAMILY, cfg["dataset"], translation_scale=cfg.get("translation_scale", 1.0))
    cursor = ClipWindowCursor(
        pool,
        layout,
        batch_size=cfg["micro_batch_size"],
        seed=seed,
        rank=dist.rank(),
        first_window_prob=cfg.get("first_window_prob", 0.0),
    )
    encoder = load_text_encoder(LTX_FAMILY, cfg.get("models_dir", "checkpoints"), device=device)
    negative = null_text(encoder, cfg)
    state = TrainState(
        directory, modules={"student": net, "ema": shadow}, optimizers={"student": opt}, schedulers={"lr": schedule}
    )
    if state.resume_if_present():
        saved = torch.load(state.latest_step_dir() / f"rank_{dist.rank():04d}.pt", weights_only=False, map_location="cpu")
        cursor.load_state_dict(saved["cursor"])
    if cfg.get("val_before_train", False) and state.step == 0:
        validate_during_training(cfg, shadow, encoder, logger, directory, 0, raw_model=net)
    steps = cfg["training_steps"]
    fitting = cfg["fitting"]
    for step in range(state.step, steps):
        for micro in range(accum):
            rng = Rng(seed).fork(dist.rank(), step, micro)
            batch = cursor.next_batch(device=device)
            w = batch["window"]
            cond = {"text": batch["text"], "null_text": negative, "camera": batch["camera"]}
            clean = batch["latents"].float()
            with autocast(fsdp):
                time = sample_uniform_shifted(
                    len(clean),
                    shift=cfg.get("time_shift", 5.0),
                    generator=rng.fork("time").torch_generator(),
                    device=device,
                )
                noise = rng.fork("noise").normal(clean.shape, device=device)
                noisy = torch.where(target_mask(w.target), flow_add_noise(clean, noise, time), clean)
                for loss, metrics in guided_fit_loss(fitting, net, noisy, time, noise - clean, w, cond):
                    (loss / accum).backward()
                    logger.add(metrics)
        stepped, norm = clip_and_step(opt, net.parameters(), max_norm=cfg.get("max_grad_norm", 1.0))
        if stepped:
            schedule.step()
            ema.update(net)
        logger.add({"grad_norm": norm})
        done = step + 1
        stop = should_stop(logger, cfg.get("early_stop_hours"))
        if done % cfg.get("log_interval", 10) == 0 or stop or done == steps:
            logger.flush(done)
        if done % cfg.get("save_interval", 100) == 0 or stop or done == steps:
            export_lora_merged(shadow, directory / "exports" / f"step-{done:08d}" / "ema")
            state.save(done, per_rank_state={"cursor": cursor.state_dict()})
        val_interval = cfg.get("val_interval", 100)
        if val_interval and done >= cfg.get("val_start_step", 0) and done % val_interval == 0:
            validate_during_training(cfg, shadow, encoder, logger, directory, done, raw_model=net)
        if stop:
            break
    logger.close()
    return state


run = run_ltx_bidirectional_relay_continuation


if __name__ == "__main__":
    cli(run)
