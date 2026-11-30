# SPDX-License-Identifier: Apache-2.0
"""Stage 1 (Wan2.2-TI2V-5B): Bidirectional relay DiT and windowed flow matching on clean history."""

from __future__ import annotations

import math
from collections.abc import Sequence
from copy import deepcopy
from typing import Any

import torch
from torch import Tensor

from common import dist
from common.checkpoint import TrainState, save_sharded_safetensors
from common.ema import EMA
from common.flow import flow_add_noise, sample_uniform_shifted
from common.fsdp import shard_fsdp2
from common.optim import build_adamw, build_cosine_scheduler, clip_and_step
from common.rng import Rng
from common.train import autocast, cli, should_stop, start_run
from models.wan.dit import WanModel
from models.wan.prope import _invert_SE3
from .infer import StreamLayout, Unroll, WAN_FAMILY, load_denoiser, load_text_encoder, validate_during_training
from .prepare_data import ClipWindowCursor, open_clip_pool


class WanRelayModel(WanModel):
    """Sliding-window bidirectional relay DiT on Wan2.2-TI2V-5B."""

    def __init__(self, spec: dict, **trunk_options):
        if spec["family"] != WAN_FAMILY:
            raise ValueError("WanRelayModel requires a Wan model specification")
        super().__init__(**trunk_options)
        self.spec = spec
        self.layout = StreamLayout(**spec["layout"])
        self.unroll = Unroll(**spec.get("unroll", {"anchors": 25, "shift": 5.0}))

    def parameters_of(self, part: str):
        for name, parameter in self.named_parameters():
            owner = "camera" if name == "camera_null_embedding" else "trunk"
            if owner == part:
                yield parameter

    def shard_units(self):
        yield from self.blocks

    @torch.autocast("cuda", enabled=False)
    def _native_inputs(self, x, t, window, cond):
        batch, _, frames, _, _ = x.shape
        layout = self.layout
        pixels = (1 + (window.indices - 1) * layout.stride).clamp_min(0)
        rows = torch.arange(batch, device=x.device)[:, None]
        cam = cond["camera"]
        cameras = cam["c2w"].float()
        relative = _invert_SE3(cameras[:, :1]) @ cameras[rows, pixels]
        identity = torch.eye(4, device=x.device, dtype=relative.dtype)
        views = _invert_SE3(torch.where((pixels == 0)[:, :, None, None], identity, relative))
        # All released Wan runs use SolarWM's fixed normalized intrinsics.
        intrinsics = views.new_tensor(
            [[969.6969696969696 / 1920, 0, 0.5], [0, 969.6969696969696 / 1080, 0.5], [0, 0, 1]]
        ).expand(batch, frames, -1, -1)
        positions = torch.arange(frames, device=x.device).expand(batch, -1)
        lengths = window.lengths
        text_tokens, text_mask = cond["text"]
        return dict(
            x=x,
            timesteps=torch.where(window.target, t.float()[:, None] * 1000, 0.0),
            context=[row[mask] for row, mask in zip(text_tokens, text_mask)],
            frame_positions=positions,
            viewmats=views,
            intrinsics=intrinsics,
            frame_lengths=lengths if any(n != frames for n in lengths) else None,
            camera_present=cam["present"],
            causal_packing=None,
        )

    def forward(self, x, t, window, cond):
        mask = window.target[:, None, :, None, None]
        return super().forward(**self._native_inputs(x, t, window, cond)).masked_fill(~mask, 0)


def target_mask(mask: Tensor) -> Tensor:
    return mask[:, None, :, None, None]


def target_mean(values: Tensor, mask: Tensor) -> Tensor:
    elements = mask.sum(1) * values.size(1) * values.size(3) * values.size(4)
    return values.masked_fill(~target_mask(mask), 0).flatten(1).sum(1) / elements.clamp_min(1)


def masked_mse(pred: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    dtype = torch.promote_types(torch.promote_types(pred.dtype, target.dtype), torch.float32)
    error = (pred.to(dtype) - target.to(dtype)).masked_fill(~target_mask(mask), 0)
    return target_mean(error.square(), mask).mean()


def cat_text(items: Sequence[tuple[Tensor, Tensor]]) -> tuple[Tensor, Tensor]:
    max_t = max(t.shape[1] for t, _ in items)
    toks, masks = [], []
    for t, m in items:
        pad = max_t - t.shape[1]
        toks.append(torch.nn.functional.pad(t, (0, 0, 0, pad)) if pad else t)
        masks.append(torch.nn.functional.pad(m, (0, pad), value=False) if pad else m)
    return torch.cat(toks, dim=0), torch.cat(masks, dim=0)


def drop_conditions(spec: dict[str, Any], cond: dict[str, Any], rng: Rng) -> dict[str, Any]:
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


def select_parts(net, parts):
    allowed = set(parts)
    for part in ("trunk", "camera"):
        for p in net.parameters_of(part):
            p.requires_grad_(part in allowed)


def null_text(encoder, cfg: dict[str, Any]):
    with torch.no_grad():
        neg = cfg.get("negative_prompt", "")
        if neg:
            return encoder.encode([neg] * cfg["micro_batch_size"])
        return encoder.null_embedding(cfg["micro_batch_size"])


def run_wan_bidirectional_relay_continuation(cfg: dict[str, Any]):
    """Train Stage 1 Wan2.2-TI2V-5B bidirectional relay continuation on clean ground-truth history."""
    if cfg["family"] != WAN_FAMILY:
        raise ValueError(f"Expected family={WAN_FAMILY!r}, got {cfg['family']!r}")
    directory, logger, accum = start_run(cfg)
    device = dist.device()
    fsdp = cfg.get("fsdp", {})
    seed = cfg.get("seed", 20260928)
    layout = StreamLayout(**cfg["layout"])
    spec = {
        "family": WAN_FAMILY,
        "layout": cfg["layout"],
        "unroll": {"anchors": 25, "shift": 5.0},
        "context_mode": "relay",
    }
    net = load_denoiser(cfg["student"], override_spec=spec, dtype=torch.float32).train()
    select_parts(net, cfg["trainable_parts"])
    net.set_gradient_checkpointing(cfg.get("grad_checkpointing", True))
    shadow = deepcopy(net).requires_grad_(False)
    shard_fsdp2(net, net.shard_units(), fsdp)
    shard_fsdp2(shadow, shadow.shard_units(), fsdp)
    ema = EMA(shadow, cfg.get("ema_decay", 0.995))
    opt = build_adamw([(net.parameters(), cfg["optim"])])
    schedule = build_cosine_scheduler(opt, cfg["schedule"])
    pool = open_clip_pool(WAN_FAMILY, cfg["dataset"])
    cursor = ClipWindowCursor(pool, layout, batch_size=cfg["micro_batch_size"], seed=seed, rank=dist.rank())
    encoder = load_text_encoder(WAN_FAMILY, cfg.get("models_dir", "checkpoints"), device=device)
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
    dropout_cfg = cfg["fitting"]
    for step in range(state.step, steps):
        for micro in range(accum):
            rng = Rng(seed).fork(dist.rank(), step, micro)
            batch = cursor.next_batch(device=device)
            w = batch["window"]
            cond = drop_conditions(
                dropout_cfg,
                {"text": batch["text"], "null_text": negative, "camera": batch["camera"]},
                rng.fork("condition"),
            )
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
                loss = masked_mse(net(noisy, time, w, cond), noise - clean, w.target)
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
        if done % cfg.get("save_interval", 100) == 0 or stop or done == steps:
            save_sharded_safetensors(shadow, directory / "exports" / f"step-{done:08d}" / "ema", spec_data=spec)
            state.save(done, per_rank_state={"cursor": cursor.state_dict()})
        val_interval = cfg.get("val_interval", 100)
        if val_interval and done >= cfg.get("val_start_step", 0) and done % val_interval == 0:
            validate_during_training(cfg, shadow, encoder, logger, directory, done, raw_model=net)
        if stop:
            break
    logger.close()
    return state


run = run_wan_bidirectional_relay_continuation


if __name__ == "__main__":
    cli(run)
