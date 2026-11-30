# SPDX-License-Identifier: Apache-2.0
"""Stage 3 (LTX-2.3-22B): Homogeneous 4-step distribution matching distillation (DMD)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from typing import Any

import torch
from torch import Tensor

from common import dist
from common.checkpoint import TrainState, save_sharded_safetensors
from common.ema import EMA
from common.flow import (
    ddim_step,
    flow_add_noise,
    flow_to_x0,
    sample_logit_normal_shifted,
    sample_uniform_shifted,
)
from common.fsdp import shard_fsdp2
from common.optim import build_adamw, clip_and_step
from common.rng import Rng
from common.train import autocast, cli, should_stop, start_run
from .infer import LTX_FAMILY, StreamLayout, Unroll, Window, load_denoiser, load_text_encoder, validate_during_training
from .prepare_data import ClipWindowCursor, open_clip_pool
from .train_ltx_bidirectional_relay_continuation import (
    combine_guided,
    guidance_branches,
    guided_fit_loss,
    guided_fit_weights,
    select_parts,
)
from .train_ltx_offline_dit import cat_text, masked_mse, null_text, target_mask, target_mean
from .train_ltx_self_history_rehearsal import rehearse_history


def scaled_camera(cond: dict[str, Any], translation: float) -> dict[str, Any]:
    cam = cond["camera"]
    if translation == 1.0:
        return cond
    c2w = cam["c2w"].clone()
    origin = c2w[:, :1, :3, 3]
    c2w[:, :, :3, 3] = origin + (c2w[:, :, :3, 3] - origin) * float(translation)
    return {**cond, "camera": {"c2w": c2w, "intrinsics": cam["intrinsics"], "present": cam["present"]}}


def cat_cond(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "text": cat_text([c["text"] for c in items]),
        "null_text": cat_text([c["null_text"] for c in items]),
        "camera": {
            "c2w": torch.cat([c["camera"]["c2w"] for c in items], dim=0),
            "intrinsics": torch.cat([c["camera"]["intrinsics"] for c in items], dim=0),
            "present": torch.cat([c["camera"]["present"] for c in items], dim=0),
        },
    }


def predict_guided_fit(guidance: dict[str, Any], net, x: Tensor, t: Tensor, window: Window, cond: dict[str, Any]) -> Tensor:
    kind = guidance["type"]
    if kind == "raw":
        return net(x, t, window, cond).float()
    if kind != "guided_fit":
        raise ValueError(f"LTX DMD expects guidance type 'raw' or 'guided_fit', got {kind!r}")
    branches = guidance_branches(cond)
    batched = Window(torch.cat([window.indices] * 3), torch.cat([window.target] * 3))
    null, text, full = net(torch.cat([x] * 3), torch.cat([t] * 3), batched, cat_cond(branches)).float().chunk(3)
    own, coeff, _ = guided_fit_weights(guidance, cond)[-1]
    return combine_guided(full, own, coeff, (null, text))


def stage_rows(values, index: Tensor) -> Tensor:
    return torch.stack([values[k][b] for b, k in enumerate(index.tolist())])


def score_input(rollout: dict[str, Any], x0: Tensor, noise: Tensor, time: Tensor) -> Tensor:
    return torch.where(target_mask(rollout["window"].target), flow_add_noise(x0, noise, time), rollout["context"])


@contextmanager
def frozen(module):
    trainable = [p for p in module.parameters() if p.requires_grad]
    try:
        for p in trainable:
            p.requires_grad_(False)
        yield
    finally:
        for p in trainable:
            p.requires_grad_(True)


@torch.no_grad()
def rollout_window(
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
    nodes = unroll.nodes(device=x.device)
    xts, x0s = [], []
    for t, s in zip(nodes[:-1], nodes[1:]):
        t_b, s_b = t.expand(len(x)), s.expand(len(x))
        velocity = net(x, t_b, window, student_cond).float()
        xts.append(x.detach())
        x0s.append(torch.where(mask, flow_to_x0(x, velocity, t_b), context).detach())
        x = torch.where(mask, ddim_step(x, velocity, t_b, s_b), context)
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
def replay_stage(net, rollout: dict[str, Any], stage) -> tuple[Tensor, Tensor]:
    stage = torch.as_tensor(stage, device=rollout["final"].device).expand(len(rollout["final"]))
    t = rollout["unroll"].nodes(device=stage.device)[stage]
    x = stage_rows(rollout["xts"], stage).detach()
    velocity = net(x, t, rollout["window"], rollout["student_cond"]).float()
    mask = target_mask(rollout["window"].target)
    x0 = torch.where(mask, flow_to_x0(x, velocity, t), rollout["context"])
    return x, x0


def dmd_draw(dmd_cfg: dict[str, Any], rollout: dict[str, Any], rng: Rng) -> tuple[Tensor, Tensor]:
    batch, device = len(rollout["final"]), rollout["final"].device
    time = sample_uniform_shifted(
        batch,
        shift=dmd_cfg.get("time_shift", 5.0),
        generator=rng.fork("time").torch_generator(),
        device=device,
    )
    stage = rng.fork("stage").randint(0, rollout["unroll"].anchors, (batch,), device=device)
    return stage, time


def dmd_critic_losses(
    dmd_cfg: dict[str, Any], rollout: dict[str, Any], time: Tensor, fake, rng: Rng
) -> Iterator[tuple[Tensor, dict[str, float]]]:
    with torch.no_grad():
        x0 = rollout["final"]
        noise = rng.fork("dmd_noise").normal(x0.shape, device=x0.device)
        noisy = score_input(rollout, x0, noise, time)
    yield from guided_fit_loss(dmd_cfg["fake"], fake, noisy, time, noise - x0, rollout["window"], rollout["critic_cond"])


def dmd_generator_loss(
    dmd_cfg: dict[str, Any],
    rollout: dict[str, Any],
    time: Tensor,
    x0: Tensor,
    fake,
    teacher,
    rng: Rng,
) -> tuple[Tensor, dict[str, float]]:
    w, cond = rollout["window"], rollout["critic_cond"]
    with torch.no_grad():
        noise = rng.fork("dmd_noise").normal(x0.shape, device=x0.device)
        noisy = score_input(rollout, x0, noise, time)
        fake_v = predict_guided_fit(dmd_cfg["fake"], fake, noisy, time, w, cond)
        real_v = teacher(noisy, time, w, cond).float()
        f, real_x0 = (flow_to_x0(noisy, v, time).double() for v in (fake_v, real_v))
        norm = target_mean((x0.double() - real_x0).abs(), w.target).clamp_min(dmd_cfg.get("eps", 1e-5))
        grad = (f - real_x0) / norm[:, None, None, None, None]
        target = x0.double() - grad
    loss = 0.5 * masked_mse(x0.double(), target, w.target)
    return loss, {"dmd": loss.detach().item(), "dmd_norm": norm.mean().item()}


def run_ltx_homogeneous_dmd(cfg: dict[str, Any]):
    """Train Stage 3 LTX-2.3-22B homogeneous 4-step DMD."""
    if cfg["family"] != LTX_FAMILY:
        raise ValueError(f"Expected family={LTX_FAMILY!r}, got {cfg['family']!r}")
    dmd_cfg = cfg["dmd"]
    ttur = cfg.get("critic_steps_per_gen", 1)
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
        "layout": cfg["layout"],
        "unroll": cfg["unroll"],
        "context_mode": "relay",
    }
    student = load_denoiser(cfg["student"], override_spec=spec, dtype=torch.float32).train()
    select_parts(student, cfg["trainable_parts"])
    student.set_gradient_checkpointing(cfg.get("grad_checkpointing", True))
    shadow = deepcopy(student).requires_grad_(False)
    shard_fsdp2(student, student.shard_units(), fsdp)
    shard_fsdp2(shadow, shadow.shard_units(), fsdp)
    ema = EMA(shadow, cfg.get("ema_decay", 0.98))
    student_opt = build_adamw([(student.parameters(), cfg["trunk_optim"])])

    teacher = load_denoiser(cfg["teacher"], override_spec=spec, dtype=torch.float32).eval().requires_grad_(False)
    shard_fsdp2(teacher, teacher.shard_units(), fsdp)

    fake = load_denoiser(cfg["fake"], override_spec=spec, dtype=torch.float32).train()
    fake.requires_grad_(True).set_gradient_checkpointing(cfg.get("grad_checkpointing", True))
    shard_fsdp2(fake, fake.shard_units(), fsdp)
    fake_opt = build_adamw([(fake.parameters(), cfg["fake_optim"])])

    state = TrainState(
        directory,
        modules={"student": student, "ema": shadow, "critic": fake},
        optimizers={"student": student_opt, "critic": fake_opt},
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
                rollout = rollout_window(student, context, batch["window"], student_cond, cond, unroll, rng.fork("noise"))
            rollouts.append(rollout)

        for micro, rollout in enumerate(rollouts):
            rng = root.fork(micro, "fake")
            _, time = dmd_draw(dmd_cfg, rollout, rng)
            with autocast(fsdp):
                for loss, metrics in dmd_critic_losses(dmd_cfg, rollout, time, fake, rng):
                    (loss / accum).backward()
                    logger.add(metrics)
        _, norm = clip_and_step(fake_opt, fake.parameters(), max_norm=max_norm)
        logger.add({"critic_grad_norm": norm})

        done = step + 1
        if done % ttur == 0:
            with frozen(fake):
                for micro, rollout in enumerate(rollouts):
                    rng = root.fork(micro, "gen")
                    stage, time = dmd_draw(dmd_cfg, rollout, rng)
                    with autocast(fsdp):
                        _, x0 = replay_stage(student, rollout, stage)
                        loss, metrics = dmd_generator_loss(dmd_cfg, rollout, time, x0, fake, teacher, rng)
                        (loss / accum).backward()
                        logger.add(metrics)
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
            save_sharded_safetensors(fake, export / "critic", spec_data=spec)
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


run = run_ltx_homogeneous_dmd


if __name__ == "__main__":
    cli(run)
