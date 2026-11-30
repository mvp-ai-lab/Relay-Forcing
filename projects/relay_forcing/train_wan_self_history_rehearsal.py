# SPDX-License-Identifier: Apache-2.0
"""Stage 2 (Wan2.2-TI2V-5B): Self history rehearsal and history resampling ablation."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import torch
from torch import Tensor

from common import dist
from common.checkpoint import TrainState, save_sharded_safetensors
from common.ema import EMA
from common.flow import flow_add_noise, flow_to_x0, sample_logit_normal_shifted, sample_uniform_shifted
from common.fsdp import shard_fsdp2
from common.optim import build_adamw, build_cosine_scheduler, clip_and_step
from common.rng import Rng
from common.train import autocast, cli, should_stop, start_run
from .infer import StreamLayout, WAN_FAMILY, Window, load_denoiser, load_text_encoder, validate_during_training
from .prepare_data import ClipWindowCursor, open_clip_pool
from .train_wan_bidirectional_relay_continuation import (
    drop_conditions,
    masked_mse,
    null_text,
    select_parts,
    target_mask,
)


def rehearsal_window(window: Window) -> Window:
    """Window for history-only rehearsal: every history slot except clip latent 0 becomes target."""
    hist_mask = window.history
    rows_idx, rows_tgt = [], []
    for i in range(window.indices.shape[0]):
        idx = window.indices[i, hist_mask[i]]
        rows_idx.append(idx)
        rows_tgt.append(idx != 0)
    max_len = max(int(r.numel()) for r in rows_idx)
    indices = torch.full((len(rows_idx), max_len), -1, dtype=torch.long, device=window.indices.device)
    target = torch.zeros((len(rows_idx), max_len), dtype=torch.bool, device=window.target.device)
    for i, (idx, tgt) in enumerate(zip(rows_idx, rows_tgt, strict=True)):
        n = int(idx.numel())
        indices[i, :n] = idx
        target[i, :n] = tgt
    return Window(indices=indices, target=target)


@torch.no_grad()
def resampling_reconstruct_target(net, clean_window: Tensor, window: Window, cond: dict, tau: Tensor, rng: Rng) -> Tensor:
    noise = rng.normal(clean_window.shape, device=clean_window.device)
    mask = target_mask(window.target)
    noisy = torch.where(mask, flow_add_noise(clean_window, noise, tau), clean_window)
    training = net.training
    try:
        net.eval()
        velocity = net(noisy, tau, window, cond).float()
        return torch.where(mask, flow_to_x0(noisy, velocity, tau), clean_window)
    finally:
        net.train(training)


@torch.no_grad()
def rehearse_history(net, clean_window: Tensor, window: Window, cond: dict, tau: Tensor, rng: Rng) -> Tensor:
    history = rehearsal_window(window)
    length = history.indices.size(1)
    clean = clean_window[:, :, :length].masked_fill(~target_mask(history.valid), 0)
    rebuilt = resampling_reconstruct_target(net, clean, history, cond, tau, rng)
    result = clean_window.clone()
    result[:, :, :length] = torch.where(target_mask(history.target), rebuilt, result[:, :, :length])
    return result


def chain_context(batch: dict[str, Any], history: dict) -> Tensor:
    x = batch["latents"].float().clone()
    for row, key in enumerate(batch["clip_ids"]):
        for slot, idx in enumerate(batch["window"].indices[row].tolist()):
            if idx in history.get(key, {}):
                x[row, :, slot] = history[key][idx].to(x)
    return x


def advance_chain(batch: dict[str, Any], rebuilt: Tensor, history: dict) -> None:
    for row, key in enumerate(batch["clip_ids"]):
        if batch["window_indices"][row] + 1 == batch["num_windows"][row]:
            history.pop(key, None)
        else:
            slots = batch["window"].target[row].nonzero().flatten()
            for slot in slots.tolist():
                history.setdefault(key, {})[int(batch["window"].indices[row, slot])] = (
                    rebuilt[row, :, slot].detach().cpu().clone()
                )


def restore_cursor_and_history(state: TrainState, cursor: ClipWindowCursor) -> dict:
    if not state.resume_if_present():
        return {}
    sidecar = state.latest_step_dir() / f"rank_{dist.rank():04d}.pt"
    saved = torch.load(sidecar, weights_only=False, map_location="cpu")
    cursor.load_state_dict(saved["cursor"])
    return saved.get("history", {})


def run_wan_self_history_rehearsal(cfg: dict[str, Any]):
    """Train Stage 2 Wan2.2-TI2V-5B on self-rehearsed (or chained resampled) history."""
    if cfg["family"] != WAN_FAMILY:
        raise ValueError(f"Expected family={WAN_FAMILY!r}, got {cfg['family']!r}")
    mode = cfg["history_mode"]
    if mode not in ("rehearsal", "resampling"):
        raise ValueError(f"Wan Stage 2 requires history_mode in ('rehearsal', 'resampling'), got {mode!r}")

    directory, logger, accum = start_run(cfg)
    device = dist.device()
    fsdp = cfg.get("fsdp", {})
    seed = cfg.get("seed", 20260928)
    layout = StreamLayout(**cfg["layout"])
    spec = {
        "family": WAN_FAMILY,
        "layout": cfg["layout"],
        "unroll": {"anchors": 25, "shift": 5.0},
        "context_mode": cfg.get("context_mode", "relay"),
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
    cursor = ClipWindowCursor(
        pool,
        layout,
        batch_size=cfg["micro_batch_size"],
        seed=seed,
        rank=dist.rank(),
        mode=cfg.get("cursor_mode", "random_window"),
    )
    encoder = load_text_encoder(WAN_FAMILY, cfg.get("models_dir", "checkpoints"), device=device)
    negative = null_text(encoder, cfg)
    state = TrainState(
        directory, modules={"student": net, "ema": shadow}, optimizers={"student": opt}, schedulers={"lr": schedule}
    )
    history = restore_cursor_and_history(state, cursor)
    if cfg.get("val_before_train", False) and state.step == 0:
        validate_during_training(cfg, shadow, encoder, logger, directory, 0, raw_model=net)

    steps = cfg["training_steps"]
    shift = cfg.get("rehearsal_shift", 0.6)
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
                if mode == "rehearsal":
                    tau = torch.cat(
                        [
                            sample_logit_normal_shifted(
                                1,
                                shift=shift,
                                generator=Rng(seed).fork("rehearsal_tau", key).torch_generator(),
                                device=device,
                            )
                            for key in batch["clip_ids"]
                        ]
                    )
                    clean = rehearse_history(net, clean, w, cond, tau, rng.fork("history"))
                else:
                    clean = chain_context(batch, history)
                    tau = torch.cat(
                        [
                            sample_logit_normal_shifted(
                                1,
                                shift=shift,
                                generator=Rng(seed).fork("chain_tau", key).torch_generator(),
                                device=device,
                            )
                            for key in batch["clip_ids"]
                        ]
                    )
                    rebuilt = resampling_reconstruct_target(net, clean, w, cond, tau, rng.fork("reconstruct"))
                    advance_chain(batch, rebuilt, history)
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
            state.save(done, per_rank_state={"cursor": cursor.state_dict(), "history": history})
        val_interval = cfg.get("val_interval", 100)
        if val_interval and done >= cfg.get("val_start_step", 0) and done % val_interval == 0:
            validate_during_training(cfg, shadow, encoder, logger, directory, done, raw_model=net)
        if stop:
            break
    logger.close()
    return state


run = run_wan_self_history_rehearsal


if __name__ == "__main__":
    cli(run)
