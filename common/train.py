# SPDX-License-Identifier: Apache-2.0
"""Minimal generic training loop utilities shared across projects."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import torch

from common import dist
from common.config import dump_config, load_config
from common.fsdp import resolve_dtype
from common.log import Logger
from common.optim import derive_grad_accum
from common.rng import seed_everything


def cli(run, argv=None):
    parser = argparse.ArgumentParser(description=run.__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    run(load_config(args.config, args.set))


def start_run(cfg: dict[str, Any]):
    dist.init_distributed()
    seed_everything(cfg.get("seed", 20260928))
    directory = Path(cfg.get("output_dir") or Path("runs") / cfg["run_name"]).expanduser()
    wandb_mode = os.environ.get("WANDB_MODE", cfg.get("wandb_mode", "disabled")).strip().lower()
    if wandb_mode not in ("online", "offline", "disabled"):
        raise ValueError(f"Unsupported wandb_mode={wandb_mode!r}; expected online, offline, or disabled")
    logger = Logger(
        directory,
        run_name=cfg["run_name"],
        wandb_mode=wandb_mode,
        wandb_project=cfg.get("wandb_project"),
        config_dict=cfg,
    )
    if dist.is_main():
        dump_config(cfg, directory / "recipe.yaml")
    return directory, logger, derive_grad_accum(cfg["global_batch_size"], cfg["micro_batch_size"], dist.world_size())


def autocast(fsdp_cfg: dict[str, Any] | None):
    dtype = resolve_dtype((fsdp_cfg or {}).get("param_dtype", "bfloat16"))
    return torch.autocast(
        "cuda", dtype=dtype, enabled=dist.device().type == "cuda" and dtype in (torch.float16, torch.bfloat16)
    )


def should_stop(logger: Logger, hours: float | None) -> bool:
    return hours is not None and dist.broadcast_object(logger.elapsed_hours() >= hours)
