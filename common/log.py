# SPDX-License-Identifier: Apache-2.0
"""Rank-0 JSONL + optional W&B metrics logger and step timer."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from . import dist as dist_ops


class Logger:
    """Accumulates scalar metrics across microbatches, reduces on flush, writes rank-0 JSONL + W&B."""

    def __init__(
        self,
        run_dir: Path,
        *,
        run_name: str,
        wandb_mode: str = "disabled",
        wandb_project: str | None = None,
        config_dict: Mapping[str, Any] | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self._sums: dict[str, float] = defaultdict(float)
        self._counts: dict[str, int] = defaultdict(int)
        self._wandb = None
        self._start_time = time.monotonic()

        if dist_ops.is_main():
            self.run_dir.mkdir(parents=True, exist_ok=True)
            if wandb_mode != "disabled":
                import wandb

                self._wandb = wandb.init(
                    project=wandb_project,
                    name=run_name,
                    dir=str(self.run_dir),
                    mode=wandb_mode,
                    config=dict(config_dict or {}),
                    resume="allow",
                )

    def elapsed_hours(self) -> float:
        return (time.monotonic() - self._start_time) / 3600.0

    def add(self, metrics: Mapping[str, float]) -> None:
        for k, v in metrics.items():
            self._sums[k] += float(v)
            self._counts[k] += 1

    def flush(self, step: int) -> dict[str, float]:
        keys = sorted(self._sums)
        reduced: dict[str, float] = {}
        dev = dist_ops.device()
        for k in keys:
            mean_local = self._sums[k] / max(self._counts[k], 1)
            t = torch.tensor(mean_local, device=dev, dtype=torch.float64)
            dist_ops.all_reduce_mean(t)
            reduced[k] = float(t.item())
        self._sums.clear()
        self._counts.clear()

        if dist_ops.is_main() and reduced:
            row = {"step": int(step), **reduced}
            with self.metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            summary = " ".join(f"{k}={v:.4g}" for k, v in list(reduced.items())[:8])
            print(f"[step {step}] {summary}", flush=True)
            if self._wandb is not None:
                self._wandb.log(reduced, step=step)
        return reduced

    def log_video(self, tag: str, video_path: Path, step: int, *, caption: str = "") -> None:
        if not dist_ops.is_main() or self._wandb is None:
            return
        import wandb

        self._wandb.log({tag: wandb.Video(str(video_path), caption=caption, format="mp4")}, step=step)

    def close(self, *, exit_code: int = 0) -> None:
        if self._wandb is not None:
            self._wandb.finish(exit_code=exit_code)
            self._wandb = None
