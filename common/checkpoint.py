# SPDX-License-Identifier: Apache-2.0
"""Strict sharded safetensors IO and atomic DCP TrainState persistence."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from . import dist as dist_ops


def read_safetensors_state_dict(
    directory: Path,
    *,
    device: str = "cpu",
    dtype: torch.dtype | None = None,
    filename: str | None = None,
) -> dict[str, torch.Tensor]:
    """Load all tensors from a sharded index or a single safetensors file, checking duplicates."""
    directory = Path(directory)

    def _load_one(path: Path) -> dict[str, torch.Tensor]:
        shard = load_file(str(path), device=device)
        if dtype is not None:
            shard = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in shard.items()}
        return shard

    if directory.is_file():
        return _load_one(directory)

    index_path = directory / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = index["weight_map"]
        shard_names = sorted(set(weight_map.values()))
        shard_paths = [directory / name for name in shard_names]
        for shard_path in shard_paths:
            if not shard_path.is_file():
                raise FileNotFoundError(f"Missing safetensors shard referenced by index: {shard_path}")

        if len(shard_paths) > 1 and device == "cpu":
            with ThreadPoolExecutor(max_workers=min(8, len(shard_paths))) as pool:
                loaded_shards = list(pool.map(_load_one, shard_paths))
        else:
            loaded_shards = [_load_one(p) for p in shard_paths]

        state: dict[str, torch.Tensor] = {}
        for shard in loaded_shards:
            overlap = set(state).intersection(shard)
            if overlap:
                raise ValueError(f"Duplicate keys across shards in {directory}: {sorted(overlap)[:5]}")
            state.update(shard)
        missing_from_shards = set(weight_map) - set(state)
        if missing_from_shards:
            raise ValueError(f"Index lists keys absent from shards in {directory}: {sorted(missing_from_shards)[:5]}")
        return state

    if filename is not None and (directory / filename).is_file():
        return _load_one(directory / filename)

    candidates = sorted(directory.glob("*.safetensors"))
    if len(candidates) == 1:
        return _load_one(candidates[0])
    raise FileNotFoundError(f"No model.safetensors.index.json or single .safetensors file found in {directory}")


def load_sharded_safetensors(
    module: nn.Module,
    directory: Path,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
    key_map: Mapping[str, str] | None = None,
    strict: bool = True,
) -> tuple[list[str], list[str]]:
    """Load safetensors into ``module`` with ``assign=True`` and shape/key verification."""
    raw = read_safetensors_state_dict(directory, device="cpu", dtype=dtype)
    if key_map is not None:
        mapped: dict[str, torch.Tensor] = {}
        for k, v in raw.items():
            new_k = key_map.get(k, k)
            if new_k in mapped:
                raise ValueError(f"Key collision after key_map on {new_k!r}")
            mapped[new_k] = v
        raw = mapped

    expected_shapes = {
        k: tuple(t.shape)
        for k, t in list(module.named_parameters()) + list(module.named_buffers())
    }
    shape_errors = [
        f"{k}: file {tuple(v.shape)} vs model {expected_shapes[k]}"
        for k, v in raw.items()
        if k in expected_shapes and tuple(v.shape) != expected_shapes[k]
    ]
    if shape_errors:
        raise ValueError(f"Shape mismatch loading {directory}: {shape_errors[:5]}")

    incompatible = module.load_state_dict(raw, strict=strict, assign=True)
    dev = torch.device(device)
    if dev.type != "cpu":
        module.to(dev)
    return list(incompatible.missing_keys), list(incompatible.unexpected_keys)


def save_sharded_safetensors(
    module: nn.Module,
    directory: Path,
    *,
    spec_data: Mapping[str, Any] | None = None,
    shard_bytes: int = 5 << 30,
    cast_fp32: bool = True,
) -> Path:
    """Export sharded safetensors + index atomically via ``.partial`` rename (rank 0 writes, streaming per shard)."""
    raw_state = module.state_dict()
    sorted_keys = sorted(raw_state)

    # Plan shard buckets from tensor metadata alone so only one shard lives in CPU RAM at a time.
    shard_keys: list[list[str]] = []
    current_keys: list[str] = []
    current_bytes = 0
    total_bytes = 0
    for key in sorted_keys:
        v = raw_state[key]
        elem_size = 4 if (cast_fp32 and v.is_floating_point()) else v.element_size()
        nbytes = v.numel() * elem_size
        total_bytes += nbytes
        if current_keys and current_bytes + nbytes > shard_bytes:
            shard_keys.append(current_keys)
            current_keys = []
            current_bytes = 0
        current_keys.append(key)
        current_bytes += nbytes
    if current_keys:
        shard_keys.append(current_keys)

    directory = Path(directory)
    is_main = dist_ops.is_main()
    partial = directory.with_name(directory.name + ".partial")
    if is_main:
        directory.parent.mkdir(parents=True, exist_ok=True)
        if partial.exists():
            shutil.rmtree(partial)
        partial.mkdir(parents=True, exist_ok=True)

    weight_map: dict[str, str] = {}
    total_shards = len(shard_keys)
    for idx, keys in enumerate(shard_keys, start=1):
        shard_dict: dict[str, torch.Tensor] = {}
        for key in keys:
            v = raw_state[key]
            t = v.full_tensor() if hasattr(v, "full_tensor") else v
            if is_main:
                t_cpu = t.detach().cpu()
                if cast_fp32 and t_cpu.is_floating_point():
                    t_cpu = t_cpu.float()
                shard_dict[key] = t_cpu.contiguous()
            del t
        if is_main:
            fname = f"model-{idx:05d}-of-{total_shards:05d}.safetensors"
            save_file(shard_dict, str(partial / fname))
            for k in keys:
                weight_map[k] = fname
        shard_dict.clear()

    if is_main:
        index_payload = {
            "metadata": {"total_size": total_bytes},
            "weight_map": weight_map,
        }
        (partial / "model.safetensors.index.json").write_text(
            json.dumps(index_payload, indent=2) + "\n", encoding="utf-8"
        )
        if spec_data is not None:
            (partial / "spec.json").write_text(json.dumps(dict(spec_data), indent=2) + "\n", encoding="utf-8")

        if directory.exists():
            shutil.rmtree(directory)
        os.replace(partial, directory)

    dist_ops.barrier()
    return directory


class _ScalarState:
    def __init__(self, values: dict[str, Any]) -> None:
        self.values = dict(values)

    def state_dict(self) -> dict[str, Any]:
        return dict(self.values)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.values = dict(state)


class TrainState:
    """Atomic resumable training state under ``<run_dir>/state/step-<8d>/``.

    Uses PyTorch DCP in distributed runs and atomic ``torch.save`` in single-process runs.
    Step directories are written to ``.partial`` and atomically renamed only after every
    rank succeeds, so interrupted saves are invisible to resume.
    """

    def __init__(
        self,
        run_dir: Path,
        *,
        modules: Mapping[str, nn.Module],
        optimizers: Mapping[str, torch.optim.Optimizer],
        schedulers: Mapping[str, Any] = (),
        extra_stateful: Mapping[str, Any] | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.state_root = self.run_dir / "state"
        self.modules = dict(modules)
        self.optimizers = dict(optimizers)
        self.schedulers = dict(schedulers) if isinstance(schedulers, Mapping) else {}
        self.extra_stateful = dict(extra_stateful or {})
        self.step: int = 0
        self.meta: dict[str, Any] = {"step": 0}

    def latest_step_dir(self) -> Path | None:
        if not self.state_root.is_dir():
            return None
        dirs = sorted(
            p for p in self.state_root.iterdir()
            if p.is_dir() and p.name.startswith("step-") and not p.name.endswith(".partial")
        )
        return dirs[-1] if dirs else None

    def _build_state_tree(self) -> dict[str, Any]:
        from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

        class _ModelOptPair:
            def __init__(self, mod: nn.Module, opt: torch.optim.Optimizer | None) -> None:
                self.mod = mod
                self.opt = opt

            def state_dict(self) -> dict[str, Any]:
                if self.opt is None:
                    return {"model": self.mod.state_dict()}
                msd, osd = get_state_dict(self.mod, self.opt)
                return {"model": msd, "optim": osd}

            def load_state_dict(self, state: dict[str, Any]) -> None:
                if self.opt is None:
                    self.mod.load_state_dict(state["model"])
                else:
                    set_state_dict(self.mod, self.opt, model_state_dict=state["model"], optim_state_dict=state["optim"])

        tree: dict[str, Any] = {"meta": _ScalarState(self.meta)}
        for name, mod in self.modules.items():
            tree[f"module_{name}"] = _ModelOptPair(mod, self.optimizers.get(name))
        for name, opt in self.optimizers.items():
            if name not in self.modules:
                tree[f"optim_{name}"] = opt
        for name, sched in self.schedulers.items():
            tree[f"sched_{name}"] = sched
        for name, obj in self.extra_stateful.items():
            tree[f"extra_{name}"] = obj
        return tree

    def resume_if_present(self, *, resume_dir: Path | None = None) -> bool:
        target = Path(resume_dir) if resume_dir is not None else self.latest_step_dir()
        if target is None or not target.exists():
            return False

        if dist_ops.is_distributed():
            import torch.distributed.checkpoint as dcp

            tree = self._build_state_tree()
            dcp.load(tree, checkpoint_id=str(target))
            self.meta = tree["meta"].values
        else:
            payload = torch.load(target / "state.pt", map_location="cpu", weights_only=False)
            self.meta = dict(payload["meta"])
            for name, mod in self.modules.items():
                mod.load_state_dict(payload["modules"][name])
            for name, opt in self.optimizers.items():
                opt.load_state_dict(payload["optimizers"][name])
            for name, sched in self.schedulers.items():
                sched.load_state_dict(payload["schedulers"][name])
            for name, obj in self.extra_stateful.items():
                obj.load_state_dict(payload["extra"][name])

        rank_sidecar = target / f"rank_{dist_ops.rank():04d}.pt"
        if rank_sidecar.is_file():
            sidecar = torch.load(rank_sidecar, map_location="cpu", weights_only=False)
            for name, state in sidecar.items():
                if name in self.extra_stateful:
                    self.extra_stateful[name].load_state_dict(state)

        self.step = int(self.meta["step"])
        dist_ops.barrier()
        return True

    def save(
        self,
        step: int,
        *,
        extra_meta: Mapping[str, Any] | None = None,
        per_rank_state: Mapping[str, Any] | None = None,
    ) -> Path:
        self.step = int(step)
        self.meta = {"step": self.step, **dict(extra_meta or {})}
        final_dir = self.state_root / f"step-{self.step:08d}"
        partial_dir = self.state_root / f"step-{self.step:08d}.partial"

        if dist_ops.is_main():
            self.state_root.mkdir(parents=True, exist_ok=True)
            if partial_dir.exists():
                shutil.rmtree(partial_dir)
            partial_dir.mkdir(parents=True, exist_ok=True)
        dist_ops.barrier()

        if dist_ops.is_distributed():
            import torch.distributed.checkpoint as dcp

            tree = self._build_state_tree()
            dcp.save(tree, storage_writer=dcp.FileSystemWriter(str(partial_dir), thread_count=4))
        elif dist_ops.is_main():
            payload = {
                "meta": self.meta,
                "modules": {k: m.state_dict() for k, m in self.modules.items()},
                "optimizers": {k: o.state_dict() for k, o in self.optimizers.items()},
                "schedulers": {k: s.state_dict() for k, s in self.schedulers.items()},
                "extra": {k: x.state_dict() for k, x in self.extra_stateful.items()},
            }
            torch.save(payload, partial_dir / "state.pt")

        if per_rank_state is not None:
            torch.save(dict(per_rank_state), partial_dir / f"rank_{dist_ops.rank():04d}.pt")

        dist_ops.barrier()
        if dist_ops.is_main():
            if final_dir.exists():
                shutil.rmtree(final_dir)
            os.replace(partial_dir, final_dir)
        dist_ops.barrier()
        return final_dir
