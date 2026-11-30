# SPDX-License-Identifier: Apache-2.0
"""FSDP2 sharding with HSDP mesh caching and mixed-backend process groups."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
import torch.distributed as dist
from torch import nn

from . import dist as dist_ops

_MESHES: dict[tuple[int, int], object] = {}


def resolve_dtype(name: str | None) -> torch.dtype | None:
    return None if name is None else getattr(torch, name)


def _get_hsdp_mesh(replicate_size: int, shard_size: int):
    from torch.distributed.device_mesh import DeviceMesh

    shape = (replicate_size, shard_size)
    if shape in _MESHES:
        return _MESHES[shape]

    rank_mesh = torch.arange(replicate_size * shard_size).reshape(shape)
    my_rank = dist.get_rank()
    shard_group = None
    replicate_group = None

    # Create groups in identical rank order so DeviceMesh never splits a composite default PG.
    for row in rank_mesh:
        ranks = row.tolist()
        grp = dist.new_group(ranks=ranks, backend="cpu:gloo,cuda:nccl")
        if my_rank in ranks:
            shard_group = grp
    for col in rank_mesh.T:
        ranks = col.tolist()
        grp = dist.new_group(ranks=ranks, backend="cpu:gloo,cuda:nccl")
        if my_rank in ranks:
            replicate_group = grp

    mesh = DeviceMesh.from_group(
        [replicate_group, shard_group],
        device_type="cuda",
        mesh=rank_mesh,
        mesh_dim_names=("replicate", "shard"),
    )
    _MESHES[shape] = mesh
    return mesh


def shard_fsdp2(
    module: nn.Module,
    units: Iterable[nn.Module],
    cfg: dict[str, Any] | None = None,
    *,
    weight_dtype: torch.dtype | None = None,
) -> nn.Module:
    """Wrap ``units`` innermost-first then ``module`` with PyTorch FSDP2, or move to device if disabled."""
    cfg = cfg or {}
    if not cfg.get("enabled", True) or not dist_ops.is_distributed():
        if weight_dtype is not None:
            for p in module.parameters():
                if p.requires_grad and p.is_floating_point():
                    p.data = p.data.to(weight_dtype)
        return module.to(dist_ops.device())

    from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard

    mp_policy = MixedPrecisionPolicy(
        param_dtype=resolve_dtype(cfg.get("param_dtype", "bfloat16")),
        reduce_dtype=resolve_dtype(cfg.get("reduce_dtype", "float32")),
        cast_forward_inputs=False,
    )
    offload = CPUOffloadPolicy() if cfg.get("cpu_offload", False) else None

    ws = dist_ops.world_size()
    shard_sz = cfg.get("shard_size")
    if shard_sz is None:
        shard_sz = min(dist_ops.local_world_size(), ws)
    if ws % shard_sz != 0:
        raise ValueError(f"world_size={ws} must be divisible by fsdp shard_size={shard_sz}")
    rep_sz = ws // shard_sz
    mesh = _get_hsdp_mesh(rep_sz, shard_sz) if rep_sz > 1 else None

    kw: dict[str, object] = {"mp_policy": mp_policy}
    if offload is not None:
        kw["offload_policy"] = offload
    if mesh is not None:
        kw["mesh"] = mesh

    for unit in units:
        fully_shard(unit, **kw)
    fully_shard(module, **kw)

    if weight_dtype is not None:
        for p in module.parameters():
            if p.requires_grad and p.is_floating_point():
                p.data = p.data.to(weight_dtype)
    return module
