# SPDX-License-Identifier: Apache-2.0
"""Official metadata-driven loaders for frozen LTX components.

Checkpoints may be LTX-2.3 monoliths or LTX-2.5 split components. The official configurators and
state-dict operations preserve each format's architecture and normalization.
"""

from __future__ import annotations

import json
from typing import Any

import torch
from safetensors import safe_open


def checkpoint_metadata(path: str) -> dict[str, Any]:
    """Read small safetensors metadata without materializing model tensors."""
    with safe_open(path, framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
    return {
        key: json.loads(value) if key in {"config", "gemma_source_checkpoint"} else value
        for key, value in metadata.items()
    }


def masked_attention_ops() -> tuple[Any, ...]:
    """ltx-core module ops that keep masked attention off cuDNN where cuDNN builds no SDPA plans.

    ltx-core runs masked attention inside ``sdpa_kernel`` with a cuDNN-first priority, which re-enables cuDNN even when
    it is globally off. The cuDNN 9.10 of torch 2.9 builds no SDPA execution plans for GB300 (sm_103), so there the
    masked attention of every ltx-core component, such as the text connectors, gets the same priority without cuDNN.
    """
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        return ()
    from ltx_core.loader.attention_ops import set_attention_module_op
    from ltx_core.model.transformer.attention import PytorchAttention
    from torch.nn.attention import SDPBackend

    priority = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
    return (set_attention_module_op(masked_attention=PytorchAttention(priority=priority)),)


def build_component(
    configurator: Any, paths: str | tuple[str, ...], sd_ops: Any, dtype: str, module_ops: tuple[Any, ...] = ()
) -> torch.nn.Module:
    """Load a complete frozen component on CPU before framework placement."""
    from ltx_core.loader import SingleGPUModelBuilder

    model = SingleGPUModelBuilder(
        model_class_configurator=configurator,
        model_path=paths,
        model_sd_ops=sd_ops,
        module_ops=(*module_ops, *masked_attention_ops()),
    ).build(device=torch.device("cpu"), dtype=getattr(torch, dtype))
    missing = [name for name, value in (*model.named_parameters(), *model.named_buffers()) if value.is_meta]
    if missing:
        raise RuntimeError(f"LTX component has unloaded tensors: {missing}")
    return model


def device_dtype(model: torch.nn.Module) -> tuple[torch.device, torch.dtype]:
    parameter = next(model.parameters())
    return parameter.device, parameter.dtype
