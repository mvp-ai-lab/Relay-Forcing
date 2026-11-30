# SPDX-License-Identifier: Apache-2.0
"""Deterministic keyed random streams, never mutating global RNG."""

from __future__ import annotations

import contextlib
import hashlib
import random
from collections.abc import Sequence

import numpy as np
import torch


def combine_seed(*parts: object) -> int:
    """Process-stable 63-bit seed derivation independent of PYTHONHASHSEED."""
    digest = hashlib.sha256("_".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return int(digest, 16) % (2**63)


def seed_everything(seed: int) -> None:
    """Seed global RNGs once at startup so replicated model init is bit-identical across ranks."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextlib.contextmanager
def local_seed(seed: int | None):
    if seed is None:
        yield
        return
    py_state = random.getstate()
    np_state = np.random.get_state()
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state)


class Rng:
    """Keyed, stateless random stream.

    Because every draw derives from ``(seed, *keys)``, random state never needs
    to be saved in checkpoints to reproduce resumed runs.
    """

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)

    def fork(self, *keys: object) -> Rng:
        return Rng(combine_seed(self.seed, *keys))

    def torch_generator(self, device: torch.device | str = "cpu") -> torch.Generator:
        dev = torch.device(device)
        gen = torch.Generator(device=dev)
        gen.manual_seed(self.seed)
        return gen

    def numpy_generator(self) -> np.random.Generator:
        return np.random.default_rng(self.seed)

    def python_random(self) -> random.Random:
        return random.Random(self.seed)

    def normal(
        self,
        shape: Sequence[int],
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return torch.randn(tuple(shape), generator=self.torch_generator(device), device=device, dtype=dtype)

    def uniform(
        self,
        shape: Sequence[int],
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return torch.rand(tuple(shape), generator=self.torch_generator(device), device=device, dtype=dtype)

    def randint(
        self,
        low: int,
        high: int,
        shape: Sequence[int],
        *,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        return torch.randint(low, high, tuple(shape), generator=self.torch_generator(device), device=device)
