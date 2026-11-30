# SPDX-License-Identifier: Apache-2.0
"""Streaming inference, window geometry, cameras, and checkpoint loaders for Relay Forcing."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from safetensors import safe_open
from torch import Tensor
from torch.distributed.fsdp import FSDPModule

from common import dist
from common.checkpoint import load_sharded_safetensors, read_safetensors_state_dict
from common.flow import ddim_step, trailing_nodes
from common.log import Logger
from common.rng import Rng
from common.video import read_image, write_video


WAN_FAMILY = "wan2.2-ti2v-5b"
LTX_FAMILY = "ltx-2.3-22b"


@dataclass(frozen=True)
class StreamLayout:
    """Merged S/W/C unit geometry shared by datasets, inference, and training."""

    sink: int
    recent: int
    chunk: int
    stride: int
    group_latents: int | None = None

    def __post_init__(self) -> None:
        if self.sink < 0 or self.recent < 0 or self.chunk < 1 or self.stride < 1:
            raise ValueError(f"Invalid StreamLayout parameters: {self}")
        if self.group_latents is not None and self.group_latents < 2:
            raise ValueError(f"group_latents must be >= 2 when set, got {self.group_latents}")

    @property
    def _units_per_group(self) -> int:
        assert self.group_latents is not None
        return self.group_latents - 1

    @property
    def group_frames(self) -> int | None:
        return None if self.group_latents is None else 1 + (self.group_latents - 1) * self.stride

    def unit_boundary(self, units: int) -> int:
        if self.group_latents is None:
            return units + int(units > 0)
        group, rem = divmod(units, self._units_per_group)
        return group * self.group_latents + (rem + int(rem > 0))

    def units_before(self, latent: int) -> int:
        if self.group_latents is None:
            group, offset, per_group = 0, latent, 0
        else:
            per_group = self._units_per_group
            group, offset = divmod(latent, self.group_latents)
        if offset == 1:
            raise ValueError(f"Native latent {latent} lies inside a merged single-frame unit")
        return group * per_group + offset - int(offset > 0)

    def frames_of(self, latent: int) -> range:
        if latent < 0:
            raise ValueError(f"Negative latent index: {latent}")
        if self.group_latents is None:
            if latent == 0:
                return range(0, 1)
            start = 1 + (latent - 1) * self.stride
            return range(start, start + self.stride)
        group, offset = divmod(latent, self.group_latents)
        base = group * (1 + (self.group_latents - 1) * self.stride)
        if offset == 0:
            return range(base, base + 1)
        start = base + 1 + (offset - 1) * self.stride
        return range(start, start + self.stride)

    def num_latents_for_frames(self, num_frames: int) -> int:
        if self.group_latents is None:
            if num_frames < 1 or (num_frames - 1) % self.stride != 0:
                raise ValueError(f"num_frames={num_frames} incompatible with stride={self.stride}")
            return 1 + (num_frames - 1) // self.stride
        g_frames = self.group_frames
        assert g_frames is not None
        if num_frames < g_frames or num_frames % g_frames != 0:
            raise ValueError(f"num_frames={num_frames} must be a positive multiple of group_frames={g_frames}")
        return (num_frames // g_frames) * self.group_latents

    def window_at(self, start: int, chunk_units: int, *, image_dropped: bool = False) -> dict[str, Any]:
        if start == 0:
            indices = tuple(range(self.unit_boundary(self.recent + chunk_units)))
        else:
            start_unit = self.units_before(start)
            sink_stop = min(self.unit_boundary(self.sink), start)
            recent_start = self.unit_boundary(max(0, start_unit - self.recent))
            stop_latent = self.unit_boundary(start_unit + chunk_units)
            indices = tuple(sorted(set(range(sink_stop)) | set(range(recent_start, stop_latent))))

        target = tuple(image_dropped if (start == 0 and idx == 0) else (idx >= start) for idx in indices)
        first_target = next(idx for idx, flag in zip(indices, target, strict=True) if flag)
        last_target = max(idx for idx, flag in zip(indices, target, strict=True) if flag)
        f_start = 0 if start == 0 else self.frames_of(first_target).start
        f_stop = self.frames_of(last_target).stop
        return {"start": start, "indices": indices, "target": target, "frames": range(f_start, f_stop)}

    def plan(self, num_latents: int, *, partial: bool = False) -> tuple[dict[str, Any], ...]:
        bootstrap_units = self.recent + self.chunk
        min_latents = self.unit_boundary(bootstrap_units)
        if num_latents < min_latents:
            raise ValueError(f"{num_latents} latents cannot hold bootstrap window of {min_latents}")
        total_units = self.units_before(num_latents)
        stop_units = total_units if partial else total_units - self.chunk + 1
        starts = [0, *(self.unit_boundary(u) for u in range(bootstrap_units, stop_units, self.chunk))]
        plans = []
        for s in starts:
            c_units = self.chunk if s == 0 else min(self.chunk, total_units - self.units_before(s))
            plans.append(self.window_at(s, c_units))
        return tuple(plans)

    def stream_windows(self) -> Iterator[dict[str, Any]]:
        yield self.window_at(0, self.chunk)
        cur_unit = self.recent + self.chunk
        while True:
            yield self.window_at(self.unit_boundary(cur_unit), self.chunk)
            cur_unit += self.chunk


@dataclass(frozen=True)
class Unroll:
    """Sampling schedule lattice: ``anchors`` backbone forwards, ``slots`` steps each."""

    anchors: int
    slots: int = 1
    shift: float = 5.0

    def __post_init__(self) -> None:
        if self.anchors < 1 or self.slots < 1:
            raise ValueError(f"Unroll anchors and slots must be >= 1, got {self}")

    @property
    def steps(self) -> int:
        return self.anchors * self.slots

    def nodes(self, *, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> Tensor:
        return trailing_nodes(self.steps, shift=self.shift).to(device=device, dtype=dtype)

    def blocks(self, *, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> Tensor:
        """Shape [anchors, slots + 1]: row a contains the slot start times + following node."""
        n = self.nodes(device=device, dtype=dtype)
        return torch.stack([n[a * self.slots : (a + 1) * self.slots + 1] for a in range(self.anchors)], dim=0)


@dataclass(frozen=True)
class Window:
    """Batched padded window geometry on device. Padding occupies trailing slots with index -1."""

    indices: Tensor  # long [B, L]
    target: Tensor   # bool [B, L]

    @property
    def valid(self) -> Tensor:
        return self.indices >= 0

    @property
    def history(self) -> Tensor:
        return self.valid & ~self.target

    @property
    def lengths(self) -> tuple[int, ...]:
        return tuple(int(v) for v in self.valid.sum(dim=1).tolist())

    @classmethod
    def collate(cls, plans: Sequence[dict[str, Any]], *, device: torch.device | str = "cpu") -> Window:
        max_len = max(len(p["indices"]) for p in plans)
        bsz = len(plans)
        indices = torch.full((bsz, max_len), -1, dtype=torch.long)
        target = torch.zeros((bsz, max_len), dtype=torch.bool)
        for i, p in enumerate(plans):
            n = len(p["indices"])
            indices[i, :n] = torch.tensor(p["indices"], dtype=torch.long)
            target[i, :n] = torch.tensor(p["target"], dtype=torch.bool)
        dev = torch.device(device)
        return cls(indices=indices.to(dev), target=target.to(dev))


def _rescale_intrinsics(
    intrinsics: Tensor,
    cal_h: int,
    cal_w: int,
    height: int,
    width: int,
) -> Tensor:
    """Map pixel (fx, fy, cx, cy) from (cal_h, cal_w) through cover-resize and center-crop to (height, width)."""
    if (cal_h, cal_w) == (height, width):
        return intrinsics
    scale = max(width / cal_w, height / cal_h)
    new_w, new_h = max(width, round(cal_w * scale)), max(height, round(cal_h * scale))
    left, top = (new_w - width) // 2, (new_h - height) // 2
    sx, sy = new_w / cal_w, new_h / cal_h
    fx, fy, cx, cy = intrinsics.double().unbind(-1)
    return torch.stack((fx * sx, fy * sy, cx * sx - left, cy * sy - top), dim=-1).float()


def load_camera_track(
    path: str | Path,
    *,
    num_frames: int | None = None,
    height: int | None = None,
    width: int | None = None,
    calibration_hw: Sequence[int] | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Load OpenCV ``c2w[F,4,4]`` and pixel ``intrinsics[F,4]`` (or ``[F,3,3]``) from ``.npz``, ``.pt``, or ``.json``."""
    p = Path(path).expanduser().resolve()
    cal_hw = tuple(int(v) for v in calibration_hw) if calibration_hw is not None else None
    if p.suffix == ".npz":
        with np.load(p, allow_pickle=False) as data:
            c2w = torch.from_numpy(np.asarray(data["c2w"], dtype=np.float32))
            intrinsics = torch.from_numpy(np.asarray(data["intrinsics"], dtype=np.float32))
            if cal_hw is None and "intrinsics_height" in data and "intrinsics_width" in data:
                cal_hw = (int(data["intrinsics_height"].item()), int(data["intrinsics_width"].item()))
    elif p.suffix == ".pt":
        data = torch.load(p, map_location="cpu", weights_only=True)
        c2w = data["c2w"].float()
        intrinsics = data["intrinsics"].float()
    elif p.suffix == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        c2w = torch.tensor(data["c2w"], dtype=torch.float32)
        intrinsics = torch.tensor(data["intrinsics"], dtype=torch.float32)
    else:
        raise ValueError(f"Unsupported camera file format: {p.suffix}")

    if c2w.ndim != 3 or c2w.shape[1:] != (4, 4):
        raise ValueError(f"{p}: expected c2w [F, 4, 4], got {tuple(c2w.shape)}")
    if intrinsics.ndim == 3 and intrinsics.shape == (c2w.shape[0], 3, 3):
        intrinsics = torch.stack(
            (intrinsics[:, 0, 0], intrinsics[:, 1, 1], intrinsics[:, 0, 2], intrinsics[:, 1, 2]), dim=-1
        )
    if intrinsics.ndim != 2 or intrinsics.shape != (c2w.shape[0], 4):
        raise ValueError(f"{p}: expected intrinsics [F, 4] or [F, 3, 3], got {tuple(intrinsics.shape)}")
    if cal_hw is not None and height is not None and width is not None:
        intrinsics = _rescale_intrinsics(intrinsics, cal_hw[0], cal_hw[1], height, width)
    if num_frames is not None:
        if c2w.shape[0] < num_frames:
            raise ValueError(f"{p}: camera track has {c2w.shape[0]} frames, need at least {num_frames}")
        c2w = c2w[:num_frames]
        intrinsics = intrinsics[:num_frames]

    dev = torch.device(device)
    return {
        "c2w": c2w.unsqueeze(0).to(dev),
        "intrinsics": intrinsics.unsqueeze(0).to(dev),
        "present": torch.ones((1,), dtype=torch.bool, device=dev),
    }


def default_intrinsics(num_frames: int, *, height: int = 544, width: int = 960, fov_x_deg: float = 60.0) -> torch.Tensor:
    fx = 0.5 * width / math.tan(math.radians(fov_x_deg) * 0.5)
    fy = fx
    cx = 0.5 * width
    cy = 0.5 * height
    row = torch.tensor([fx, fy, cx, cy], dtype=torch.float32)
    return row.unsqueeze(0).expand(num_frames, 4).clone()


def preset_camera(
    preset: str,
    num_frames: int,
    *,
    height: int = 544,
    width: int = 960,
    fps: float = 24.0,
    speed: float = 1.0,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Procedural OpenCV camera path (+X right, +Y down, +Z forward) in clip-frame-0 coordinates."""
    t = torch.arange(num_frames, dtype=torch.float32) / float(fps)
    c2w = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(num_frames, 1, 1)

    if preset == "static":
        pass
    elif preset in ("dolly_forward", "dolly_back"):
        sign = 1.0 if preset == "dolly_forward" else -1.0
        c2w[:, 2, 3] = sign * speed * t
    elif preset in ("pan_left", "pan_right", "orbit_left", "orbit_right"):
        sign = -1.0 if preset.endswith("left") else 1.0
        angles = sign * math.radians(15.0 * speed) * t
        cos_a, sin_a = torch.cos(angles), torch.sin(angles)
        c2w[:, 0, 0] = cos_a
        c2w[:, 0, 2] = sin_a
        c2w[:, 2, 0] = -sin_a
        c2w[:, 2, 2] = cos_a
        if preset.startswith("orbit"):
            radius = 2.0
            c2w[:, 0, 3] = -radius * sin_a
            c2w[:, 2, 3] = radius * (1.0 - cos_a)
    else:
        raise ValueError(
            f"Unknown camera preset {preset!r}; expected static, dolly_forward, dolly_back, "
            "pan_left, pan_right, orbit_left, or orbit_right"
        )

    dev = torch.device(device)
    return {
        "c2w": c2w.unsqueeze(0).to(dev),
        "intrinsics": default_intrinsics(num_frames, height=height, width=width).unsqueeze(0).to(dev),
        "present": torch.ones((1,), dtype=torch.bool, device=dev),
    }


_SOLAR = "SolarWM-5B-bid-stage0p5-153f/model.pt"
_LTX = "ltx-2.3-22b-dev.safetensors"
_LTX_VAE = "vae/ltx-2.5-video-vae-bf16.safetensors"


def read_decoder_config(checkpoint_dir: str | Path) -> dict[str, Any]:
    cfg = yaml.safe_load((Path(checkpoint_dir) / "config.yaml").read_text())
    decoder = cfg["models"].get("video_decoder", {})
    if decoder.get("class_name") != "LTXCausalGroupedVideoDecoder":
        raise ValueError(f"No causal video decoder specification in {checkpoint_dir}")
    return decoder["args"]


def read_spec(checkpoint_dir: str | Path) -> dict[str, Any]:
    root = Path(checkpoint_dir)
    if (root / "spec.json").exists():
        return json.loads((root / "spec.json").read_text(encoding="utf-8"))
    cfg = yaml.safe_load((root / "config.yaml").read_text())
    if "backbone" not in cfg["models"]:
        raise ValueError(f"Decoder-only checkpoint at {root} has no denoiser specification")
    backbone = cfg["models"]["backbone"]
    name = backbone["class_name"]
    if "Wan" in name:
        family, stride = WAN_FAMILY, 4
    elif "LTX" in name:
        family, stride = LTX_FAMILY, 8
    else:
        raise ValueError(f"Unknown backbone {name!r}")
    meta = cfg["meta_model"]
    group = meta.get("group_frames")
    layout = {
        "sink": meta["sink_size"],
        "recent": meta["window_size"],
        "chunk": meta["chunk_size"],
        "stride": stride,
        "group_latents": 1 + (group - 1) // stride if group else None,
    }
    draft = backbone["args"].get("drafter", {})
    head = None
    slots = draft.get("block_size", 1)
    if draft.get("head_type") == "linear":
        head = {"type": "linear", "slots": slots}
    elif draft:
        head = {
            "type": "parallel",
            "layers": draft["num_layers"],
            "taps": list(draft["tap_blocks"]),
            "step_attention": draft.get("step_attention", True),
            "two_tap_conv": draft.get("two_tap_conv", True),
            "group_size": draft["group_size"],
            "seed": draft["seed"],
        }
    schedule = cfg["diffusion"]["sampling_timesteps"]["args"]
    steps = schedule["num_sampling_steps"]
    outer = cfg["diffusion"].get("outer_sampling_timesteps", {})
    anchors = outer.get("args", {}).get("num_sampling_steps", steps // slots)
    if anchors * slots != steps:
        raise ValueError(f"Inconsistent sampling lattice in {root}")
    return {
        "family": family,
        "head": head,
        "layout": layout,
        "unroll": {"anchors": anchors, "slots": slots, "shift": schedule["shift"]},
        "context_mode": "causal" if "Causal" in meta["class_name"] else "relay",
    }


def build_denoiser(spec: dict[str, Any], *, device: torch.device | str = "cpu"):
    has_head = spec.get("head") is not None
    if spec["family"] == WAN_FAMILY:
        if has_head:
            from .train_wan_unrolled_trajectory_distribution_matching import WanTrajectoryRelayModel as Model
        elif spec.get("context_mode") == "causal":
            from .train_wan_heterogeneous_dmd import WanCausalModel as Model
        else:
            from .train_wan_bidirectional_relay_continuation import WanRelayModel as Model
    else:
        if has_head:
            from .train_ltx_unrolled_trajectory_distribution_matching import LTXTrajectoryRelayModel as Model
        else:
            from .train_ltx_bidirectional_relay_continuation import LTXRelayModel as Model
    with torch.device(device):
        return Model(spec)


def check_checkpoint_coverage(missing, unexpected, expected):
    if set(missing) != set(expected) or unexpected:
        raise ValueError(
            f"Incomplete checkpoint coverage: missing={sorted(set(missing) ^ set(expected))[:8]}, "
            f"unexpected={list(unexpected)[:8]}"
        )


def _base_key(name: str) -> str:
    key = name.replace("_fsdp_wrapped_module.", "")
    for prefix in ("generator_ema.", "model.diffusion_model.", "model.", "net."):
        key = key.removeprefix(prefix)
    return key


def is_relay_checkpoint(root: Path) -> bool:
    return root.is_dir() and ((root / "spec.json").is_file() or (root / "config.yaml").is_file())


def _base_weights(root: Path, model, family: str):
    expected = model.state_dict()
    if root.is_file():
        path = root
    else:
        path = root / (_SOLAR if family == WAN_FAMILY else _LTX)
        if family == WAN_FAMILY and not path.is_file():
            path = root / "model.pt"
    if path.suffix == ".pt" and path.is_file():
        weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        for container in ("generator_ema", "model"):
            weights = weights.get(container, weights)
    elif path.is_file():
        with safe_open(path, framework="pt", device="cpu") as handle:
            weights = {k: handle.get_tensor(k) for k in handle.keys() if _base_key(k) in expected}
    else:
        weights = read_safetensors_state_dict(root)
    normalized = {}
    for name, value in weights.items():
        key = _base_key(name)
        if key in normalized:
            raise ValueError(f"Duplicate base checkpoint key {key}")
        normalized[key] = value
    missing, unexpected = model.load_state_dict(normalized, strict=False, assign=True)
    camera = {k for k in expected if k == "camera_null_embedding" or "camera_adaln_" in k}
    new_camera = camera if camera.isdisjoint(normalized) else set()
    check_checkpoint_coverage(missing, unexpected, new_camera)
    if new_camera and family == WAN_FAMILY:
        model.camera_null_embedding = torch.nn.Parameter(torch.zeros_like(model.camera_null_embedding, device="cpu"))
    elif new_camera:
        for module in [model.camera_adaln_encoder, *(b.camera_adaln_head for b in model.transformer_blocks)]:
            module.to_empty(device="cpu").reset_parameters()


def load_denoiser(
    path: str | Path,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
    override_spec: dict[str, Any] | None = None,
):
    root = Path(path).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"Checkpoint not found: {root}")
    is_relay = is_relay_checkpoint(root)
    if is_relay:
        spec = dict(override_spec or read_spec(root))
    elif override_spec is not None:
        spec = dict(override_spec)
    else:
        raise ValueError(f"Base checkpoint {root} has no spec.json/config.yaml; pass override_spec")
    model = build_denoiser(spec, device="meta")
    if not is_relay:
        _base_weights(root, model, spec["family"])
    else:
        load_sharded_safetensors(model, root, dtype=dtype, strict=True)
    return model.to(device=device, dtype=dtype)


class _WanCodec:
    def __init__(self, vae):
        self.vae = vae

    def encode_image(self, image):
        return self.vae.encode_image(image.to(self.vae.conv1.weight))

    def open_decoder(self):
        stream = self.vae.open_decoder()
        weight = self.vae.conv2.weight

        class Decoder:
            def push(self, latents):
                return stream.push(latents.to(weight))

        return Decoder()


class _LTXCodec:
    def __init__(self, encoder, decoder):
        self.encoder, self.decoder = encoder, decoder

    def encode_image(self, image):
        return self.encoder.encode_image(image)

    def open_seeded_decoder(self, seed: int):
        return self.decoder.open_decoder(torch.Generator(device="cpu").manual_seed(seed))

    def open_decoder(self):
        return self.open_seeded_decoder(0)


def load_codec(
    family: str,
    models_dir: str | Path = "checkpoints",
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
):
    root = Path(models_dir).expanduser()
    if family == WAN_FAMILY:
        from models.wan.vae import Wan2_2_VAE

        vae_path = root / "Wan2.2-TI2V-5B/Wan2.2_VAE.pth"
        with torch.device("meta"):
            codec = Wan2_2_VAE(dtype=dtype)
        codec.load_state_dict(torch.load(vae_path, weights_only=True, map_location="cpu", mmap=True), assign=True)
        return _WanCodec(codec.to(device=device, dtype=dtype).eval().requires_grad_(False))
    from models.ltx.vae import LTXVideoEncoder
    from .train_ltx_causal_vae import LTXCausalGroupedVideoDecoder

    decoder_base = root / "LTX-2.5" / _LTX_VAE
    decoder_release = root / "Relay-Forcing/ltx-2.3-22b/causal-vae-decoder"
    config = read_decoder_config(decoder_release)
    dtype_name = str(dtype).split(".")[-1]
    decoder = LTXCausalGroupedVideoDecoder(str(decoder_base), dtype_name, group_frames=config["group_frames"])
    load_sharded_safetensors(decoder, decoder_release, dtype=dtype, device=device, strict=True)
    encoder = LTXVideoEncoder(str(root / "LTX-2.3" / _LTX), dtype_name).to(device)
    return _LTXCodec(encoder.eval().requires_grad_(False), decoder.eval().requires_grad_(False))


def load_text_encoder(
    family: str,
    models_dir: str | Path = "checkpoints",
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
):
    root = Path(models_dir).expanduser()
    if family == WAN_FAMILY:
        from models.wan.t5 import WanTextEncoder

        wan = root / "Wan2.2-TI2V-5B"
        return WanTextEncoder(wan / "models_t5_umt5-xxl-enc-bf16.pth", str(wan / "google/umt5-xxl"), dtype=dtype, device=device)
    from models.ltx.text_encoder import LTXTextEncoder

    gemma = root / "gemma-3-12b-it-qat-q4_0-unquantized"
    return LTXTextEncoder(str(gemma), str(root / "LTX-2.3" / _LTX), str(dtype).split(".")[-1]).to(device)


class StreamSession:
    def __init__(
        self,
        denoiser,
        codec,
        first_image_latent: Tensor,
        cond_text: tuple[Tensor, Tensor],
        null_text: tuple[Tensor, Tensor],
        seed: int,
        camera_scale: float = 1.0,
        num_frames: int | None = None,
    ):
        if first_image_latent.ndim != 5 or first_image_latent.shape[0] != 1 or first_image_latent.shape[2] != 1:
            raise ValueError("Expected first_image_latent with shape [1,C,1,H,W]")
        self.model = denoiser
        layout = denoiser.layout
        self.windows = (
            layout.stream_windows()
            if num_frames is None
            else iter(layout.plan(layout.num_latents_for_frames(num_frames), partial=True))
        )
        self.plan = next(self.windows)
        self.image = first_image_latent
        self.clean = {0: self.image}
        self.rng = Rng(seed)
        param = next(denoiser.parameters(), None) if isinstance(denoiser, torch.nn.Module) else None
        self.compute_dtype = param.dtype if param is not None else self.image.dtype
        if isinstance(denoiser, FSDPModule):
            self.compute_dtype = denoiser._get_fsdp_state()._mp_policy.param_dtype or self.compute_dtype
        self.cond_text, self.null_text = cond_text, null_text
        self.camera_scale = camera_scale
        self.camera = None
        self.decoder = None
        if codec is not None:
            seeded = getattr(codec, "open_seeded_decoder", None)
            self.decoder = seeded(self.rng.fork("decoder").seed) if seeded else codec.open_decoder()
        self.cache = None
        if denoiser.spec.get("context_mode", "relay") == "causal":
            from .train_wan_heterogeneous_dmd import CausalCache

            self.cache = CausalCache(len(denoiser.blocks), layout.sink, layout.recent)

    @property
    def next_frames(self) -> range:
        return range(0) if self.done else self.plan["frames"]

    @property
    def done(self) -> bool:
        return self.plan is None

    def _append_camera(self, chunk: dict[str, Tensor]) -> dict[str, Tensor]:
        frames = self.plan["frames"]
        if chunk["c2w"].shape != (1, len(frames), 4, 4) or chunk["intrinsics"].shape != (1, len(frames), 4):
            raise ValueError(f"Expected camera frames {frames}")
        if self.camera is None or self.camera["c2w"].shape[1] < frames.stop:
            capacity = max(frames.stop, 2 * frames.start)
            poses = torch.empty(1, capacity, 4, 4, device=self.image.device)
            intrinsics = torch.empty(1, capacity, 4, device=self.image.device)
            if self.camera is not None:
                poses[:, : frames.start] = self.camera["c2w"][:, : frames.start]
                intrinsics[:, : frames.start] = self.camera["intrinsics"][:, : frames.start]
            self.camera = {"c2w": poses, "intrinsics": intrinsics, "present": chunk["present"].to(poses.device)}
        sl = slice(frames.start, frames.stop)
        self.camera["c2w"][:, sl] = chunk["c2w"]
        self.camera["intrinsics"][:, sl] = chunk["intrinsics"]
        if self.camera_scale != 1:
            origin = self.camera["c2w"][:, :1, :3, 3].clone()
            translations = self.camera["c2w"][:, sl, :3, 3]
            translations.copy_(origin + (translations - origin) * self.camera_scale)
        camera = {
            "c2w": self.camera["c2w"][:, : frames.stop],
            "intrinsics": self.camera["intrinsics"][:, : frames.stop],
            "present": chunk["present"].to(self.image.device),
        }
        clamp = getattr(self.model, "clamp_camera_radius", None)
        return clamp(camera) if clamp is not None else camera

    def _cached(self, x, time, window, cond, *, update=False):
        from models.wan.dit import WanModel
        from .train_wan_heterogeneous_dmd import CausalAttention

        current = tuple(window.indices[0].tolist())
        sharded = isinstance(self.model, FSDPModule)
        if sharded:
            self.model.unshard()
        try:
            args = self.model._native_inputs(x, time, window, cond)
            args["causal_packing"] = CausalAttention(cache=self.cache, current=current, update=update)
            return WanModel.forward(self.model, **args)
        finally:
            if sharded:
                self.model.reshard()

    @torch.no_grad()
    def _advance(self, camera_chunk: dict[str, Tensor]):
        if self.done:
            raise StopIteration("Clip complete")
        with torch.autocast(
            self.image.device.type,
            dtype=self.compute_dtype,
            enabled=self.compute_dtype in (torch.float16, torch.bfloat16),
        ):
            return self._sample(camera_chunk)

    def _sample(self, camera_chunk: dict[str, Tensor]):
        plan = self.plan
        cond = {"text": self.cond_text, "null_text": self.null_text, "camera": self._append_camera(camera_chunk)}
        window = Window.collate([plan], device=self.image.device)
        if self.cache is not None and plan["start"]:
            window = Window(window.indices[:, window.target[0]], window.target[:, window.target[0]])
        indices = window.indices[0].tolist()
        n_target = sum(plan["target"])
        shape = (*self.image.shape[:2], n_target, *self.image.shape[3:])
        noise = self.rng.fork("window", plan["start"]).normal(shape, device=self.image.device, dtype=self.image.dtype)
        draws = iter(noise.split(1, dim=2))
        x = torch.cat([self.clean[i] if i in self.clean else next(draws) for i in indices], dim=2).float()
        target = window.target[0]
        blocks = self.model.unroll.blocks(device=x.device)
        for row in blocks:
            x_in = x.to(self.image.dtype)
            if self.model.spec.get("head") is not None:
                velocities = self.model.predict_slots(x_in, row[None, :-1], window, cond, trunk_grad=False).unbind(1)
            elif self.cache is None:
                velocities = (self.model(x_in, row[:1], window, cond),)
            else:
                velocities = (self._cached(x_in, row[:1], window, cond),)
            for k, velocity in enumerate(velocities):
                x[:, :, target] = ddim_step(x[:, :, target], velocity[:, :, target], row[k : k + 1], row[k + 1 : k + 2])
        if self.cache is not None:
            self._cached(x.to(self.image.dtype), blocks[-1, -1:], window, cond, update=True)
        generated = x[:, :, target]
        new = torch.cat((self.image.float(), generated), 2) if plan["start"] == 0 else generated
        video = self.decoder.push(new.to(self.image.dtype)) if self.decoder is not None else None
        self.plan = next(self.windows, None)
        if self.plan is not None:
            current = dict(zip(indices, x.to(self.image.dtype).split(1, dim=2), strict=True))
            history_indices = [idx for idx, flag in zip(self.plan["indices"], self.plan["target"], strict=True) if not flag]
            self.clean = {i: (current[i].clone() if i in current else self.clean[i]) for i in history_indices}
        return generated, video

    def step_latents(self, camera_chunk: dict[str, Tensor]) -> Tensor:
        return self._advance(camera_chunk)[0]

    def step(self, camera_chunk: dict[str, Tensor]) -> Tensor:
        generated, video = self._advance(camera_chunk)
        return generated if video is None else video


@torch.no_grad()
def render_clip(
    denoiser,
    codec,
    text_encoder,
    *,
    image,
    prompt: str,
    camera,
    num_frames: int,
    seed: int,
    camera_scale: float = 1.0,
    output_path=None,
    fps: int = 16,
) -> tuple[Tensor, Tensor]:
    if isinstance(image, (str, Path)):
        image = read_image(image)
    if image.ndim == 3:
        image = image.unsqueeze(0)
    if not isinstance(camera, dict):
        camera = (
            load_camera_track(camera, num_frames=num_frames, height=image.size(-2), width=image.size(-1))
            if Path(camera).is_file()
            else preset_camera(camera, num_frames, height=image.size(-2), width=image.size(-1), fps=fps)
        )
    # Apply explicit camera_scale before any model-level trajectory radius clamp (e.g. LTX p95
    # truncation) so the clamp sees the full trajectory once and never double-scales user overrides.
    clamp_camera = getattr(denoiser, "clamp_camera_radius", None)
    session_camera_scale = camera_scale
    if clamp_camera is not None:
        if camera_scale != 1:
            c2w = camera["c2w"].clone()
            origin = c2w[:, :1, :3, 3].clone()
            c2w[:, :, :3, 3] = origin + (c2w[:, :, :3, 3] - origin) * camera_scale
            camera = {**camera, "c2w": c2w}
            session_camera_scale = 1.0
        camera = clamp_camera(camera)
    param = next(denoiser.parameters(), None) if isinstance(denoiser, torch.nn.Module) else None
    first = codec.encode_image(image)
    if param is not None:
        first = first.to(device=param.device, dtype=param.dtype)

    def on_model(embedding):
        tokens, mask = embedding
        return tokens.to(first), mask.to(first.device)

    session = StreamSession(
        denoiser,
        codec,
        first,
        on_model(text_encoder.encode([prompt])),
        on_model(text_encoder.null_embedding(1)),
        seed,
        session_camera_scale,
        num_frames,
    )
    frames, latents = [], [first]
    while not session.done:
        sl = slice(session.next_frames.start, session.next_frames.stop)
        chunk = {"c2w": camera["c2w"][:, sl], "intrinsics": camera["intrinsics"][:, sl], "present": camera["present"]}
        generated, pixels = session._advance(chunk)
        frames.append(pixels[0].cpu())
        latents.append(generated)
    video = torch.cat(frames)
    if output_path is not None:
        write_video(video, output_path, fps=fps)
    return video, torch.cat(latents, dim=2)


def load_eval_cases(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    records = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"Expected a list of evaluation cases in {path}")
    cases = []
    for row in records:
        case = {"camera_scale": 1.0, "height": 544, "width": 960, "fps": 16, **row}
        for key in ("image_path", "camera_path"):
            raw = Path(case[key])
            rel = path.parent / raw
            if raw.is_absolute():
                case[key] = raw
            elif rel.exists():
                case[key] = rel.resolve()
            else:
                case[key] = raw.resolve()
        cases.append(case)
    return cases


def _rank_cases(cases, rank: int, world: int):
    # Each model executes the same number of denoising and cache-update forwards on every rank.
    by_frames = defaultdict(list)
    for case in cases:
        by_frames[case["num_frames"]].append(case)
    for group in by_frames.values():
        for start in range(0, len(group), world):
            index = start + rank
            yield group[min(index, len(group) - 1)], index < len(group)


@torch.no_grad()
def run_validation(
    *,
    models_to_eval: Mapping[str, Any],
    codec,
    text_encoder,
    cases: Sequence[dict[str, Any]],
    out_dir: Path,
    step: int,
    logger: Logger | None = None,
    log_videos: bool = False,
) -> dict[str, float]:
    started = time.monotonic()
    directory = Path(out_dir) / f"step-{step:08d}"
    if len({c["case_id"] for c in cases}) != len(cases):
        raise ValueError("Evaluation case IDs must be unique")
    modes = {module: module.training for model in models_to_eval.values() for module in model.modules()}
    try:
        for model in models_to_eval.values():
            model.eval()
        for case, real in _rank_cases(cases, dist.rank(), dist.world_size()):
            image = read_image(case["image_path"], height=case["height"], width=case["width"])
            track = load_camera_track(
                case["camera_path"],
                num_frames=case["num_frames"],
                height=case["height"],
                width=case["width"],
                calibration_hw=case.get("calibration_hw"),
            )
            for name, model in models_to_eval.items():
                folder = directory / name
                path = folder / f"{case['case_id']}.mp4"
                render_clip(
                    model,
                    codec,
                    text_encoder,
                    image=image,
                    prompt=case["prompt"],
                    camera=track,
                    num_frames=case["num_frames"],
                    seed=case["seed"],
                    camera_scale=case["camera_scale"],
                    output_path=path if real else None,
                    fps=case["fps"],
                )
                if real:
                    references = {key: str(case[key]) for key in ("image_path", "camera_path")}
                    for suffix, data in (("case", case), ("reference", references)):
                        (folder / f"{case['case_id']}.{suffix}.json").write_text(
                            json.dumps(data, indent=2, default=str) + "\n"
                        )
        dist.barrier()
        if log_videos and dist.is_main() and logger is not None:
            for name in models_to_eval:
                for case in cases:
                    tag = f"{name}/{case['case_id']}"
                    logger.log_video(f"val/{tag}", directory / f"{tag}.mp4", step, caption=case["prompt"])
    finally:
        for model in models_to_eval.values():
            model.train(modes[model])
        for module, training in modes.items():
            module.training = training
    return {"val/num_cases": float(len(cases)), "val/elapsed_sec": time.monotonic() - started}


def validate_during_training(cfg: dict[str, Any], model, encoder, logger, directory: Path, step: int, *, raw_model=None):
    default_cases = (
        "projects/relay_forcing/configs/eval/wan_15s.yaml"
        if cfg["family"] == WAN_FAMILY
        else "projects/relay_forcing/configs/eval/ltx_15s.yaml"
    )
    cases = load_eval_cases(cfg.get("eval_cases", default_cases))
    codec = load_codec(cfg["family"], cfg.get("models_dir", "checkpoints"), device=dist.device())
    models_to_eval = {"ema": model}
    if cfg.get("validate_raw", False) and raw_model is not None:
        models_to_eval["raw"] = raw_model
    metrics = run_validation(
        models_to_eval=models_to_eval,
        codec=codec,
        text_encoder=encoder,
        cases=cases,
        out_dir=directory / "validation",
        step=step,
        logger=logger,
        log_videos=bool(cfg.get("val_log_videos", False)),
    )
    logger.add(metrics)
    logger.flush(step)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--models-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--cases", type=Path, help="YAML list of evaluation cases (runs across 1 or N GPUs)")
    parser.add_argument("--out-dir", type=Path, help="Output directory for --cases mode")
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--image", help="First-frame image path for single-clip mode")
    parser.add_argument("--prompt", help="Text prompt for single-clip mode")
    parser.add_argument("--camera", help="Camera preset or track file for single-clip mode")
    parser.add_argument("--out", help="Output video path for single-clip mode")
    parser.add_argument("--num-frames", type=int)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--camera-scale", type=float, default=1.0)
    args = parser.parse_args(argv)
    if args.cases is None and not all((args.image, args.prompt, args.camera, args.out)):
        parser.error("Pass either --cases with --out-dir, or --image, --prompt, --camera, and --out")
    if args.cases is not None and args.out_dir is None:
        parser.error("--cases requires --out-dir")

    dist.init_distributed()
    try:
        device = dist.device()
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        model = load_denoiser(args.checkpoint, device=device, dtype=dtype).eval()
        family = model.spec["family"]
        codec = load_codec(family, args.models_dir, device=device, dtype=dtype)
        text = load_text_encoder(family, args.models_dir, device=device, dtype=dtype)
        if args.cases is not None:
            metrics = run_validation(
                models_to_eval={"checkpoint": model},
                codec=codec,
                text_encoder=text,
                cases=load_eval_cases(args.cases),
                out_dir=args.out_dir,
                step=args.step,
            )
            if dist.is_main():
                print(json.dumps(metrics))
        elif dist.is_main():
            frames = args.num_frames if args.num_frames is not None else (229 if family == WAN_FAMILY else 231)
            render_clip(
                model,
                codec,
                text,
                image=read_image(args.image, height=544, width=960),
                prompt=args.prompt,
                camera=args.camera,
                num_frames=frames,
                seed=args.seed,
                camera_scale=args.camera_scale,
                output_path=args.out,
                fps=args.fps,
            )
    finally:
        dist.destroy_distributed()


if __name__ == "__main__":
    main()
