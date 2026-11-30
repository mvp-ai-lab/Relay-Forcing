# SPDX-License-Identifier: Apache-2.0
"""Wan2.2-TI2V-5B causal packing/cache and heterogeneous DMD ablation against offline whole-clip critics."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from types import MethodType
from typing import Any

import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from common import dist
from common.checkpoint import TrainState, save_sharded_safetensors
from common.ema import EMA
from common.flow import ddim_step, flow_to_x0
from common.fsdp import shard_fsdp2
from common.optim import build_adamw, clip_and_step
from common.rng import Rng
from common.train import autocast, cli, should_stop, start_run
from models.attention import flash_attention
from models.wan.dit import WanModel
from models.wan.prope import apply_tiled_projmat
from .infer import StreamLayout, WAN_FAMILY, Window, load_denoiser, load_text_encoder, validate_during_training
from .prepare_data import collate_clips, open_clip_pool
from .train_wan_bidirectional_relay_continuation import WanRelayModel, null_text, target_mask
from .train_wan_homogeneous_dmd import (
    dmd_critic_loss,
    dmd_draw,
    dmd_generator_loss,
    frozen,
    replay_stage,
    rollout_window,
    scaled_camera,
    stage_rows,
)


try:
    from magi_attention.api import flex_flash_attn_func
except ImportError:
    flex_flash_attn_func = None

_compiled_flex_attention = torch.compile(flex_attention)


def clip_blocks(indices, sink_size=1, window_size=3, chunk_size=3):
    """Clip block ids, including partial views of the bootstrap block."""
    first_stop = StreamLayout(sink_size, window_size, chunk_size, 4).unit_boundary(window_size + chunk_size)
    return [0 if i < first_stop else 1 + (i - first_stop) // chunk_size for i in indices]


def contiguous_ranges(indices):
    """Half-open intervals of an ordered list of distinct integer indices."""
    result = []
    for index in indices:
        if result and result[-1][1] == index:
            result[-1][1] += 1
        else:
            result.append([index, index + 1])
    return result


@dataclass(frozen=True)
class CausalPack:
    """Frame-level noise/full layout and relay-positioned key-only history copies."""

    blocks: tuple[tuple[int, int], ...]
    frame_indices: tuple[int, ...]
    frame_positions: tuple[int, ...]
    noisy_indices: tuple[int, ...]
    clean_indices: tuple[int, ...]
    key_indices: tuple[int, ...]
    key_positions: tuple[int, ...]
    rectangles: tuple[tuple[int, int, int, int], ...]
    sink_size: int
    window_size: int

    @classmethod
    def build(cls, frames, sink_size=1, window_size=3, chunk_size=3, *, clean_only=False):
        layout = StreamLayout(sink_size, window_size, chunk_size, 4)
        starts = [plan["start"] for plan in layout.plan(frames, partial=True)]
        blocks = tuple(zip(starts, [*starts[1:], frames]))
        indices, positions, noisy, clean, segments = [], [], [], [], []
        full_slots, histories = {}, {}
        for block, (start, stop) in enumerate(blocks):
            history = [] if start == 0 else [i for i in layout.window_at(start, stop - start)["indices"] if i < start]
            histories[block] = history
            modes = (False,) if clean_only else ((True, False) if block < len(blocks) - 1 else (True,))
            for is_noise in modes:
                begin = len(indices)
                indices.extend(range(start, stop))
                positions.extend(range(len(history), len(history) + stop - start))
                slots = list(range(begin, len(indices)))
                (noisy if is_noise else clean).extend(slots)
                if not is_noise:
                    full_slots.update(zip(range(start, stop), slots))
                segments.append((block, begin, len(indices)))
        key_indices, key_positions = list(range(len(indices))), list(positions)
        history_keys = {}
        for block, history in histories.items():
            keys = []
            for local_position, frame in enumerate(history):
                source = full_slots[frame]
                if positions[source] == local_position:
                    keys.append(source)
                else:
                    keys.append(len(key_indices))
                    key_indices.append(source)
                    key_positions.append(local_position)
            history_keys[block] = contiguous_ranges(keys)
        rectangles = []
        for block, begin, end in segments:
            rectangles.append((begin, end, begin, end))
            rectangles.extend((begin, end, a, b) for a, b in history_keys[block])
        return cls(
            blocks,
            tuple(indices),
            tuple(positions),
            tuple(noisy),
            tuple(clean),
            tuple(key_indices),
            tuple(key_positions),
            tuple(rectangles),
            sink_size,
            window_size,
        )

    @classmethod
    def window(cls, blocks, positions):
        """Single-copy layout of one window, without key-only copies.

        Slot ``i`` belongs to the non-decreasing clip-level block ``blocks[i]``
        and sees every slot of its own and earlier blocks, at the caller's
        relay-local ``positions``. ``blocks`` then lists the slot range of
        every block present in the window.
        """
        groups = [[0, 1]]
        for slot in range(1, len(blocks)):
            if blocks[slot] < blocks[slot - 1]:
                raise ValueError("window slots must follow clip-level block order")
            if blocks[slot] == blocks[slot - 1]:
                groups[-1][1] += 1
            else:
                groups.append([slot, slot + 1])
        slots = tuple(range(len(blocks)))
        positions = tuple(int(position) for position in positions)
        return cls(
            tuple(map(tuple, groups)),
            slots,
            positions,
            slots,
            (),
            slots,
            positions,
            tuple((begin, end, 0, end) for begin, end in groups),
            0,
            0,
        )

    def tensor(self, name, device):
        return torch.tensor(getattr(self, name), dtype=torch.long, device=device)

    def prepare(self, positions, grid, head_dim):
        if grid[0] != len(self.frame_indices):
            raise ValueError("packed latent length differs from the causal layout")
        context = CausalAttention.for_pack(self, len(positions), grid[1] * grid[2], positions.device, head_dim)
        return context.prepare(positions, grid, head_dim)

    def pack(self, noisy, clean):
        """Interleave native clips along their latent axis, omitting the final clean copy."""
        index = self.tensor("frame_indices", noisy.device)
        result = noisy.index_select(2, index)
        slots = self.tensor("clean_indices", noisy.device)
        return result.index_copy(2, slots, clean.index_select(2, index[slots]))

    def attention(self, batch, spatial, device, head_dim):
        """Prepare sample-isolated token rectangles once for every transformer layer."""
        if torch.device(device).type == "cpu":
            groups = {}
            for qa, qb, ka, kb in self.rectangles:
                groups.setdefault((qa * spatial, qb * spatial), []).append((ka * spatial, kb * spatial))
            return dict(groups=groups)
        q_length, k_length = len(self.frame_indices) * spatial, len(self.key_indices) * spatial
        rectangles = [
            (
                row * q_length + qa * spatial,
                row * q_length + qb * spatial,
                row * k_length + ka * spatial,
                row * k_length + kb * spatial,
            )
            for row in range(batch)
            for qa, qb, ka, kb in self.rectangles
        ]
        ranges = torch.tensor(rectangles, device=device, dtype=torch.int32)
        q_ranges, k_ranges = ranges[:, :2].contiguous(), ranges[:, 2:].contiguous()
        types = torch.zeros(len(rectangles), device=device, dtype=torch.int32)
        mask = None
        if flex_flash_attn_func is None or head_dim > 128 or torch.device(device).type != "cuda":
            predicate = self.mask_mod(batch, spatial, device)
            with torch._inductor.config.patch({"realize_opcount_threshold": 4096}):
                mask = create_block_mask(
                    predicate,
                    B=1,
                    H=None,
                    Q_LEN=batch * q_length,
                    KV_LEN=batch * k_length,
                    device=device,
                    _compile=torch.device(device).type == "cuda",
                )
        return dict(attention_mask=mask, q_ranges=q_ranges, k_ranges=k_ranges, attn_type_map=types)

    def mask_mod(self, batch, spatial, device):
        """Sparse-backend predicate from frame intervals, with no token-pair tensor."""
        q_frames, k_frames = len(self.frame_indices), len(self.key_indices)
        intervals = [[] for _ in range(q_frames)]
        for qa, qb, ka, kb in self.rectangles:
            for q in range(qa, qb):
                intervals[q].append((ka, kb))
        width = max(map(len, intervals))
        table = torch.tensor([row + [(0, 0)] * (width - len(row)) for row in intervals], device=device)

        def predicate(b, h, q, k):
            q_frame, k_frame = q // spatial, k // spatial
            q_row, k_row = q_frame // q_frames, k_frame // k_frames
            q_slot, k_slot = q_frame % q_frames, k_frame % k_frames
            visible = k < 0
            for column in range(width):
                visible = visible | ((k_slot >= table[q_slot, column, 0]) & (k_slot < table[q_slot, column, 1]))
            return visible & (q_row == k_row) & (q_row < batch)

        return predicate


class CausalCache:
    """Local-head KV state, evicted by native scheduling units.

    Like NaiveCache, layers own their K/V and update only on a clean forward.
    Eviction uses native frame indices rather than chunk count, so a W-unit
    suffix may retain a fraction of the W+C bootstrap or of a C-unit chunk.
    Text cross-attention stores projected K/V once per layer. A batched CFG call
    gives each branch disjoint batch rows in both caches without merge/copy steps.
    """

    def __init__(self, num_layers, sink_size=1, window_size=3):
        self.layout = StreamLayout(sink_size, window_size, 1, 4)
        self.keys = [None] * num_layers
        self.values = [None] * num_layers
        self.cross = [None] * num_layers
        self.inverse = None
        self.frames = ()

    def commit(self, current, inverse=None):
        stop = current[-1] + 1
        if inverse is not None:
            matrices = inverse if self.inverse is None else torch.cat([self.inverse, inverse], dim=1)
            selection = self.selection(current, 1, matrices.device)
            self.inverse = matrices.index_select(1, selection)
        sink_stop = min(self.layout.unit_boundary(self.layout.sink), stop)
        recent = self.layout.unit_boundary(max(0, self.layout.units_before(stop) - self.layout.recent))
        self.frames = tuple(sorted(set(range(sink_stop)) | set(range(recent, stop))))

    def selection(self, current, spatial, device):
        frames = (*self.frames, *current)
        stop = current[-1] + 1
        sink_stop = min(self.layout.unit_boundary(self.layout.sink), stop)
        recent = self.layout.unit_boundary(max(0, self.layout.units_before(stop) - self.layout.recent))
        selected = [i for i, frame in enumerate(frames) if frame < sink_stop or frame >= recent]
        return (
            torch.tensor(selected, device=device)[:, None] * spatial + torch.arange(spatial, device=device)
        ).flatten()


@dataclass
class CausalAttention:
    pack: CausalPack | None = None
    ranges: dict | None = None
    cache: CausalCache | None = None
    update: bool = False
    current: tuple[int, ...] = ()
    key_frames: torch.Tensor | None = None
    key_tokens: torch.Tensor | None = None
    key_positions: torch.Tensor | None = None

    @classmethod
    def for_pack(cls, pack, batch, spatial, device, head_dim):
        frames = pack.tensor("key_indices", device)
        tokens = (frames[:, None] * spatial + torch.arange(spatial, device=device)).flatten()
        positions = pack.tensor("key_positions", device).expand(batch, -1)
        return cls(
            pack=pack,
            ranges=pack.attention(batch, spatial, device, head_dim),
            key_frames=frames,
            key_tokens=tokens,
            key_positions=positions,
        )

    def attend(self, module, q, raw_k, v, positions, grid, freqs, projmats, rope):
        """Apply window-local positions to gathered raw keys before projecting into camera space."""
        spatial = grid[1] * grid[2]
        q = rope(q, positions, grid, freqs).type_as(v)
        if self.pack is not None:
            indices = self.key_frames
            k = raw_k.index_select(1, self.key_tokens)
            v = v.index_select(1, self.key_tokens)
            k = rope(k, self.key_positions, (len(indices), *grid[1:]), freqs).type_as(v)
            if projmats is not None:
                pt, pi, p = projmats
                q = apply_tiled_projmat(q, pt)
                inverse = pi.index_select(1, indices)
                k, v = apply_tiled_projmat(k, inverse), apply_tiled_projmat(v, inverse)
            if "groups" in self.ranges:
                blocks = []
                for (start, stop), intervals in self.ranges["groups"].items():
                    keys, values = (torch.cat([t[:, a:b] for a, b in intervals], 1) for t in (k, v))
                    blocks.append(flash_attention(q[:, start:stop], keys, values))
                x = torch.cat(blocks, dim=1)
            else:
                mask = self.ranges["attention_mask"]
                packed = [t.flatten(0, 1) for t in (q, k, v)]
                if mask is None:
                    result = flex_flash_attn_func(
                        *packed,
                        q_ranges=self.ranges["q_ranges"],
                        k_ranges=self.ranges["k_ranges"],
                        attn_type_map=self.ranges["attn_type_map"],
                    )[0]
                else:
                    result = _compiled_flex_attention(*(t.transpose(0, 1)[None] for t in packed), block_mask=mask)[
                        0
                    ].transpose(0, 1)
                x = result.unflatten(0, q.shape[:2])
        else:
            cache, layer = self.cache, module.causal_layer
            inverse = None
            if projmats is not None:
                pt, pi, p = projmats
                q, v = apply_tiled_projmat(q, pt), apply_tiled_projmat(v, pi)
                inverse = pi if cache.inverse is None else torch.cat([cache.inverse, pi], dim=1)
            stored_k = raw_k
            if cache.keys[layer] is not None:
                stored_k = torch.cat([cache.keys[layer], raw_k], dim=1)
                v = torch.cat([cache.values[layer], v], dim=1)
            count = len(cache.frames) + len(self.current)
            key_pos = torch.arange(count, device=q.device).expand(q.size(0), -1)
            k = rope(stored_k, key_pos, (count, *grid[1:]), freqs).type_as(v)
            if inverse is not None:
                k = apply_tiled_projmat(k, inverse)
            x = module.flash_attention(q, k, v)
            if self.update:
                selection = cache.selection(self.current, spatial, q.device)
                cache.keys[layer] = stored_k.index_select(1, selection)
                cache.values[layer] = v.index_select(1, selection)
        return apply_tiled_projmat(x, p) if projmats is not None else x

    def prepare(self, positions, grid, head_dim):
        if self.pack is not None:
            indices = self.pack.tensor("frame_positions", positions.device)
        else:
            if torch.is_grad_enabled() or grid[0] != len(self.current):
                raise ValueError("cached inference requires no_grad and a matching current chunk")
            start = len(self.cache.frames)
            indices = torch.arange(start, start + grid[0], device=positions.device)
        return self, indices.expand_as(positions)

    def cross_attention(self, module, layer, x, context):
        """Reuse the text K/V projections while preserving ordinary cross-attention."""
        cache = self.cache
        b, n, d = x.size(0), module.num_heads, module.head_dim
        if cache.cross[layer] is None:
            k = module.norm_k(module.k(context)).view(b, -1, n, d)
            v = module.v(context).view(b, -1, n, d)
            cache.cross[layer] = (k, v)
        q = module.norm_q(module.q(x)).view(b, -1, n, d)
        return module.o(module.flash_attention(q, *cache.cross[layer], k_lens=None).flatten(2))


class WindowAttention:
    """Apply each row's causal block layout to its valid prefix."""

    cache = None
    update = False

    def __init__(self, plans, spatial, device, head_dim):
        self.rows = [CausalAttention.for_pack(plan, 1, spatial, device, head_dim) for plan in plans]

    def prepare(self, positions, grid, head_dim):
        return self, positions

    def attend(self, module, q, k, v, positions, grid, freqs, matrices, rope):
        outputs = []
        for i, row in enumerate(self.rows):
            frames = len(row.pack.frame_indices)
            tokens = frames * grid[1] * grid[2]
            projections = None if matrices is None else tuple(m[i : i + 1, :frames] for m in matrices)
            result = row.attend(
                module,
                *(t[i : i + 1, :tokens] for t in (q, k, v)),
                positions[i : i + 1, :frames],
                (frames, *grid[1:]),
                freqs,
                projections,
                rope,
            )
            outputs.append(torch.nn.functional.pad(result, (0, 0, 0, 0, 0, q.size(1) - tokens)))
        return torch.cat(outputs)


class WanCausalModel(WanRelayModel):
    """Block-causal sliding-window Wan2.2-TI2V-5B ablation model."""

    @torch.autocast("cuda", enabled=False)
    def _native_inputs(self, x, t, window, cond):
        inputs = super()._native_inputs(x, t, window, cond)
        _, _, frames, height, width = x.shape
        layout = self.layout
        lengths = window.lengths
        plans = []
        for row, n in zip(window.indices.tolist(), lengths):
            blocks = clip_blocks(row[:n], layout.sink, layout.recent, layout.chunk)
            plans.append(CausalPack.window(blocks, range(n)))
        spatial = (height // self.patch_size[1]) * (width // self.patch_size[2])
        if len(set(plans)) == 1 and lengths[0] == frames:
            inputs["causal_packing"] = plans[0]
        else:
            inputs["causal_packing"] = WindowAttention(plans, spatial, x.device, self.dim // self.num_heads)
        return inputs


def _native_forward(net, x, t, window, cond, packing, clean=None):
    args = net._native_inputs(x, t, window, cond)
    args["causal_packing"] = packing
    if clean is not None:
        indices = packing.tensor("frame_indices", x.device)
        args["x"] = packing.pack(x, clean)
        args["timesteps"] = args["timesteps"][:, indices].clone()
        args["timesteps"][:, packing.tensor("clean_indices", x.device)] = 0
        args["frame_positions"] = packing.tensor("frame_positions", x.device).expand(len(x), -1)
        for key in ("viewmats", "intrinsics"):
            args[key] = args[key].index_select(1, indices)
    return WanModel.forward(net, **args).float()


@torch.no_grad()
def clip_rollout(student, batch: dict[str, Any], cond: dict, student_cond: dict, plans, rng: Rng):
    unroll, layout = student.unroll, student.layout
    w = batch["window"]
    clean = batch["latents"].float()
    noise = rng.normal(clean.shape, device=clean.device)
    final = clean.clone()
    xts = tuple(clean.clone() for _ in range(unroll.steps))
    x0s = tuple(clean.clone() for _ in range(unroll.steps))
    records = []
    cache = None
    if student.spec.get("context_mode", "relay") == "causal":
        cache = CausalCache(len(student.blocks), layout.sink, layout.recent)
    for plan in plans:
        window = Window.collate([plan] * len(clean), device=clean.device)
        if cache is None:
            slots = window.indices[0]
            r = rollout_window(
                student,
                final[:, :, slots],
                window,
                student_cond,
                cond,
                unroll,
                rng,
                initial_noise=noise[:, :, slots],
            )
            records.append(r)
            states, predictions, value = r["xts"], r["x0s"], r["final"]
        else:
            if plan["start"]:
                window = Window(window.indices[:, window.target[0]], window.target[:, window.target[0]])
            slots = window.indices[0]
            packing = CausalAttention(cache=cache, current=tuple(slots.tolist()))
            mask = target_mask(window.target)
            value = torch.where(mask, noise[:, :, slots], clean[:, :, slots])
            states, predictions = [], []
            nodes = unroll.nodes(device=clean.device)
            for t, s in zip(nodes[:-1], nodes[1:]):
                time = t.expand(len(clean))
                v = student.clip_forward(value, time, window, student_cond, packing)
                states.append(value)
                predictions.append(torch.where(mask, flow_to_x0(value, v, time), value))
                value = torch.where(mask, ddim_step(value, v, time, s.expand_as(time)), value)
            packing.update = True
            student.clip_forward(value, torch.zeros_like(time), window, student_cond, packing)
        target = window.target[0]
        indices = window.indices[0, target]
        final[:, :, indices] = value[:, :, target]
        for i in range(unroll.steps):
            xts[i][:, :, indices] = states[i][:, :, target]
            x0s[i][:, :, indices] = predictions[i][:, :, target]
    rollout = {
        "window": w,
        "student_cond": student_cond,
        "critic_cond": cond,
        "unroll": unroll,
        "context": clean,
        "xts": xts,
        "x0s": x0s,
        "final": final,
        "gt_target": clean,
    }
    return rollout, records


def _clip_replay(student, r: dict[str, Any], records, stage):
    xt = stage_rows(r["xts"], stage)
    if records:
        chunks = [r["final"][:, :, :1]]
        for record in records:
            _, x0 = replay_stage(student, record, stage)
            chunks.append(x0[:, :, record["window"].target[0]])
        return xt, torch.cat(chunks, dim=2)
    layout = student.layout
    pack = CausalPack.build(xt.size(2), layout.sink, layout.recent, layout.chunk)
    t = r["unroll"].nodes(device=xt.device)[stage]
    v = student.clip_forward(xt, t, r["window"], r["student_cond"], pack, r["final"])
    x0 = flow_to_x0(xt, v[:, :, pack.tensor("noisy_indices", xt.device)], t)
    return xt, torch.where(target_mask(r["window"].target), x0, r["final"])


def run_wan_heterogeneous_dmd(cfg: dict[str, Any]):
    """Generate consecutive chunks and distill their entire continuous clip against an offline critic."""
    if cfg["family"] != WAN_FAMILY:
        raise ValueError(f"Expected family={WAN_FAMILY!r}, got {cfg['family']!r}")
    directory, logger, accum = start_run(cfg)
    dev = dist.device()
    fsdp = cfg.get("fsdp", {})
    seed = cfg.get("seed", 20260928)
    layout = StreamLayout(**cfg["layout"])
    spec = {
        "family": WAN_FAMILY,
        "layout": cfg["layout"],
        "unroll": cfg["unroll"],
        "context_mode": cfg.get("context_mode", "relay"),
    }
    student = load_denoiser(cfg["student"], dtype=torch.float32, override_spec=spec).train()
    student.requires_grad_(True).set_gradient_checkpointing(cfg.get("grad_checkpointing", True))
    shadow = deepcopy(student).requires_grad_(False)
    shard_fsdp2(student, student.shard_units(), fsdp)
    shard_fsdp2(shadow, shadow.shard_units(), fsdp)
    if spec["context_mode"] == "causal":
        from torch.distributed.fsdp import register_fsdp_forward_method

        student.clip_forward = MethodType(_native_forward, student)
        register_fsdp_forward_method(student, "clip_forward")
    ema = EMA(shadow, cfg.get("ema_decay", 0.98))
    offline = {**spec, "context_mode": "relay"}
    fake = load_denoiser(cfg["fake"], override_spec=offline, dtype=torch.float32).train()
    fake.requires_grad_(True).set_gradient_checkpointing(cfg.get("grad_checkpointing", True))
    shard_fsdp2(fake, fake.shard_units(), fsdp)
    teacher = load_denoiser(cfg["teacher"], override_spec=offline, dtype=torch.float32).eval().requires_grad_(False)
    shard_fsdp2(teacher, teacher.shard_units(), fsdp)
    student_opt = build_adamw([(student.parameters(), cfg["trunk_optim"])])
    critic_opt = build_adamw([(fake.parameters(), cfg["fake_optim"])])
    state = TrainState(
        directory,
        modules={"student": student, "ema": shadow, "critic": fake},
        optimizers={"student": student_opt, "critic": critic_opt},
    )
    state.resume_if_present()
    encoder = load_text_encoder(WAN_FAMILY, cfg.get("models_dir", "checkpoints"), device=dev)
    negative = null_text(encoder, cfg)
    pool = open_clip_pool(WAN_FAMILY, cfg["dataset"])
    plans = layout.plan(1 + (cfg["critic_frames"] - 1) // layout.stride)
    length = plans[-1]["indices"][-1] + 1
    clip_plan = {
        "start": 0,
        "indices": tuple(range(length)),
        "target": (False,) + (True,) * (length - 1),
        "frames": range(plans[-1]["frames"].stop),
    }
    dmd_cfg = {
        "real": cfg["real"],
        "eps": cfg.get("eps", 1e-5),
        "time_shift": cfg.get("time_shift", 5.0),
    }
    steps = cfg["training_steps"]
    max_norm = cfg.get("max_grad_norm", 10.0)
    cam_scale = cfg.get("student_camera_scale", 0.8)
    ttur = cfg.get("critic_steps_per_gen", 1)
    for step in range(state.step, steps):
        trajectories = []
        root = Rng(seed).fork(dist.rank(), step)
        for micro in range(accum):
            rng = root.fork(micro)
            clips = [pool[k] for k in rng.fork("clips").randint(0, len(pool), (cfg["micro_batch_size"],)).tolist()]
            b = len(clips)
            batch = collate_clips(
                clips,
                [clip_plan] * b,
                clip_ids=[c["key"] for c in clips],
                window_indices=[0] * b,
                num_windows=[1] * b,
                is_chain_head=[True] * b,
                device=dev,
            )
            cond = {"text": batch["text"], "null_text": negative, "camera": batch["camera"]}
            with autocast(fsdp):
                trajectories.append(clip_rollout(student, batch, cond, scaled_camera(cond, cam_scale), plans, rng.fork("noise")))
        for micro, (r, _) in enumerate(trajectories):
            rng = root.fork(micro, "fake")
            stage, time = dmd_draw(dmd_cfg, r, rng)
            sample = {**r, "final": stage_rows(r["x0s"], stage)}
            with autocast(fsdp):
                loss, metrics = dmd_critic_loss(sample, time, fake, rng)
                (loss / accum).backward()
                logger.add(metrics)
        clip_and_step(critic_opt, fake.parameters(), max_norm=max_norm)
        done = step + 1
        if done % ttur == 0:
            with frozen(fake), autocast(fsdp):
                for micro, (r, records) in enumerate(trajectories):
                    rng = root.fork(micro, "gen")
                    stage, time = dmd_draw(dmd_cfg, r, rng)
                    _, x0 = _clip_replay(student, r, records, stage)
                    loss, metrics = dmd_generator_loss(dmd_cfg, r, time, x0, fake, teacher, rng)
                    (loss / accum).backward()
                    logger.add(metrics)
            stepped, _ = clip_and_step(student_opt, student.parameters(), max_norm=max_norm)
            if stepped:
                ema.update(student)
        stop = should_stop(logger, cfg.get("early_stop_hours"))
        if done % cfg.get("log_interval", 10) == 0 or stop or done == steps:
            logger.flush(done)
        if done % cfg.get("save_interval", 50) == 0 or stop or done == steps:
            export = directory / "exports" / f"step-{done:08d}"
            save_sharded_safetensors(shadow, export / "ema", spec_data=spec)
            save_sharded_safetensors(fake, export / "critic", spec_data=offline)
            state.save(done)
        val_interval = cfg.get("val_interval", 50)
        if val_interval and done % val_interval == 0:
            validate_during_training(cfg, shadow, encoder, logger, directory, done)
        if stop:
            break
    logger.close()
    return state


run = run_wan_heterogeneous_dmd


if __name__ == "__main__":
    cli(run)
