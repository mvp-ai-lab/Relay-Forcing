# SPDX-License-Identifier: Apache-2.0
"""Download, verify, extract, and read pre-encoded Wan and LTX training datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import tarfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from common.rng import combine_seed
from .infer import LTX_FAMILY, StreamLayout, WAN_FAMILY, Window


WAN_ENCODED_SCHEMA = "spec_forcing.solarwm_encoded.v1"
LTX_GROUPED_CONDITION_SCHEMA = "spec_forcing.solarwm_ltx_grouped_conditions.v1"
_WAN_INDEX_RE = re.compile(r"index-([0-9a-f]{64})-w([1-9][0-9]*)-r([0-9]+)\.jsonl")


def _validate_camera_arrays(key: str, c2w: Tensor, intrinsics: Tensor, num_frames: int) -> None:
    if tuple(c2w.shape) != (num_frames, 4, 4) or tuple(intrinsics.shape) != (num_frames, 4):
        raise ValueError(f"{key}: camera shapes {tuple(c2w.shape)}/{tuple(intrinsics.shape)} != {num_frames} frames")
    if not bool(torch.isfinite(c2w).all() and torch.isfinite(intrinsics).all()):
        raise ValueError(f"{key}: non-finite camera values")
    if not bool((intrinsics[:, :2] > 0).all()):
        raise ValueError(f"{key}: non-positive focal lengths")


class WanEncodedPool(Sequence[dict[str, Any]]):
    """Reads all 16 rank manifests of an extracted ``wan2.2-ti2v-5b-229f`` folder."""

    def __init__(
        self,
        dataset_dir: str | Path,
        *,
        expected_samples: int | None = None,
        translation_scale: float = 1.0,
    ) -> None:
        if not math.isfinite(translation_scale) or translation_scale <= 0:
            raise ValueError(f"translation_scale must be positive and finite, got {translation_scale}")
        self.root = Path(dataset_dir).expanduser().resolve()
        self.translation_scale = float(translation_scale)

        manifest_dir = self.root / "manifests"
        index_paths = sorted(p for p in manifest_dir.glob("index-*-w*-r*.jsonl") if _WAN_INDEX_RE.fullmatch(p.name))
        if not index_paths:
            raise FileNotFoundError(f"No Wan rank manifests found under {manifest_dir}")

        matches = [_WAN_INDEX_RE.fullmatch(p.name) for p in index_paths]
        exports = {(m.group(1), int(m.group(2))) for m in matches if m is not None}
        if len(exports) != 1:
            raise ValueError(f"Manifests in {manifest_dir} span multiple exports: {exports}")
        export_id, expected_ranks = next(iter(exports))
        ranks = {int(m.group(3)) for m in matches if m is not None}
        if len(index_paths) != expected_ranks or ranks != set(range(expected_ranks)):
            raise ValueError(f"Incomplete Wan manifests: expected {expected_ranks} ranks, got {sorted(ranks)}")

        records: dict[str, dict[str, Any]] = {}
        for idx_path in index_paths:
            with idx_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("schema") != WAN_ENCODED_SCHEMA:
                        raise ValueError(f"{idx_path}: unsupported schema {row.get('schema')!r}")
                    key = row["key"]
                    if key in records:
                        raise ValueError(f"Duplicate Wan sample key {key!r}")
                    records[key] = {
                        "key": key,
                        "sample_path": str((idx_path.parent / row["sample_path"]).resolve()),
                        "video_path": str((idx_path.parent / row["features"]["video_latents"]).resolve()),
                        "text_path": (
                            None
                            if row["features"].get("context") is None
                            else str((idx_path.parent / row["features"]["context"]).resolve())
                        ),
                    }

        if not records:
            raise ValueError(f"No Wan samples loaded from {manifest_dir}")
        if expected_samples is not None and len(records) != int(expected_samples):
            raise ValueError(f"Expected {expected_samples} Wan samples, found {len(records)}")

        self._keys = sorted(records)
        self._records = [records[k] for k in self._keys]
        h = hashlib.sha256()
        h.update(f"wan:{export_id}:{len(self._keys)}".encode("utf-8"))
        for k in self._keys:
            h.update(k.encode("utf-8"))
        self.fingerprint = h.hexdigest()[:16]

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> dict[str, Any]:  # type: ignore[override]
        row = self._records[index]
        meta = torch.load(row["sample_path"], map_location="cpu", weights_only=True)
        if meta["key"] != row["key"]:
            raise ValueError(f"{row['sample_path']}: sample key mismatch")

        video = torch.load(row["video_path"], map_location="cpu", weights_only=True)
        if not isinstance(video, torch.Tensor) or video.ndim != 4:
            raise ValueError(f"{row['key']}: video_latents must be [C, L, H, W]")

        caption = str(meta["caption"])
        if row["text_path"] is not None:
            ctx = torch.load(row["text_path"], map_location="cpu", weights_only=True)
            if ctx.ndim != 2:
                raise ValueError(f"{row['key']}: text context must be 2D [T, D]")
            mask = torch.ones((ctx.shape[0],), dtype=torch.bool)
        else:
            if caption:
                raise ValueError(f"{row['key']}: nonempty caption missing text embedding")
            ctx = torch.zeros((1, 4096), dtype=torch.bfloat16)
            mask = torch.zeros((1,), dtype=torch.bool)

        num_frames = int(meta["num_frames"])
        c2w = meta["c2w"].float().clone()
        intrinsics = meta["intrinsics"].float()
        _validate_camera_arrays(row["key"], c2w, intrinsics, num_frames)
        if self.translation_scale != 1.0:
            c2w[:, :3, 3] *= self.translation_scale

        return {
            "key": row["key"],
            "latents": video,
            "first_image": video[:, :1],
            "c2w": c2w,
            "intrinsics": intrinsics,
            "text_tokens": ctx,
            "text_mask": mask,
            "caption": caption,
            "num_frames": num_frames,
            "fps": float(meta["fps"]),
            "height": int(meta["height"]),
            "width": int(meta["width"]),
        }


class LTXGroupedPool(Sequence[dict[str, Any]]):
    """Reads ``manifests/ltx-grouped-conditions-231f.jsonl`` under an extracted LTX dataset folder."""

    def __init__(
        self,
        dataset_dir: str | Path,
        *,
        expected_samples: int | None = None,
        translation_scale: float = 1.0,
        ltx_version: str = "2.3",
    ) -> None:
        if not math.isfinite(translation_scale) or translation_scale <= 0:
            raise ValueError(f"translation_scale must be positive and finite, got {translation_scale}")
        self.root = Path(dataset_dir).expanduser().resolve()
        self.translation_scale = float(translation_scale)
        self.ltx_version = ltx_version

        manifest_path = self.root / "manifests" / "ltx-grouped-conditions-231f.jsonl"
        if not manifest_path.is_file():
            candidates = sorted((self.root / "manifests").glob("*.jsonl"))
            if len(candidates) != 1:
                raise FileNotFoundError(f"Could not resolve LTX manifest under {self.root / 'manifests'}")
            manifest_path = candidates[0]
        self.manifest_path = manifest_path
        manifest_parent = manifest_path.parent

        records: dict[str, dict[str, Any]] = {}
        with manifest_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("schema") != LTX_GROUPED_CONDITION_SCHEMA:
                    raise ValueError(f"{manifest_path}: unsupported schema {row.get('schema')!r}")
                key = row["key"]
                if key in records:
                    raise ValueError(f"Duplicate LTX sample key {key!r}")
                records[key] = row

        if not records:
            raise ValueError(f"No LTX samples loaded from {manifest_path}")
        if expected_samples is not None and len(records) != int(expected_samples):
            raise ValueError(f"Expected {expected_samples} LTX samples, found {len(records)}")

        self._manifest_parent = manifest_parent
        self._keys = sorted(records)
        self._rows = [records[k] for k in self._keys]
        h = hashlib.sha256()
        h.update(f"ltx:{self.ltx_version}:{len(self._keys)}".encode("utf-8"))
        for k in self._keys:
            h.update(k.encode("utf-8"))
        self.fingerprint = h.hexdigest()[:16]

    def __len__(self) -> int:
        return len(self._rows)

    def _load_ref_tensor(self, ref: dict[str, Any]) -> Tensor:
        path = (self._manifest_parent / ref["path"]).resolve()
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if ref.get("tensor_key") is not None:
            obj = obj[ref["tensor_key"]]
        if not isinstance(obj, torch.Tensor):
            raise ValueError(f"Expected tensor at {path}")
        return obj

    def __getitem__(self, index: int) -> dict[str, Any]:  # type: ignore[override]
        row = self._rows[index]
        key = row["key"]
        view = row["view"]
        num_frames = int(view["num_frames"])
        height = int(view["height"])
        width = int(view["width"])

        video = self._load_ref_tensor(row["features"]["video_latents"])
        image = self._load_ref_tensor(row["features"]["image_latents"])
        if image.ndim != 4 or image.shape[1] != 1:
            raise ValueError(f"{key}: image_latents must be [C, 1, H, W], got {tuple(image.shape)}")
        if video.ndim != 4 or video.shape[0] != image.shape[0] or video.shape[2:] != image.shape[2:]:
            raise ValueError(f"{key}: video_latents {tuple(video.shape)} incompatible with image {tuple(image.shape)}")

        cam_path = (self._manifest_parent / row["cameras"]["path"]).resolve()
        cam_rec = torch.load(cam_path, map_location="cpu", weights_only=True)
        if cam_rec["key"] != key:
            raise ValueError(f"{cam_path}: camera key mismatch")
        c2w = cam_rec["c2w"].float().clone()
        intrinsics = cam_rec["intrinsics"].float()
        _validate_camera_arrays(key, c2w, intrinsics, num_frames)
        if self.translation_scale != 1.0:
            c2w[:, :3, 3] *= self.translation_scale

        text_refs = row["texts"][self.ltx_version]
        ctx_ref = text_refs.get("video_context") or text_refs.get("context")
        mask_ref = text_refs.get("context_mask") or text_refs.get("mask")
        if ctx_ref is None or ctx_ref.get("path") is None:
            ctx = torch.zeros((1, 4096), dtype=torch.bfloat16)
            mask = torch.zeros((1,), dtype=torch.bool)
        else:
            ctx = self._load_ref_tensor(ctx_ref)
            if ctx.ndim == 3 and ctx.shape[0] == 1:
                ctx = ctx.squeeze(0)
            if mask_ref is not None and mask_ref.get("path") is not None:
                mask = self._load_ref_tensor(mask_ref)
                if mask.ndim == 2 and mask.shape[0] == 1:
                    mask = mask.squeeze(0)
                mask = mask.to(torch.bool)
            else:
                mask = torch.ones((ctx.shape[0],), dtype=torch.bool)
            if ctx.shape[-1] != 4096:
                raise ValueError(f"{key}: expected LTX context dim 4096, got {tuple(ctx.shape)}")

        return {
            "key": key,
            "latents": video,
            "first_image": image,
            "c2w": c2w,
            "intrinsics": intrinsics,
            "text_tokens": ctx,
            "text_mask": mask,
            "caption": str(row.get("caption", "")),
            "num_frames": num_frames,
            "fps": float(view["model_fps"]),
            "height": height,
            "width": width,
        }


def open_clip_pool(
    family: str,
    dataset_dir: str | Path,
    *,
    expected_samples: int | None = None,
    translation_scale: float = 1.0,
) -> WanEncodedPool | LTXGroupedPool:
    if family == WAN_FAMILY:
        return WanEncodedPool(dataset_dir, expected_samples=expected_samples, translation_scale=translation_scale)
    if family == LTX_FAMILY:
        return LTXGroupedPool(dataset_dir, expected_samples=expected_samples, translation_scale=translation_scale)
    raise ValueError(f"Unsupported family: {family}")


def collate_clips(
    clips: Sequence[dict[str, Any]],
    plans: Sequence[dict[str, Any]],
    *,
    clip_ids: Sequence[str],
    window_indices: Sequence[int],
    num_windows: Sequence[int],
    is_chain_head: Sequence[bool],
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Slice each clip to its selected window and pad cleanly into one batch dict."""
    dev = torch.device(device)
    window = Window.collate(plans, device=dev)
    bsz, max_len = window.indices.shape
    c, _, h, w = clips[0]["latents"].shape
    dtype = clips[0]["latents"].dtype

    win_latents = torch.zeros((bsz, c, max_len, h, w), dtype=dtype)
    for i, (clip, plan) in enumerate(zip(clips, plans, strict=True)):
        indices = plan["indices"]
        idx_t = torch.tensor(indices, dtype=torch.long)
        sliced = clip["latents"].index_select(1, idx_t).clone()
        if indices[0] == 0:
            sliced[:, :1] = clip["first_image"]
        win_latents[i, :, : len(indices)] = sliced

    camera = {
        "c2w": torch.stack([clip["c2w"] for clip in clips], dim=0).to(dev),
        "intrinsics": torch.stack([clip["intrinsics"] for clip in clips], dim=0).to(dev),
        "present": torch.ones((bsz,), dtype=torch.bool, device=dev),
    }

    max_t = max(clip["text_tokens"].shape[0] for clip in clips)
    text_dim = clips[0]["text_tokens"].shape[1]
    text_dtype = clips[0]["text_tokens"].dtype
    tokens = torch.zeros((bsz, max_t, text_dim), dtype=text_dtype)
    mask = torch.zeros((bsz, max_t), dtype=torch.bool)
    for i, clip in enumerate(clips):
        t_len = clip["text_tokens"].shape[0]
        tokens[i, :t_len] = clip["text_tokens"]
        mask[i, :t_len] = clip["text_mask"]

    return {
        "keys": tuple(clip["key"] for clip in clips),
        "latents": win_latents.to(dev),
        "window": window,
        "camera": camera,
        "text": (tokens.to(dev), mask.to(dev)),
        "clip_ids": tuple(clip_ids),
        "window_indices": tuple(window_indices),
        "num_windows": tuple(num_windows),
        "is_chain_head": tuple(is_chain_head),
    }


class ClipWindowCursor:
    """Deterministic, checkpointable per-rank clip/window sampler.

    Supports two sampling modes:
      - ``mode="random_window"`` (Stage 1 Wan): independently draw one clip and one complete window per item.
      - ``mode="chain"`` (Stage 1 LTX / Stage 2 / Stage 3): walk consecutive complete windows of each
        clip with optional ``phase_stagger=True`` so ranks start at staggered offsets across the clip.
    """

    def __init__(
        self,
        pool: WanEncodedPool | LTXGroupedPool,
        layout: StreamLayout,
        *,
        batch_size: int,
        seed: int,
        rank: int = 0,
        mode: str = "chain",
        phase_stagger: bool = True,
        train_partial_chunk: bool = False,
        first_window_prob: float = 0.0,
    ) -> None:
        if mode not in ("random_window", "chain"):
            raise ValueError(f"Unsupported cursor mode: {mode!r}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.pool = pool
        self.layout = layout
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.rank = int(rank)
        self.mode = mode
        self.phase_stagger = bool(phase_stagger)
        self.train_partial_chunk = bool(train_partial_chunk)
        self.first_window_prob = float(first_window_prob)

        self._draw_counter: int = 0
        # Active chain slot state per lane in batch: (clip_draw_id, clip_idx, win_idx, total_wins)
        self._lanes: list[tuple[int, int, int, int] | None] = [None] * self.batch_size
        self._lane_clips: list[dict[str, Any] | None] = [None] * self.batch_size

    def state_dict(self) -> dict[str, Any]:
        return {
            "fingerprint": self.pool.fingerprint,
            "mode": self.mode,
            "batch_size": self.batch_size,
            "rank": self.rank,
            "draw_counter": self._draw_counter,
            "lanes": list(self._lanes),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state["fingerprint"] != self.pool.fingerprint:
            raise ValueError(
                f"Dataset fingerprint mismatch on resume: saved={state['fingerprint']} vs current={self.pool.fingerprint}"
            )
        if state["mode"] != self.mode or state["batch_size"] != self.batch_size:
            raise ValueError("Cursor mode or batch_size changed across resume")
        self._draw_counter = int(state["draw_counter"])
        self._lanes = [None if x is None else tuple(x) for x in state["lanes"]]
        self._lane_clips = [None] * self.batch_size

    def _draw_clip_idx(self) -> tuple[int, int]:
        draw_id = self._draw_counter
        self._draw_counter += 1
        r = random.Random(combine_seed(self.seed, "clip", self.rank, draw_id))
        return draw_id, r.randrange(len(self.pool))

    def next_batch(self, *, device: torch.device | str = "cpu") -> dict[str, Any]:
        clips: list[dict[str, Any]] = []
        plans: list[dict[str, Any]] = []
        clip_ids: list[str] = []
        win_indices: list[int] = []
        num_wins: list[int] = []
        heads: list[bool] = []

        if self.mode == "random_window":
            for _ in range(self.batch_size):
                draw_id, clip_idx = self._draw_clip_idx()
                clip = self.pool[clip_idx]
                all_plans = self.layout.plan(clip["latents"].shape[1], partial=self.train_partial_chunk)
                r = random.Random(combine_seed(self.seed, "window", self.rank, draw_id))
                if self.first_window_prob > 0.0 and r.random() < self.first_window_prob:
                    w_idx = 0
                else:
                    w_idx = r.randrange(len(all_plans))
                clips.append(clip)
                plans.append(all_plans[w_idx])
                clip_ids.append(f"{self.rank}:{draw_id}")
                win_indices.append(w_idx)
                num_wins.append(len(all_plans))
                heads.append(True)
        else:
            for lane in range(self.batch_size):
                slot = self._lanes[lane]
                if slot is None:
                    draw_id, clip_idx = self._draw_clip_idx()
                    clip = self.pool[clip_idx]
                    all_plans = self.layout.plan(clip["latents"].shape[1], partial=self.train_partial_chunk)
                    total = len(all_plans)
                    length = total
                    if draw_id < self.batch_size and self.phase_stagger:
                        phase = (self.rank + round(lane * total / max(self.batch_size, 1))) % total
                        length = max(1, total - phase)
                    elif self.first_window_prob > 0.0:
                        r = random.Random(combine_seed(self.seed, "first_win_chain", self.rank, draw_id))
                        if r.random() < self.first_window_prob:
                            length = 1
                    w_idx = 0
                    self._lane_clips[lane] = clip
                    is_head = True
                else:
                    draw_id, clip_idx, w_idx, length = slot
                    clip = self._lane_clips[lane]
                    if clip is None:
                        clip = self.pool[clip_idx]
                        self._lane_clips[lane] = clip
                    all_plans = self.layout.plan(clip["latents"].shape[1], partial=self.train_partial_chunk)
                    is_head = w_idx == 0

                clips.append(clip)
                plans.append(all_plans[w_idx])
                clip_ids.append(f"{self.rank}:{lane}:{draw_id}")
                win_indices.append(w_idx)
                num_wins.append(length)
                heads.append(is_head)

                if w_idx + 1 < length:
                    self._lanes[lane] = (draw_id, clip_idx, w_idx + 1, length)
                else:
                    self._lanes[lane] = None
                    self._lane_clips[lane] = None

        return collate_clips(
            clips,
            plans,
            clip_ids=clip_ids,
            window_indices=win_indices,
            num_windows=num_wins,
            is_chain_head=heads,
            device=device,
        )


RELEASED_DATASETS: dict[str, dict[str, int | str]] = {
    "wan2.2-ti2v-5b-229f": {"shards": 26, "expected_samples": 10080},
    "ltx-2.3-22b-231f": {"shards": 26, "expected_samples": 10080},
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract_tar(tar_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with tarfile.open(tar_path, "r") as tar:
        for member in tar.getmembers():
            target = (dest_dir / member.name).resolve()
            if not str(target).startswith(str(dest_resolved) + os.sep) and target != dest_resolved:
                raise ValueError(f"Unsafe tar member path {member.name!r} in {tar_path}")
        tar.extractall(path=dest_dir)


def verify_extracted_dataset(dataset_dir: Path, *, check_hashes: bool = False) -> int:
    """Verify all members listed in ``files.jsonl`` exist with exact byte sizes (and optional SHA-256)."""
    index_path = dataset_dir / "files.jsonl"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing files.jsonl in {dataset_dir}")
    count = 0
    with index_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            member = dataset_dir / row["path"]
            if not member.is_file():
                raise FileNotFoundError(f"Missing extracted member {member}")
            actual_size = member.stat().st_size
            if actual_size != int(row["bytes"]):
                raise ValueError(f"Size mismatch for {member}: {actual_size} != {row['bytes']}")
            if check_hashes and _sha256_file(member) != row["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {member}")
            count += 1
    if count == 0:
        raise ValueError(f"Empty files.jsonl in {dataset_dir}")
    return count


def unpack_dataset(
    tar_dir: str | Path,
    out_dir: str | Path,
    *,
    verify_member_hashes: bool = False,
) -> Path:
    """Atomically extract locally downloaded ``shard-*.tar`` archives and verify ``files.jsonl``."""
    src_dir = Path(tar_dir).expanduser().resolve()
    final_dir = Path(out_dir).expanduser().resolve()
    files_index = src_dir / "files.jsonl"
    if not files_index.is_file():
        raise FileNotFoundError(f"Missing files.jsonl in {src_dir}")
    shards = sorted(src_dir.glob("shard-*.tar"))
    if not shards:
        raise FileNotFoundError(f"No shard-*.tar files found in {src_dir}")

    final_dir.parent.mkdir(parents=True, exist_ok=True)
    partial_dir = final_dir.with_name(final_dir.name + ".partial")
    if partial_dir.exists():
        shutil.rmtree(partial_dir)
    partial_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(files_index, partial_dir / "files.jsonl")
    for shard in shards:
        _safe_extract_tar(shard, partial_dir)

    verify_extracted_dataset(partial_dir, check_hashes=verify_member_hashes)
    if final_dir.exists():
        shutil.rmtree(final_dir)
    os.replace(partial_dir, final_dir)
    return final_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Extract and verify locally downloaded Relay Forcing dataset shards.")
    parser.add_argument("tar_dir", type=Path, help="Directory containing downloaded files.jsonl and shard-*.tar files.")
    parser.add_argument("--out", type=Path, required=True, help="Destination directory for extracted dataset.")
    parser.add_argument("--verify-hashes", action="store_true", help="Check SHA-256 of every extracted member.")
    args = parser.parse_args(argv)
    out = unpack_dataset(args.tar_dir, args.out, verify_member_hashes=args.verify_hashes)
    print(f"Prepared dataset ready at {out}")


if __name__ == "__main__":
    main()
