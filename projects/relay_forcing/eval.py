# SPDX-License-Identifier: Apache-2.0
"""Self-contained single-GPU and multi-GPU evaluation for Relay Forcing outputs.

Computes the benchmark metrics reported in the paper:
- camera: Pi3/Pi3X pose estimation with orthogonal Procrustes W2C alignment (RotErr, TransErr, CamMC).
- vbench: VBench 0.1.5 quality dimensions and weighted overall quality score.

Runs identically on 1 GPU (`python -m projects.relay_forcing.eval ...`) or N GPUs
(`torchrun --nproc_per_node=8 -m projects.relay_forcing.eval ...`) in the dedicated
Python 3.10 environment defined in `requirements-eval.txt`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from common import dist


PI3_PIXEL_LIMIT = 255000

VBENCH_QUALITY_DIMS = (
    "subject_consistency",
    "background_consistency",
    "temporal_flickering",
    "motion_smoothness",
    "aesthetic_quality",
    "imaging_quality",
    "dynamic_degree",
)

# Official VBench min/max bounds and quality-score weights (dynamic_degree counts 0.5).
VBENCH_NORMALIZE = {
    "subject_consistency": (0.1462, 1.0),
    "background_consistency": (0.2615, 1.0),
    "temporal_flickering": (0.6293, 1.0),
    "motion_smoothness": (0.706, 0.9975),
    "dynamic_degree": (0.0, 1.0),
    "aesthetic_quality": (0.0, 1.0),
    "imaging_quality": (0.0, 1.0),
    "overall_consistency": (0.0, 0.364),
}

VBENCH_QUALITY_WEIGHTS = {
    "subject_consistency": 1.0,
    "background_consistency": 1.0,
    "temporal_flickering": 1.0,
    "motion_smoothness": 1.0,
    "aesthetic_quality": 1.0,
    "imaging_quality": 1.0,
    "dynamic_degree": 0.5,
}


# ---------------------------------------------------------------------------
# Case discovery & media/camera I/O
# ---------------------------------------------------------------------------


def load_gt_c2w(path: str | Path) -> np.ndarray:
    """Load ground-truth OpenCV camera-to-world trajectory as float64 [F, 4, 4]."""
    p = Path(path)
    if p.suffix == ".npz":
        with np.load(p, allow_pickle=False) as data:
            for key in ("c2w", "poses", "extrinsics"):
                if key in data:
                    arr = np.asarray(data[key], dtype=np.float64)
                    break
            else:
                raise KeyError(f"No camera pose array found in {p}")
    elif p.suffix == ".pt":
        raw = torch.load(p, map_location="cpu", weights_only=True)
        arr = (raw["c2w"] if isinstance(raw, dict) else raw).detach().cpu().numpy().astype(np.float64)
    elif p.suffix == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        arr = np.asarray(raw["c2w"] if isinstance(raw, dict) and "c2w" in raw else raw["poses"], dtype=np.float64)
    else:
        raise ValueError(f"Unsupported camera track format: {p}")
    if arr.ndim != 3 or arr.shape[1:] != (4, 4):
        raise ValueError(f"Expected camera poses with shape [F, 4, 4], got {arr.shape} in {p}")
    return arr


def _infer_split(case_id: str, video_path: Path, root: Path, meta: dict[str, Any]) -> str:
    if meta.get("split"):
        return str(meta["split"])
    if "__" in case_id:
        return case_id.split("__", 1)[0]
    rel = video_path.relative_to(root)
    if len(rel.parts) > 1:
        return rel.parts[0]
    return "all"


def discover_cases(
    input_dir: str | Path,
    *,
    cases_yaml: str | Path | None = None,
    default_fps: int = 16,
) -> list[dict[str, Any]]:
    """Discover rendered `.mp4` videos and pair each with prompt, camera track, and split."""
    root = Path(input_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Evaluation input directory not found: {root}")

    yaml_lookup: dict[str, dict[str, Any]] = {}
    if cases_yaml is not None:
        yaml_path = Path(cases_yaml).resolve()
        rows = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError(f"Expected a YAML list of cases in {yaml_path}")
        for row in rows:
            item = dict(row)
            if "camera_path" in item:
                raw = Path(item["camera_path"])
                rel = yaml_path.parent / raw
                item["camera_path"] = str(raw if raw.is_absolute() else (rel.resolve() if rel.exists() else raw.resolve()))
            yaml_lookup[str(item["case_id"])] = item

    cases: list[dict[str, Any]] = []
    for video_path in sorted(root.rglob("*.mp4")):
        stem = video_path.stem
        case_id = stem.removesuffix("_generated")
        meta: dict[str, Any] = {}
        case_json = video_path.with_suffix(".case.json")
        if case_json.is_file():
            meta.update(json.loads(case_json.read_text(encoding="utf-8")))
        ref_json = video_path.with_suffix(".reference.json")
        if ref_json.is_file():
            ref = json.loads(ref_json.read_text(encoding="utf-8"))
            for key in ("camera_path", "case_key", "split"):
                if key in ref and key not in meta:
                    meta[key] = ref[key]
        if case_id in yaml_lookup:
            for key, value in yaml_lookup[case_id].items():
                meta.setdefault(key, value)
        cid = str(meta.get("case_id") or meta.get("case_key") or case_id)
        cam_raw = meta.get("camera_path")
        cases.append(
            {
                "case_id": cid,
                "split": _infer_split(cid, video_path, root, meta),
                "video_path": video_path,
                "camera_path": Path(cam_raw) if cam_raw else None,
                "prompt": str(meta.get("prompt", "")),
                "fps": int(meta.get("fps", default_fps)),
            }
        )
    if not cases:
        raise FileNotFoundError(f"No .mp4 files found under {root}")
    return cases


def read_video_frames(path: str | Path, indices: Sequence[int] | None = None) -> dict[int, np.ndarray]:
    """Decode all RGB uint8 frames (or only `indices`) from an MP4 via PyAV."""
    import av

    wanted = None if indices is None else set(indices)
    frames: dict[int, np.ndarray] = {}
    with av.open(str(path)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if wanted is None or index in wanted:
                frames[index] = frame.to_ndarray(format="rgb24")
            if wanted is not None and len(frames) == len(wanted):
                break
    return frames


# ---------------------------------------------------------------------------
# Camera accuracy (Pi3 / Pi3X + orthogonal Procrustes W2C alignment)
# ---------------------------------------------------------------------------


def pi3_resize_shape(width: int, height: int, *, pixel_limit: int = PI3_PIXEL_LIMIT) -> tuple[int, int]:
    """Match Pi3's frame resizing (<= 255k pixels, width and height multiples of 14)."""
    scale = math.sqrt(pixel_limit / (width * height))
    target_w, target_h = width * scale, height * scale
    k, m = round(target_w / 14), round(target_h / 14)
    while (k * 14) * (m * 14) > pixel_limit:
        if k / max(m, 1) > target_w / target_h:
            k -= 1
        else:
            m -= 1
    return max(1, k) * 14, max(1, m) * 14


def relative_to_first(c2w: np.ndarray) -> np.ndarray:
    """Express a sequence of [F, 4, 4] camera poses relative to frame 0."""
    c2w = np.asarray(c2w, dtype=np.float64)
    return np.concatenate([np.eye(4, dtype=np.float64)[None], np.linalg.inv(c2w[:1]) @ c2w[1:]], axis=0)


def inverse_se3(poses: np.ndarray) -> np.ndarray:
    """Invert batched SE(3) transforms [F, 4, 4]."""
    out = np.tile(np.eye(4, dtype=np.float64), (len(poses), 1, 1))
    rot = poses[:, :3, :3]
    out[:, :3, :3] = rot.transpose(0, 2, 1)
    out[:, :3, 3] = -np.einsum("nji,nj->ni", rot, poses[:, :3, 3])
    return out


def align_w2c(src_w2c: np.ndarray, tgt_w2c: np.ndarray, *, eps: float = 1e-9) -> tuple[np.ndarray, np.ndarray, float]:
    """Orthogonal Procrustes rotation + least-squares scale and translation in W2C space."""
    r_src, r_tgt = src_w2c[:, :3, :3], tgt_w2c[:, :3, :3]
    cov = np.einsum("nji,njk->nik", r_tgt, r_src).mean(0)
    u, _, vt = np.linalg.svd(cov)
    rotation = vt.T @ u.T
    a = np.einsum("ni,nij->nj", src_w2c[:, :3, 3], r_src)
    b = np.einsum("ni,nij->nj", tgt_w2c[:, :3, 3], r_src)
    a_mu, b_mu = a.mean(0, keepdims=True), b.mean(0, keepdims=True)
    scale = float(((a - a_mu) * (b - b_mu)).mean() / max(float(((a - a_mu) ** 2).mean()), eps))
    shift = b_mu - scale * a_mu
    return rotation, shift, scale


def align_and_score_poses(gt_c2w: np.ndarray, pred_c2w: np.ndarray) -> dict[str, float]:
    """Compute RotErr (deg), TransErr, and CamMC after first-frame relativization and W2C alignment."""
    gt_rel = relative_to_first(gt_c2w)
    pred_rel = relative_to_first(pred_c2w)
    w2c_gt, w2c_pred = inverse_se3(gt_rel), inverse_se3(pred_rel)
    rotation, shift, scale = align_w2c(w2c_pred, w2c_gt)
    r_src, t_src = w2c_pred[:, :3, :3], w2c_pred[:, :3, 3]
    aligned_w2c = np.tile(np.eye(4, dtype=np.float64), (len(pred_rel), 1, 1))
    aligned_w2c[:, :3, :3] = r_src @ rotation
    aligned_w2c[:, :3, 3] = np.einsum("nij,j->ni", r_src, shift[0]) + scale * t_src
    aligned_c2w = inverse_se3(aligned_w2c)
    cos = (np.einsum("nji,nji->n", gt_rel[:, :3, :3], aligned_c2w[:, :3, :3]) - 1.0) / 2.0
    rot_err = float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))).mean())
    trans_err = float(np.linalg.norm(gt_rel[:, :3, 3] - aligned_c2w[:, :3, 3], axis=1).mean())
    cam_mc = float(np.linalg.norm((gt_rel[:, :3, :4] - aligned_c2w[:, :3, :4]).reshape(len(gt_rel), 12), axis=1).mean())
    return {"rot_err": rot_err, "trans_err": trans_err, "cam_mc": cam_mc, "scale": scale}


def _load_pi3_model(
    ckpt: str | Path,
    *,
    pi3_repo: str | Path | None,
    pi3_model: str,
    device: torch.device,
):
    if pi3_repo is not None:
        repo_str = str(Path(pi3_repo).resolve())
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
    ckpt_path = Path(ckpt).expanduser().resolve()
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Pi3 checkpoint not found: {ckpt_path}")

    kind = pi3_model
    if kind == "auto":
        cfg_file = ckpt_path / "config.json" if ckpt_path.is_dir() else ckpt_path.parent / "config.json"
        if cfg_file.is_file() and "pi3x" in cfg_file.read_text(encoding="utf-8").lower():
            kind = "pi3x"
        elif "pi3x" in ckpt_path.name.lower():
            kind = "pi3x"
        else:
            kind = "pi3"

    if kind == "pi3x":
        from pi3.models.pi3x import Pi3X

        model = Pi3X.from_pretrained(str(ckpt_path))
        if hasattr(model, "disable_multimodal"):
            model.disable_multimodal()
    else:
        from pi3.models.pi3 import Pi3

        model = Pi3.from_pretrained(str(ckpt_path))
    return model.to(device).eval(), kind


def _resolve_skip_first(num_video_frames: int, num_gt_frames: int, mode: str) -> int:
    if mode == "true":
        return 1
    if mode == "false":
        return 0
    return 1 if num_video_frames == num_gt_frames + 1 else 0


def evaluate_camera_poses(
    cases: Sequence[dict[str, Any]],
    work_dir: Path,
    *,
    pi3_ckpt: str | Path,
    pi3_repo: str | Path | None = None,
    pi3_model: str = "auto",
    pose_stride: int = 4,
    skip_first_frame: str = "auto",
) -> dict[str, dict[str, Any]]:
    """Run Pi3/Pi3X across ranks and score each case's camera trajectory."""
    from PIL import Image

    out_dir = work_dir / "camera"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = dist.device()
    rank, world = dist.rank(), dist.world_size()
    mine = [case for i, case in enumerate(cases) if i % world == rank]
    pending = [case for case in mine if not (out_dir / f"{case['case_id']}.json").is_file()]

    if pending:
        model, kind = _load_pi3_model(pi3_ckpt, pi3_repo=pi3_repo, pi3_model=pi3_model, device=device)
        amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        for case in pending:
            if case["camera_path"] is None or not case["camera_path"].is_file():
                raise FileNotFoundError(f"Missing ground-truth camera track for case {case['case_id']}")
            gt_full = load_gt_c2w(case["camera_path"])
            all_frames = read_video_frames(case["video_path"])
            num_frames = len(all_frames)
            offset = _resolve_skip_first(num_frames, len(gt_full), skip_first_frame)
            sampled_video = list(range(offset, num_frames, pose_stride))
            sampled_gt = list(range(0, len(gt_full), pose_stride))
            n = min(len(sampled_video), len(sampled_gt))
            sampled_video, sampled_gt = sampled_video[:n], sampled_gt[:n]
            height, width = all_frames[sampled_video[0]].shape[:2]
            size = pi3_resize_shape(width, height)
            imgs = (
                torch.stack(
                    [
                        torch.from_numpy(
                            np.array(Image.fromarray(all_frames[idx]).resize(size, Image.Resampling.LANCZOS), copy=True)
                        )
                        for idx in sampled_video
                    ]
                )
                .permute(0, 3, 1, 2)
                .float()
                .div(255.0)
                .unsqueeze(0)
                .to(device)
            )
            with torch.no_grad(), torch.amp.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                out = model(imgs=imgs) if kind == "pi3x" else model(imgs)
            pred_c2w = out["camera_poses"][0].float().cpu().numpy().astype(np.float64)
            scores = align_and_score_poses(gt_full[sampled_gt], pred_c2w)
            record = {
                "case_id": case["case_id"],
                "split": case["split"],
                "num_sampled_frames": n,
                "stride": pose_stride,
                "resize": list(size),
                **scores,
                "poses": np.round(pred_c2w, 6).tolist(),
            }
            (out_dir / f"{case['case_id']}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    dist.barrier()
    return {
        case["case_id"]: json.loads((out_dir / f"{case['case_id']}.json").read_text(encoding="utf-8"))
        for case in cases
    }


# ---------------------------------------------------------------------------
# VBench visual quality
# ---------------------------------------------------------------------------


def _normalize_vbench_raw(dimension: str, value: float) -> float:
    # VBench reports imaging_quality on [0, 100] while other quality dims are in [0, 1].
    if dimension == "imaging_quality" and value > 1.0:
        return value / 100.0
    return value


def aggregate_vbench_quality(raw_means: dict[str, float]) -> float | None:
    """Compute weighted VBench quality overall score on [0, 100]."""
    if not set(VBENCH_QUALITY_WEIGHTS).issubset(raw_means):
        return None
    normalized = {}
    for dim in VBENCH_QUALITY_WEIGHTS:
        lo, hi = VBENCH_NORMALIZE[dim]
        normalized[dim] = (_normalize_vbench_raw(dim, raw_means[dim]) - lo) / (hi - lo)
    total_w = sum(VBENCH_QUALITY_WEIGHTS.values())
    return float(100.0 * sum(VBENCH_QUALITY_WEIGHTS[d] * normalized[d] for d in VBENCH_QUALITY_WEIGHTS) / total_w)


def evaluate_vbench(
    cases: Sequence[dict[str, Any]],
    work_dir: Path,
    *,
    dimensions: Sequence[str] = VBENCH_QUALITY_DIMS,
    vbench_cache: str | Path | None = None,
) -> dict[str, dict[str, float]]:
    """Run VBench 0.1.5 across all initialized distributed ranks and return {case_id: {dimension: score}}."""
    out_dir = work_dir / "vbench"
    input_dir = out_dir / "inputs"
    if dist.is_main():
        input_dir.mkdir(parents=True, exist_ok=True)
        for case in cases:
            link = input_dir / f"{case['case_id']}.mp4"
            if link.exists() or link.is_symlink():
                link.unlink()
            link.symlink_to(case["video_path"].resolve())
    dist.barrier()

    result_file = out_dir / "vbench_eval_results.json"
    if not result_file.is_file():
        if vbench_cache is not None:
            os.environ["VBENCH_CACHE_DIR"] = str(Path(vbench_cache).resolve())
        import vbench
        from vbench import VBench

        prompt_map = {f"{case['case_id']}.mp4": case["prompt"] for case in cases}
        bench = VBench(str(dist.device()), str(Path(vbench.__file__).parent / "VBench_full_info.json"), str(out_dir))
        kwargs: dict[str, Any] = dict(
            videos_path=str(input_dir),
            name="vbench",
            dimension_list=list(dimensions),
            local=True,
            mode="custom_input",
        )
        if any(prompt_map.values()):
            kwargs["prompt_list"] = prompt_map
        bench.evaluate(**kwargs)
    dist.barrier()

    per_video: dict[str, dict[str, float]] = defaultdict(dict)
    if result_file.is_file():
        for dim, (_, rows) in json.loads(result_file.read_text(encoding="utf-8")).items():
            for row in rows:
                stem = Path(row["video_path"]).stem
                per_video[stem][dim] = _normalize_vbench_raw(dim, float(row["video_results"]))
    return dict(per_video)


# ---------------------------------------------------------------------------
# Summary aggregation & CLI
# ---------------------------------------------------------------------------


def summarize_results(
    cases: Sequence[dict[str, Any]],
    *,
    camera: dict[str, dict[str, Any]] | None = None,
    vbench: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Aggregate per-case metrics into per-split and pooled summaries."""
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        by_split[case["split"]].append(case)

    splits: dict[str, dict[str, Any]] = {}
    for split, items in sorted(by_split.items()):
        cids = [c["case_id"] for c in items]
        entry: dict[str, Any] = {"scenes": len(items)}
        if camera:
            cam_rows = [camera[cid] for cid in cids if cid in camera]
            if cam_rows:
                entry["rot_err"] = float(np.mean([r["rot_err"] for r in cam_rows]))
                entry["trans_err"] = float(np.mean([r["trans_err"] for r in cam_rows]))
                entry["cam_mc"] = float(np.mean([r["cam_mc"] for r in cam_rows]))
        if vbench:
            vb_rows = [vbench[cid] for cid in cids if cid in vbench]
            if vb_rows:
                dims = sorted({d for row in vb_rows for d in row})
                raw_means = {
                    d: float(np.mean([row[d] for row in vb_rows if d in row]))
                    for d in dims
                    if all(d in row for row in vb_rows)
                }
                overall = aggregate_vbench_quality(raw_means)
                if overall is not None:
                    entry["vbench"] = overall
                entry["vbench_raw"] = raw_means
        splits[split] = entry

    scalar_keys = ("vbench", "rot_err", "trans_err", "cam_mc")
    pooled = {
        key: float(np.mean([entry[key] for entry in splits.values() if key in entry]))
        for key in scalar_keys
        if any(key in entry for entry in splits.values())
    }
    return {"num_cases": len(cases), "splits": splits, "pooled": pooled}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory of rendered .mp4 outputs from infer.py")
    parser.add_argument("--out", type=Path, required=True, help="Output summary JSON path")
    parser.add_argument("--work-dir", type=Path, help="Cache directory for per-case scores (default: <out>.work)")
    parser.add_argument("--cases", type=Path, help="Optional evaluation cases YAML (used if .case.json files are absent)")
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=("camera", "vbench"),
        default=("camera", "vbench"),
        help="Metrics to compute (default: camera vbench)",
    )
    parser.add_argument("--pi3-ckpt", type=Path, default=Path("checkpoints/Pi3"), help="Local Pi3 or Pi3X weights path")
    parser.add_argument("--pi3-repo", type=Path, help="Optional path to cloned https://github.com/yyfz/Pi3 repo")
    parser.add_argument("--pi3-model", choices=("auto", "pi3", "pi3x"), default="auto")
    parser.add_argument("--pose-stride", type=int, default=4, help="Frame stride for Pi3 pose estimation (default: 4)")
    parser.add_argument("--skip-first-frame", choices=("auto", "true", "false"), default="auto")
    parser.add_argument("--vbench-dims", nargs="+", default=list(VBENCH_QUALITY_DIMS))
    parser.add_argument("--vbench-cache", type=Path, help="Optional VBench model cache directory")
    parser.add_argument("--fps", type=int, default=16, help="Fallback FPS when absent from .case.json")
    args = parser.parse_args(argv)

    dist.init_distributed()
    try:
        # Initialize CUDA before loading PyAV/FFmpeg libraries to avoid driver conflicts.
        if torch.cuda.is_available():
            torch.zeros(1, device=dist.device())

        cases = discover_cases(args.input_dir, cases_yaml=args.cases, default_fps=args.fps)
        work_dir = (args.work_dir or args.out.with_suffix(".work")).resolve()
        metrics = set(args.metrics)

        cam_res = (
            evaluate_camera_poses(
                cases,
                work_dir,
                pi3_ckpt=args.pi3_ckpt,
                pi3_repo=args.pi3_repo,
                pi3_model=args.pi3_model,
                pose_stride=args.pose_stride,
                skip_first_frame=args.skip_first_frame,
            )
            if "camera" in metrics
            else None
        )
        vb_res = (
            evaluate_vbench(cases, work_dir, dimensions=args.vbench_dims, vbench_cache=args.vbench_cache)
            if "vbench" in metrics
            else None
        )

        if dist.is_main():
            summary = summarize_results(cases, camera=cam_res, vbench=vb_res)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            compact = {
                split: {k: round(v, 4) for k, v in vals.items() if isinstance(v, (int, float))}
                for split, vals in [*summary["splits"].items(), ("pooled", summary["pooled"])]
            }
            print(json.dumps(compact, indent=2))
    finally:
        dist.destroy_distributed()


if __name__ == "__main__":
    main()
