# SPDX-License-Identifier: Apache-2.0
"""Image loading and streaming ffmpeg MP4 encoding."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor


def _find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    for candidate in (
        Path(sys.executable).parent / "ffmpeg",
        Path(sys.executable).resolve().parent / "ffmpeg",
        Path(sys.prefix) / "bin" / "ffmpeg",
    ):
        if candidate.is_file():
            return str(candidate)
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass
    raise FileNotFoundError("ffmpeg not found on PATH, alongside Python, or via imageio-ffmpeg")


def read_image(path: str | Path, *, height: int | None = None, width: int | None = None) -> Tensor:
    """Load RGB image as fp32 tensor [3, H, W] in [-1, 1], optionally center-cropped/resized."""
    img = Image.open(path).convert("RGB")
    if height is not None and width is not None and img.size != (width, height):
        src_w, src_h = img.size
        scale = max(width / src_w, height / src_h)
        new_w, new_h = int(round(src_w * scale)), int(round(src_h * scale))
        img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
        left = (new_w - width) // 2
        top = (new_h - height) // 2
        img = img.crop((left, top, left + width, top + height))
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


class VideoWriter:
    """Streams uint8 RGB chunks [T, H, W, 3] to an MP4 atomically via temporary sibling file."""

    def __init__(self, path: str | Path, *, fps: int = 16, crf: int = 18) -> None:
        self.path = Path(path)
        self.tmp_path = self.path.with_name(self.path.name + ".part.mp4")
        self.fps = int(fps)
        self.crf = int(crf)
        self._proc: subprocess.Popen[bytes] | None = None
        self._size: tuple[int, int] | None = None

    def _start(self, height: int, width: int) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            _find_ffmpeg(),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(self.fps),
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            str(self.crf),
            "-movflags",
            "+faststart",
            str(self.tmp_path),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self._size = (height, width)

    def write(self, frames: Tensor | np.ndarray) -> None:
        arr = frames.detach().cpu().numpy() if isinstance(frames, Tensor) else np.asarray(frames)
        if arr.ndim != 4 or arr.shape[-1] != 3:
            raise ValueError(f"VideoWriter expects [T, H, W, 3], got shape {arr.shape}")
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        _, h, w, _ = arr.shape
        if self._proc is None:
            self._start(h, w)
        elif self._size != (h, w):
            raise ValueError(f"Frame size changed from {self._size} to {(h, w)}")
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write(np.ascontiguousarray(arr).tobytes())

    def close(self, *, commit: bool = True) -> None:
        if self._proc is None:
            return
        assert self._proc.stdin is not None
        self._proc.stdin.close()
        rc = self._proc.wait()
        self._proc = None
        if rc != 0 or not commit:
            if self.tmp_path.exists():
                self.tmp_path.unlink()
            if rc != 0:
                raise RuntimeError(f"ffmpeg exited with code {rc} writing {self.path}")
            return
        os.replace(self.tmp_path, self.path)

    def __enter__(self) -> VideoWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(commit=exc_type is None)


def write_video(frames: Tensor | np.ndarray, path: str | Path, *, fps: int = 16, crf: int = 18) -> Path:
    with VideoWriter(path, fps=fps, crf=crf) as writer:
        writer.write(frames)
    return Path(path)
