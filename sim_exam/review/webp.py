"""Animated WebP review previews that fit the chat panel's inline size limit.

The chat renders an animated WebP inline only below a size limit; larger files
show a download card. Frames are streamed into libwebp's animation encoder
through Pillow, which keeps only compressed data in memory. ffmpeg's
``libwebp_anim`` is not used: it blends each frame's changed region over the
previous lossy frame, and slowly changing shadows then accumulate visible
blocks. ``fit_webp`` re-encodes a source clip, lowering quality first and
resolution second, until it fits. Frames are never interpolated or
duplicated: the frame rate stays the source's measured rate.

``python -m sim_exam review webp SOURCE`` converts other videos or frame
folders (``render --video`` already writes ``trajectory.webp``)::

    python -m sim_exam review webp data/runs/x/offline/overview/trajectory.mp4 --start 30 --end 37
    python -m sim_exam review webp data/runs/x/frames --fps 2

The preview is for viewing only; ``summary.json`` and the trajectory decide
the result.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
from PIL import Image

# 3.7 and 10.3 MB previewed inline in the review chat; 20.6 MB showed a
# download card. Keep a margin below the largest size known to work.
INLINE_LIMIT_MB = 10.0
QUALITY_LADDER = (85, 80, 75, 70)
SCALE_LADDER = (1.0, 0.75, 0.5)
# libwebp/gif2webp defaults for lossy animation.
KEYFRAME_MIN, KEYFRAME_MAX = 3, 5


class AnimatedWebPWriter:
    """Stream RGB frames to an animated WebP with a fixed frame rate."""

    def __init__(self, path, size, fps, *, quality=90, method=4):
        from PIL import _webp

        if not 1 <= quality <= 100 or fps <= 0:
            raise ValueError("WebP quality must be 1-100 and fps positive")
        self.path = Path(path)
        self.size = tuple(size)
        self.quality = quality
        self.method = method
        self.step_ms = 1000.0 / fps
        self.timestamp = 0.0
        self.frames = 0
        self._encoder = _webp.WebPAnimEncoder(
            self.size, 0, 0, False, KEYFRAME_MIN, KEYFRAME_MAX, False, False
        )

    def send(self, frame):
        image = frame if isinstance(frame, Image.Image) else Image.fromarray(frame)
        if image.mode != "RGB":
            image = image.convert("RGB")
        if image.size != self.size:
            image = image.resize(self.size, Image.LANCZOS)
        self._encoder.add(
            image.getim(), round(self.timestamp), False, self.quality, 100, self.method
        )
        self.timestamp += self.step_ms
        self.frames += 1

    def close(self):
        if self._encoder is None:
            return
        self._encoder.add(None, round(self.timestamp), False, self.quality, 100, 0)
        data = self._encoder.assemble("", "", "")
        self._encoder = None
        if data is None:
            raise OSError("libwebp returned no animation data")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".partial.webp")
        temporary.write_bytes(data)
        temporary.replace(self.path)


def video_frames(path, *, stride=1, start_s=0.0, end_s=None):
    """Return (frame factory, output fps, (width, height)) for a video file."""
    import cv2

    probe = cv2.VideoCapture(str(path))
    if not probe.isOpened():
        raise OSError(f"Cannot open video: {path}")
    fps = probe.get(cv2.CAP_PROP_FPS) or 10.0
    size = (
        int(probe.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    probe.release()

    def frames():
        capture = cv2.VideoCapture(str(path))
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            time = index / fps
            if end_s is not None and time > end_s:
                break
            if time >= start_s and index % stride == 0:
                yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            index += 1
        capture.release()

    return frames, fps / stride, size


def folder_frames(path, *, stride=1):
    """Return (frame factory, (width, height)) for a folder of frame images."""
    files = sorted(
        p for p in Path(path).iterdir() if p.suffix.lower() in {".png", ".jpg"}
    )
    if not files:
        raise OSError(f"No PNG/JPG frames in {path}")
    with Image.open(files[0]) as first:
        size = first.size

    def frames():
        for file in files[::stride]:
            with Image.open(file) as image:
                yield np.asarray(image.convert("RGB"))

    return frames, size


def encode(frames: Iterable, output, size, fps, *, quality):
    writer = AnimatedWebPWriter(output, size, fps, quality=quality)
    for frame in frames:
        writer.send(frame)
    writer.close()
    return output.stat().st_size


def fit_webp(
    frames: Callable[[], Iterable],
    output,
    *,
    size,
    fps,
    max_mb: float = INLINE_LIMIT_MB,
    max_quality: int = 90,
) -> dict:
    """Encode the sharpest WebP under ``max_mb``; returns the chosen settings.

    ``frames`` is called once per attempt and must yield RGB frames anew.
    """
    output = Path(output)
    budget = max_mb * 1e6
    attempts = []
    qualities = [max_quality, *[q for q in QUALITY_LADDER if q < max_quality]]
    for scale in SCALE_LADDER:
        width = max(16, round(size[0] * scale / 2) * 2)
        height = max(16, round(size[1] * scale / 2) * 2)
        for quality in qualities:
            written = encode(frames(), output, (width, height), fps, quality=quality)
            attempts.append(
                {"width": width, "height": height, "quality": quality, "bytes": written}
            )
            if written <= budget:
                return {
                    **attempts[-1],
                    "max_mb": max_mb,
                    "fits": True,
                    "attempts": attempts,
                }
    # Nothing fit: the smallest attempt stays on disk; report it honestly.
    return {**attempts[-1], "max_mb": max_mb, "fits": False, "attempts": attempts}


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m sim_exam review webp",
        description="Convert a video or a folder of frames to an animated WebP "
        "that fits the chat panel's inline limit.",
    )
    parser.add_argument("source", type=Path, help="video file or folder of frames")
    parser.add_argument("--output", type=Path, help="default: next to the source")
    parser.add_argument("--width", type=int, help="default: keep the source width")
    parser.add_argument("--fps", type=float, help="default: source rate / stride")
    parser.add_argument("--stride", type=int, default=1, help="keep every Nth frame")
    parser.add_argument("--start", type=float, default=0.0, help="clip start (s)")
    parser.add_argument("--end", type=float, help="clip end (s)")
    parser.add_argument("--quality", type=int, default=90, help="highest quality")
    parser.add_argument(
        "--max-mb",
        type=float,
        default=INLINE_LIMIT_MB,
        help=f"fit under this size (default {INLINE_LIMIT_MB:g}; 0 disables)",
    )
    args = parser.parse_args(argv)
    if args.stride < 1 or (args.width is not None and args.width < 16):
        parser.error("Stride must be positive and width at least 16 px")
    if not 1 <= args.quality <= 100:
        parser.error("Quality must be 1-100")
    if args.source.is_dir():
        frames, size = folder_frames(args.source, stride=args.stride)
        # Frame folders carry no rate; episode frames are sampled at 10 Hz.
        fps = 10.0 / args.stride
    else:
        frames, fps, size = video_frames(
            args.source, stride=args.stride, start_s=args.start, end_s=args.end
        )
    fps = args.fps or fps
    if args.width:
        size = (args.width, round(size[1] * args.width / size[0] / 2) * 2)
    output = args.output or args.source.with_suffix(".webp")
    if args.max_mb:
        result = fit_webp(
            frames,
            output,
            size=size,
            fps=fps,
            max_mb=args.max_mb,
            max_quality=args.quality,
        )
        width, height, quality = result["width"], result["height"], result["quality"]
        if not result["fits"]:
            print(
                f"Warning: still over {args.max_mb:g} MB at the smallest setting; "
                "cut a shorter clip with --start/--end or use --stride"
            )
    else:
        encode(frames(), output, size, fps, quality=args.quality)
        (width, height), quality = size, args.quality
    megabytes = output.stat().st_size / 1e6
    print(f"{output}  {width}x{height}  q{quality}  {fps:g} fps  {megabytes:.1f} MB")
