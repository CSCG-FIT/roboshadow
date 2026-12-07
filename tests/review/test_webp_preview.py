"""Animated WebP review previews: timing, streaming and size fitting."""

import numpy as np
from PIL import Image

from sim_exam.review.webp import AnimatedWebPWriter, fit_webp, folder_frames, main


def moving_frames(count=12, size=(96, 64), seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    for index in range(count):
        yield np.roll(base, index * 3, axis=1)


def test_writer_streams_frames_at_measured_rate(tmp_path):
    path = tmp_path / "clip.webp"
    writer = AnimatedWebPWriter(path, (96, 64), 10, quality=80)
    for frame in moving_frames():
        writer.send(frame)
    writer.close()
    with Image.open(path) as image:
        assert image.format == "WEBP" and image.is_animated
        assert image.n_frames == 12 and image.size == (96, 64)
        image.seek(3)
        image.load()
        assert (image.info["timestamp"], image.info["duration"]) == (300, 100)
    assert not (tmp_path / "clip.partial.webp").exists()


def test_fit_lowers_quality_then_size_until_under_budget(tmp_path):
    path = tmp_path / "fit.webp"
    unconstrained = fit_webp(
        moving_frames, path, size=(96, 64), fps=10, max_mb=100, max_quality=90
    )
    assert unconstrained["fits"] and unconstrained["quality"] == 90
    budget_mb = unconstrained["bytes"] * 0.6 / 1e6
    fitted = fit_webp(
        moving_frames, path, size=(96, 64), fps=10, max_mb=budget_mb, max_quality=90
    )
    assert fitted["fits"] and path.stat().st_size <= budget_mb * 1e6
    first = fitted["attempts"][0]
    assert (first["width"], first["quality"]) == (96, 90)
    assert (fitted["width"], fitted["quality"]) != (96, 90)


def test_folder_frames_keep_order_and_size(tmp_path):
    for index, frame in enumerate(moving_frames(count=3)):
        Image.fromarray(frame).save(tmp_path / f"frame-{index:03d}.png")
    frames, size = folder_frames(tmp_path)
    assert size == (96, 64)
    assert [np.asarray(f)[0, 0].tolist() for f in frames()] == [
        f[0, 0].tolist() for f in moving_frames(count=3)
    ]


def test_command_converts_a_frame_folder_at_10_hz_per_stride(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    for index, frame in enumerate(moving_frames(count=6)):
        Image.fromarray(frame).save(frames / f"frame-{index:03d}.png")
    output = tmp_path / "preview.webp"
    main([str(frames), "--output", str(output), "--stride", "2"])
    with Image.open(output) as image:
        assert image.n_frames == 3 and image.size == (96, 64)
        image.seek(1)
        image.load()
        assert image.info["duration"] == 200
