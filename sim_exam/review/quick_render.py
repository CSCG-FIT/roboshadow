"""Render recorded measured body poses with the Solver camera backend.

This is visual playback of an executed episode. It never advances the simulator
or replaces the recorded physical outcome with target poses.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sim_exam.core.scene import Scene, camera_pose
from sim_exam.paths import asset_path


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m sim_exam review quick", description=__doc__
    )
    parser.add_argument("episode", type=Path)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args(argv)
    if args.stride < 1:
        parser.error("--stride must be positive")
    scene = Scene.from_dict(json.loads((args.episode / "scene.json").read_text()))
    if any("initial_state_only" in b.get("tags", []) for b in scene.bodies):
        parser.error(
            "This scene draws a mechanism's measured mesh (water or cable) that "
            "quick review cannot show; watch the episode's observed/ videos instead"
        )
    data = json.loads((args.episode / "trajectory.json").read_text())
    frames = data["frames"]
    if data.get("schema") != "sim_exam.trajectory.v1" or not frames:
        parser.error("Expected a nonempty measured trajectory v1")
    from sim_exam.review.episode_render import sample_rate_hz

    rate_hz = sample_rate_hz(data)
    summary_path = args.episode / "summary.json"
    status = (
        json.loads(summary_path.read_text())["status"]
        if summary_path.exists()
        else "recorded"
    )
    font = ImageFont.truetype(str(asset_path("fonts/DejaVuSans.ttf")), 14)
    # Replay exports only this view; rendering all three observation cameras at
    # every frame wastes GPU work and their images are not part of the artifact.
    scene.cameras = [
        {
            "id": "review",
            "width": 640,
            "height": 480,
            "streams": ["rgb"],
            "camera_to_world": camera_pose([0.95, -0.95, 1.05], [0.28, 0, 0.04]),
            "intrinsics": {"fx": 550, "fy": 550, "cx": 320, "cy": 240},
        }
    ]
    from sim_exam.core.cameras import CameraRenderer

    labels = tuple(frames[0]["bodies"])
    destination = args.episode / "frames"
    destination.mkdir(exist_ok=True)
    writer = None
    try:
        if args.video:
            import imageio_ffmpeg

            writer = imageio_ffmpeg.write_frames(
                str(args.episode / "trajectory.mp4"),
                (640, 480),
                fps=rate_hz / args.stride,
                codec="libx264",
                pix_fmt_in="rgb24",
                pix_fmt_out="yuv420p",
                macro_block_size=2,
            )
            writer.send(None)
        camera = CameraRenderer(scene, labels)
        try:
            for index, frame in enumerate(frames):
                if index % args.stride and index != len(frames) - 1:
                    continue
                state = {
                    "time": frame["time_s"],
                    "physics_frame": index,
                    "bodies": {
                        name: {"position": pose[:3], "quaternion": pose[3:]}
                        for name, pose in frame["bodies"].items()
                    },
                }
                rendered = camera.capture(state).frames["review"]["rgb"]
                image = Image.fromarray(rendered)
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, 640, 28), fill="#f6f3ee")
                identity = (
                    scene.task
                    if scene.config.get("single_setting", False)
                    else f"{scene.task} L{scene.level}"
                )
                draw.text(
                    (8, 5),
                    f"{identity} | {frame['time_s']:.1f} s | P {frame['progress']:.0%} | {status.upper()}",
                    font=font,
                    fill="#263a32",
                )
                image.save(destination / f"{index:05d}.png")
                if writer is not None:
                    writer.send(np.ascontiguousarray(image).tobytes())
                if index == 0:
                    image.save(args.episode / "initial-physical.png")
                if index == len(frames) - 1:
                    image.save(args.episode / "final-physical.png")
        finally:
            camera.close()
    finally:
        if writer is not None:
            writer.close()
    print(destination)


if __name__ == "__main__":
    main()
