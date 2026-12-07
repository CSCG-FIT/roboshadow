"""Render measured feasibility snapshots or policy trajectories with GPU RTX/PBR."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from sim_exam.core.scene import Scene
from sim_exam.core.visual_motion import visual_frames
from sim_exam.core.vulkan import DEFAULT_SPP, Z_TO_Y, OfflineSceneRenderer
from sim_exam.io import atomic_json
from sim_exam.paths import asset_path, renderer_root
from sim_exam.review.episode_render import appearance_profile
from sim_exam.review.soft_visuals import MeasuredSoftMeshes, measured_scene


def read_frames(root):
    trajectory = root / "trajectory.json"
    if trajectory.exists():
        frames = json.loads(trajectory.read_text())["frames"]
        return trajectory, [
            (f["time_s"], f["bodies"], f.get("task_feedback", {})) for f in frames
        ]
    states = root / "states.jsonl"
    frames = []
    for line in states.read_text().splitlines():
        s = json.loads(line)
        bodies = s["bodies"]
        poses = {
            k: [*v["position"], *v["quaternion"]] if isinstance(v, dict) else v
            for k, v in bodies.items()
        }
        frames.append((s.get("time", s.get("time_s")), poses, {}))
    if not frames:
        raise ValueError("No measured frames")
    return states, frames


def visual_variant(original, replacement, frames):
    """Allow changed visuals and collision-free static scenery, never physical edits."""
    originals = {body["id"]: body for body in original.bodies}
    replacements = {body["id"]: body for body in replacement.bodies}
    if not originals.keys() <= replacements.keys():
        raise ValueError("Visual scene removed measured bodies")
    for name, body in originals.items():
        if replacements[name] != body:
            raise ValueError(f"Visual scene changed physical body: {name}")
        before = original.assets[body["asset_id"]]
        after = replacement.assets[body["asset_id"]]
        for field in ("collision", "mass", "inertia", "center_of_mass", "friction"):
            if before.get(field) != after.get(field):
                raise ValueError(f"Visual scene changed {name} {field}")
    for name in replacements.keys() - originals.keys():
        body = replacements[name]
        if not body["static"] or replacement.assets[body["asset_id"]]["collision"]:
            raise ValueError("Only noncolliding static scenery may be added")
        for frame in frames:
            poses = frame[1]
            poses[name] = [*body["position"], *body["quaternion"]]
    return replacement


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m sim_exam review measured", description=__doc__
    )
    p.add_argument("episode", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--visual-scene", type=Path)
    p.add_argument(
        "--front-light",
        action="store_true",
        help="Add a white fill light in front of cabinet scenes",
    )
    p.add_argument("--front-light-intensity", type=float, default=2.0)
    p.add_argument("--eye", nargs=3, type=float, metavar=("X", "Y", "Z"))
    p.add_argument("--center", nargs=3, type=float, metavar=("X", "Y", "Z"))
    p.add_argument("--renderer-root", type=Path, default=renderer_root())
    p.add_argument(
        "--materials",
        type=Path,
        default=asset_path("render/offline-materials/materials.json"),
    )
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--spp", type=int, default=DEFAULT_SPP)
    p.add_argument("--video", action="store_true")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument(
        "--frames",
        nargs="+",
        type=int,
        help="Explicit measured frame indices for still-image review",
    )
    p.add_argument(
        "--view",
        choices=["overview", "detail", "top", "front", "front-wide"],
        default="detail",
    )
    args = p.parse_args(argv)
    if min(args.width, args.height, args.spp, args.stride) < 1:
        p.error("Positive dimensions/samples/stride required")
    if not np.isfinite(args.front_light_intensity) or args.front_light_intensity <= 0:
        p.error("Front light intensity must be finite and positive")
    scene_path = args.episode / "scene.json"
    scene = Scene.from_dict(json.loads(scene_path.read_text()))
    source, frames = read_frames(args.episode)
    if args.visual_scene:
        scene = visual_variant(
            scene, Scene.from_dict(json.loads(args.visual_scene.read_text())), frames
        )
    scene = measured_scene(scene, frames[0][2])
    derived_frames, visual_motion_metadata = visual_frames(
        scene, [poses for _, poses, _ in frames]
    )
    if args.view == "overview":
        eye, center = [0.95, -0.95, 1.05], [0.30, 0, 0.06]
    else:
        camera_frames = frames if args.view == "front-wide" else [frames[-1]]
        points = [
            poses[b["id"]][:3]
            for _, poses, _ in camera_frames
            for b in scene.bodies
            if not b["static"] and "station" not in b.get("tags", [])
        ]
        points = np.asarray(points)
        center = (points.min(axis=0) + points.max(axis=0)) / 2
        radius = max(0.18, float(np.linalg.norm(np.ptp(points, axis=0))) / 2)
        direction = np.array(
            {
                "top": [0.001, 0, 1],
                "front": [-0.8, -0.6, 0.35],
                "front-wide": [-0.8, -0.6, 0.35],
            }.get(args.view, [0.65, -0.8, 1.05])
        )
        direction /= np.linalg.norm(direction)
        eye = center + direction * radius / np.tan(np.deg2rad(23)) * 1.2
    if (args.eye is None) != (args.center is None):
        p.error("--eye and --center must be specified together")
    if args.eye is not None:
        eye, center = np.asarray(args.eye), np.asarray(args.center)
        if (
            not np.isfinite(np.r_[eye, center]).all()
            or np.linalg.norm(eye - center) < 1e-6
        ):
            p.error("Camera eye and center must be finite and distinct")
    appearance, materials = appearance_profile(
        scene, args.materials if args.materials.exists() else None
    )
    for name, recipe in scene.metadata.get("appearance", {}).items():
        appearance[name] = {"texture_scale_m": 0.2, **recipe}
    args.output.mkdir(parents=True, exist_ok=True)
    indices = (
        sorted(set(range(0, len(frames), args.stride)) | {len(frames) - 1})
        if args.video
        else sorted({0, len(frames) // 2, len(frames) - 1})
    )
    if args.frames is not None:
        if args.video:
            p.error("--frames is for still images; use --stride for videos")
        if any(index < 0 or index >= len(frames) for index in args.frames):
            p.error(f"Frame indices must be between 0 and {len(frames) - 1}")
        indices = sorted(set(args.frames))
    manifest = {
        "schema": "sim_exam.measured-review.v1",
        "backend": "Renderer_offline/Vulkan-RTX",
        "source": str(source.resolve()),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "scene_sha256": hashlib.sha256(scene_path.read_bytes()).hexdigest(),
        "visual_scene_sha256": hashlib.sha256(
            args.visual_scene.read_bytes()
        ).hexdigest()
        if args.visual_scene
        else None,
        "measured_poses_only": True,
        "derived_visual_motion": visual_motion_metadata,
        "renderer_root": str(args.renderer_root.resolve()),
        "samples_per_frame": args.spp,
        "camera": {
            "view": args.view,
            "eye_z_up_m": np.asarray(eye).tolist(),
            "center_z_up_m": np.asarray(center).tolist(),
        },
        "source_indices": indices,
        "source_times_s": [frames[i][0] for i in indices],
        "materials": materials,
        "front_light": {
            "position_z_up_m": [-0.4, -0.1, 0.55],
            "color_linear": [1.0, 1.0, 1.0],
            "intensity": args.front_light_intensity,
        }
        if args.front_light
        else None,
        "complete": False,
        "completed_frames": [],
    }
    if visual_motion_metadata:
        derived_path = args.output / "derived-visual-poses.json"
        atomic_json(
            derived_path,
            {
                "schema": "sim_exam.derived-visual-poses.v1",
                "source_sha256": manifest["source_sha256"],
                "metadata": visual_motion_metadata,
                "frames": [
                    {"time_s": frame[0], "poses": derived}
                    for frame, derived in zip(frames, derived_frames, strict=True)
                ],
            },
        )
        manifest["derived_visual_motion"] = {
            **visual_motion_metadata,
            "poses_file": derived_path.name,
            "poses_sha256": hashlib.sha256(derived_path.read_bytes()).hexdigest(),
        }
    atomic_json(args.output / "manifest.json", manifest)
    writer = None
    try:
        if args.video:
            import imageio_ffmpeg

            dt = (
                float(np.median(np.diff([t for t, _, _ in frames])))
                if len(frames) > 1
                else 0.1
            )
            writer = imageio_ffmpeg.write_frames(
                str(args.output / "demo.mp4"),
                (args.width, args.height),
                fps=1 / (dt * args.stride),
                codec="libx264",
                macro_block_size=2,
            )
            writer.send(None)
        with OfflineSceneRenderer(
            scene,
            tuple(frames[0][1]),
            args.output,
            width=args.width,
            height=args.height,
            renderer_root=args.renderer_root,
            appearance=appearance,
        ) as renderer:
            if args.front_light:
                light = manifest["front_light"]
                index = renderer.renderer.add_point_light(
                    position=(Z_TO_Y[:3, :3] @ light["position_z_up_m"]).tolist(),
                    color=light["color_linear"],
                    intensity=light["intensity"],
                )
                if index < 0:
                    raise RuntimeError("Could not add cabinet fill light")
                light["renderer_light_index"] = index
            renderer.renderer.reset_render_stats()
            soft_meshes = MeasuredSoftMeshes(renderer.renderer, frames[indices[0]][2])
            manifest["soft_strings"] = sorted(soft_meshes.handles)
            for i in indices:
                soft_meshes.update(frames[i][2])
                pixels = renderer.capture(
                    frames[i][1],
                    eye=eye,
                    center=center,
                    up=[0, 1, 0] if args.view == "top" else [0, 0, 1],
                    spp=args.spp,
                    visual_poses=derived_frames[i],
                )
                image = Image.fromarray(pixels[:, :, :3])
                image.save(args.output / f"frame-{i:05d}.png")
                if writer is not None:
                    writer.send(np.ascontiguousarray(image).tobytes())
                manifest["completed_frames"].append(i)
                atomic_json(args.output / "manifest.json", manifest)
                print(json.dumps({"frame": i, "time_s": frames[i][0]}), flush=True)
            manifest["warmup"] = renderer.warmup
            manifest["render_stats"] = renderer.renderer.render_stats()
            manifest["meshes"] = renderer.mesh_files
            if manifest["render_stats"]["path_samples"] != len(indices) * args.spp:
                raise RuntimeError("Path sample count mismatch")
        manifest["complete"] = True
    except Exception as exc:
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if writer is not None:
            writer.close()
        atomic_json(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
