"""Export stills/video from measured episodes using Renderer_offline."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from sim_exam.core.asset_files import scene_asset_files
from sim_exam.core.lens import LensWarp
from sim_exam.core.scene import Scene
from sim_exam.core.visual_motion import visual_frames
from sim_exam.core.vulkan import DEFAULT_SPP, EXPORTER_VERSION, OfflineSceneRenderer
from sim_exam.io import atomic_json
from sim_exam.paths import asset_path
from sim_exam.review.soft_visuals import MeasuredSoftMeshes, measured_scene


def sample_rate_hz(trajectory):
    """Measured frames per simulated second of a loaded ``trajectory.json``.

    Episodes declare it (``sample_rate_hz``); a trajectory without it was
    sampled at 10 Hz.
    """
    return float(trajectory.get("sample_rate_hz", 10))


def appearance_profile(scene, path):
    if path is None:
        return {}, None
    profile = json.loads(path.read_text())
    if profile.get("schema") != "robobench.offline-materials.v1":
        raise ValueError("Unknown offline material profile schema")
    recipes = {}
    for name in ["painted_wood", "table_wood"]:
        recipe = dict(profile[name])
        for key in [
            "base_color_texture",
            "normal_texture",
            "metallic_roughness_texture",
        ]:
            if recipe.get(key):
                source = (path.parent / recipe[key]).resolve()
                recipe[key] = str(source)
                recipe[key + "_sha256"] = hashlib.sha256(
                    source.read_bytes()
                ).hexdigest()
        recipes[name] = recipe
    overrides = {}
    table_assets = {b["asset_id"] for b in scene.bodies if b["id"] == "table"}
    for asset in scene.assets.values():
        if asset["id"] in table_assets:
            overrides[asset["id"]] = recipes["table_wood"]
        elif asset.get("texture", {}).get("image", "").startswith("common/textures/"):
            overrides[asset["id"]] = recipes["painted_wood"]
    return overrides, {
        "path": str(path.resolve()),
        "recipes": recipes,
        "profile": profile,
    }


def visual_scene_override(scene, path):
    """Use new visual assets only after verifying the recorded physical scene."""
    if path is None:
        return scene, None
    updated = Scene.from_dict(json.loads(path.read_text()))
    original_data, updated_data = scene.to_dict(), updated.to_dict()
    for key in original_data.keys() | updated_data.keys():
        if key not in {
            "assets",
            "robots",
            "asset_files",
            "metadata",
            "scene_hash",
        } and original_data.get(key) != updated_data.get(key):
            raise ValueError(f"Visual scene changes recorded field: {key}")
    if scene.assets.keys() != updated.assets.keys():
        raise ValueError("Visual scene changes the asset inventory")
    allowed = {
        "visual",
        "preserve_material",
        "provenance",
        "visual_collision_alignment",
        "texture",
        "uv_axes",
        "uv_scale",
        "uv_offset",
        "color",
        "material_extensions",
        "material_extensions_by_name",
        "visual_rig",
    }
    changed = []
    for name, asset in scene.assets.items():
        current = updated.assets[name]
        if {k: v for k, v in asset.items() if k not in allowed} != {
            k: v for k, v in current.items() if k not in allowed
        }:
            raise ValueError(f"Visual scene changes physical asset: {name}")
        if asset != current:
            changed.append(name)
    physical_robots = [
        {k: v for k, v in robot.items() if k != "visual_overrides"}
        for robot in scene.robots
    ]
    if physical_robots != [
        {k: v for k, v in robot.items() if k != "visual_overrides"}
        for robot in updated.robots
    ]:
        raise ValueError("Visual scene changes physical robots")
    changed_robots = [
        robot["id"]
        for robot, current in zip(scene.robots, updated.robots, strict=True)
        if robot != current
    ]

    def appearance_metadata(key):
        return key.endswith("_appearance_revision") or key in {
            "offline_project",
            "offline_world_meshes",
            "station_appearance",
        }

    # Metadata can contain task-specific semantics. Only appearance metadata
    # and offline lighting may differ in an overlay, not general task state.
    for key in scene.metadata.keys() | updated.metadata.keys():
        if scene.metadata.get(key) != updated.metadata.get(
            key
        ) and not appearance_metadata(key):
            raise ValueError(f"Visual scene changes task metadata: {key}")
    # File digests also cover URDF collision meshes and task manifests. Strip
    # only the accepted appearance fields before finding protected references;
    # a file shared by visuals and physics must retain its recorded contents.
    physical = Scene.from_dict(original_data)
    physical.robots = physical_robots
    physical.assets = {
        name: {k: v for k, v in asset.items() if k not in allowed}
        for name, asset in scene.assets.items()
    }
    physical.metadata = {
        k: v for k, v in scene.metadata.items() if not appearance_metadata(k)
    }
    protected = scene_asset_files(physical)
    if any(scene.asset_files.get(p) != digest for p, digest in protected.items()):
        raise ValueError("Visual scene changes recorded physical asset files")
    if updated.asset_files != scene_asset_files(updated):
        raise ValueError("Visual scene changes asset files without current digests")
    if any(updated.asset_files.get(p) != scene.asset_files.get(p) for p in protected):
        raise ValueError("Visual scene changes physical asset file digests")
    return updated, {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "changed_assets": changed,
        "changed_robot_visuals": changed_robots,
        "physical_scene_unchanged": True,
    }


def review_camera(scene, final, view):
    if view == "overview":
        return {"eye": [0.95, -0.95, 1.05], "center": [0.28, 0, 0.04], "fov": 43.0}
    points = []
    subjects = scene.goal["targets"] or scene.goal.get("reference_objects", [])
    if not subjects:
        subjects = [
            {"body": b["id"], "asset_id": b["asset_id"]}
            for b in scene.bodies
            if not b["static"]
        ]
    if not subjects:
        raise ValueError("A detail camera needs a task object or reference object")
    for target in subjects:
        position = np.asarray(final["bodies"][target["body"]][:3])
        half = np.asarray(scene.assets[target["asset_id"]]["size"]) / 2
        points.extend([position - half, position + half])
    points = np.asarray(points)
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    radius = max(0.13, np.linalg.norm(np.ptp(points, axis=0)) / 2)
    distance = radius / np.tan(np.deg2rad(43.0 / 2)) * 1.35
    direction = np.array([0.001, 0, 1] if view == "top" else [0.7, -0.8, 0.75])
    direction /= np.linalg.norm(direction)
    return {
        "eye": (center + direction * distance).tolist(),
        "center": center.tolist(),
        "up": [0, 1, 0] if view == "top" else [0, 0, 1],
        "fov": 43.0,
    }


def work_lens(camera, width, height):
    """``LensWarp`` of a work camera rendered at ``width`` x ``height``."""
    if not np.isclose(width / height, camera["width"] / camera["height"]):
        raise ValueError("Work-camera output must preserve the recorded aspect ratio")
    intr = camera["intrinsics"]
    if intr.get("skew", 0) != 0:
        raise ValueError("Offline cameras require zero skew")
    # Pixel centres sit at i + 0.5, so scaling multiplies every intrinsic.
    factor = width / camera["width"]
    scaled = {k: intr[k] * factor for k in ("fx", "fy", "cx", "cy")}
    return LensWarp({**camera, "intrinsics": scaled}, width, height)


def recorded_camera(camera, poses, lens):
    """Render a recorded work camera, following measured wrist poses.

    The renderer draws ``lens``'s pinhole canvas; ``lens.apply`` turns it
    into the camera's (distorted) image.
    """
    if camera.get("mount_body"):
        pose = poses[camera["mount_body"]]
        world_from_mount = np.eye(4)
        world_from_mount[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
        world_from_mount[:3, 3] = pose[:3]
        transform = world_from_mount @ np.asarray(camera["mount_transform"])
    else:
        transform = np.asarray(camera["camera_to_world"])
    eye = transform[:3, 3]
    width, height = lens.canvas_size
    intrinsics = lens.canvas_intrinsics
    return {
        "eye": eye.tolist(),
        "center": (eye + transform[:3, 2]).tolist(),
        "up": (-transform[:3, 1]).tolist(),
        "fov": float(np.rad2deg(2 * np.arctan(height / (2 * intrinsics["fy"])))),
        "intrinsics": {**intrinsics, "width": width, "height": height},
        "near_clip": camera.get("near_clip", 0.001),
        "far_clip": camera.get("far_clip", 100.0),
        "response": camera.get("response"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m sim_exam render", description=__doc__
    )
    parser.add_argument("episode", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--view", choices=["overview", "detail", "top"], default="overview"
    )
    parser.add_argument(
        "--spp", type=int, default=DEFAULT_SPP, help="Fixed GI samples (D=1)"
    )
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--video", action="store_true")
    parser.add_argument(
        "--webp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="With --video, also write trajectory.webp from the uncompressed frames",
    )
    parser.add_argument(
        "--webp-quality", type=int, default=90, help="Lossy WebP quality, 1-100"
    )
    parser.add_argument(
        "--webp-max-mb",
        type=float,
        default=None,
        help="Re-encode the WebP to fit this size so the chat previews it inline "
        "(default: the provisional inline limit; 0 disables)",
    )
    parser.add_argument(
        "--crf",
        type=int,
        default=18,
        help="H.264 constant rate factor; lower is sharper",
    )
    parser.add_argument("--final-only", action="store_true")
    parser.add_argument(
        "--renderer-service",
        type=Path,
        help="Endpoint file of an existing local Renderer service",
    )
    parser.add_argument(
        "--visual-scene",
        type=Path,
        help="Scene JSON with updated visuals; physical scene and measured poses must match",
    )
    camera_options = parser.add_mutually_exclusive_group()
    camera_options.add_argument(
        "--camera", type=Path, help="JSON camera with eye, center, optional up and fov"
    )
    camera_options.add_argument(
        "--camera-id",
        choices=["top", "left", "right"],
        help="Recorded work camera; wrists follow measured link poses, native size by default",
    )
    parser.add_argument(
        "--materials",
        type=Path,
        help="PBR appearance profile; measured poses remain unchanged",
    )
    args = parser.parse_args(argv)
    scene_path = args.episode / "scene.json"
    trajectory_path = args.episode / "trajectory.json"
    scene = Scene.from_dict(json.loads(scene_path.read_text()))
    work_camera = None
    if args.camera_id:
        work_camera = next(
            (c for c in scene.cameras if c["id"] == args.camera_id), None
        )
        if work_camera is None:
            parser.error(f"Episode has no work camera {args.camera_id!r}")
    args.width = (
        args.width
        if args.width is not None
        else (work_camera["width"] if work_camera else 1280)
    )
    args.height = (
        args.height
        if args.height is not None
        else (work_camera["height"] if work_camera else 720)
    )
    if min(args.spp, args.width, args.height, args.stride) < 1:
        parser.error("Sample count, dimensions, and stride must be positive")
    if not 1 <= args.webp_quality <= 100 or not 0 <= args.crf <= 51:
        parser.error("WebP quality must be 1-100 and CRF 0-51")
    if args.video and (args.final_only or args.width % 2 or args.height % 2):
        parser.error("Video needs even dimensions and cannot be final-only")
    scene, visual_metadata = visual_scene_override(scene, args.visual_scene)
    trajectory = json.loads(trajectory_path.read_text())
    summary = json.loads((args.episode / "summary.json").read_text())
    frames = trajectory["frames"]
    if trajectory.get("schema") != "sim_exam.trajectory.v1" or not frames:
        parser.error("Expected a nonempty measured trajectory v1")
    derived_frames, visual_motion_metadata = visual_frames(
        scene, [frame["bodies"] for frame in frames]
    )
    out = args.output or args.episode / "offline" / (
        f"camera-{args.camera_id}" if work_camera else args.view
    )
    out.mkdir(parents=True, exist_ok=True)
    keys = {0, len(frames) - 1}
    if args.final_only:
        indices = [len(frames) - 1]
    elif args.video:
        indices = sorted(set(range(0, len(frames), args.stride)) | {len(frames) - 1})
    else:
        indices = sorted(keys)
    lens = work_lens(work_camera, args.width, args.height) if work_camera else None
    canvas = lens.canvas_size if lens else (args.width, args.height)
    camera = (
        recorded_camera(work_camera, frames[indices[0]]["bodies"], lens)
        if work_camera
        else review_camera(scene, frames[-1], args.view)
    )
    if args.camera is not None:
        camera = json.loads(args.camera.read_text())
        if not isinstance(camera, dict) or set(camera) - {"eye", "center", "up", "fov"}:
            parser.error("Camera JSON must contain only eye, center, up and fov")
        for key in ("eye", "center", "up"):
            value = np.asarray(camera.get(key, [0, 0, 1] if key == "up" else []))
            if value.shape != (3,) or not np.isfinite(value).all():
                parser.error(f"Camera {key} must be a finite 3-vector")
        if not 0 < camera.get("fov", 43) < 180:
            parser.error("Camera fov must be between 0 and 180 degrees")
    scene = measured_scene(scene, frames[0].get("task_feedback", {}))
    appearance, material_metadata = appearance_profile(scene, args.materials)
    writers = []
    font = ImageFont.truetype(
        str(asset_path("fonts/DejaVuSans.ttf")), max(16, args.width // 65)
    )
    manifest = {
        "schema": "sim_exam.offline-render.v1",
        "backend": "Renderer_offline/vibot_renderer",
        "visual_exporter": EXPORTER_VERSION,
        "episode": str(args.episode.resolve()),
        "scene_sha256": hashlib.sha256(scene_path.read_bytes()).hexdigest(),
        "trajectory_sha256": hashlib.sha256(trajectory_path.read_bytes()).hexdigest(),
        "source_summary_sha256": hashlib.sha256(
            (args.episode / "summary.json").read_bytes()
        ).hexdigest(),
        "source_actions_sha256": hashlib.sha256(
            (args.episode / "actions.npz").read_bytes()
        ).hexdigest(),
        "source_execution": {
            k: v for k, v in summary.items() if k not in {"events", "backend", "report"}
        },
        "scene_hash": scene.scene_hash,
        "measured_poses_only": True,
        "derived_visual_motion": visual_motion_metadata,
        "width": args.width,
        "height": args.height,
        "lens_margin_px": lens.margin if lens else 0,
        "spp": args.spp,
        "direct_samples": 1,
        "adaptive_indirect": False,
        "ddgi_enabled": False,
        "smrt_enabled": False,
        "max_bounce_index": 1,
        "pipeline": 2,
        "dlss_size_mode": "max",
        "accumulation_mode": "linear_hdr_before_dlss",
        "camera_z_up_metres": camera,
        "source_frame_indices": indices,
        "source_times_s": [frames[i]["time_s"] for i in indices],
        "completed_frame_indices": [],
        "status": "rendering",
        "execution_status": summary["status"],
        "report": summary["report"],
        "appearance": material_metadata,
        "visual_scene_override": visual_metadata,
    }
    if work_camera:
        manifest["work_camera"] = work_camera
        manifest["camera_by_frame"] = []
    if visual_motion_metadata:
        derived_path = out / "derived-visual-poses.json"
        atomic_json(
            derived_path,
            {
                "schema": "sim_exam.derived-visual-poses.v1",
                "source_sha256": manifest["trajectory_sha256"],
                "metadata": visual_motion_metadata,
                "frames": [
                    {"time_s": frame["time_s"], "poses": derived}
                    for frame, derived in zip(frames, derived_frames, strict=True)
                ],
            },
        )
        manifest["derived_visual_motion"] = {
            **visual_motion_metadata,
            "poses_file": derived_path.name,
            "poses_sha256": hashlib.sha256(derived_path.read_bytes()).hexdigest(),
        }
    atomic_json(out / "manifest.json", manifest)
    try:
        if args.video:
            import imageio_ffmpeg

            fps = sample_rate_hz(trajectory) / args.stride
            writers.append(
                imageio_ffmpeg.write_frames(
                    str(out / "trajectory.mp4"),
                    (args.width, args.height),
                    fps=fps,
                    codec="libx264",
                    pix_fmt_in="rgb24",
                    pix_fmt_out="yuv420p",
                    macro_block_size=2,
                    quality=None,
                    output_params=["-crf", str(args.crf), "-preset", "slow"],
                )
            )
            if args.webp:
                # Animated WebP plays inline in the review chat; encode it from
                # the same uncompressed frames rather than from the H.264 file.
                from sim_exam.review.webp import AnimatedWebPWriter

                writers.append(
                    AnimatedWebPWriter(
                        out / "trajectory.webp",
                        (args.width, args.height),
                        fps,
                        quality=args.webp_quality,
                    )
                )
            manifest["encodings"] = {
                "mp4": {"codec": "libx264", "crf": args.crf, "fps": fps},
                **(
                    {"webp": {"quality": args.webp_quality, "fps": fps}}
                    if args.webp
                    else {}
                ),
            }
            writers[0].send(None)
        with OfflineSceneRenderer(
            scene,
            tuple(frames[0]["bodies"]),
            out,
            width=canvas[0],
            height=canvas[1],
            appearance=appearance,
            renderer_service=args.renderer_service,
        ) as renderer:
            manifest["max_bounce_index"] = renderer.max_bounce_index
            manifest["renderer_mode"] = (
                "service" if args.renderer_service else "oneshot"
            )
            if args.renderer_service:
                manifest["renderer_service"] = renderer.renderer.metadata
            manifest["rendered_meshes"] = renderer.mesh_files
            renderer.renderer.reset_render_stats()
            soft_meshes = MeasuredSoftMeshes(
                renderer.renderer, frames[indices[0]].get("task_feedback", {})
            )
            manifest["soft_surfaces"] = sorted(soft_meshes.handles)
            for index in indices:
                frame = frames[index]
                soft_meshes.update(frame.get("task_feedback", {}))
                if work_camera:
                    camera = recorded_camera(work_camera, frame["bodies"], lens)
                    manifest["camera_by_frame"].append(
                        {"frame": index, "time_s": frame["time_s"], **camera}
                    )
                pixels = renderer.capture(
                    frame["bodies"],
                    spp=args.spp,
                    visual_poses=derived_frames[index],
                    **camera,
                )
                if lens:
                    pixels = lens.apply(pixels)
                image = Image.fromarray(pixels[:, :, :3])
                if index == len(frames) - 1:
                    image.save(out / "final-clean.png")
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, args.width, args.height // 18), fill="#f6f3ee")
                identity = (
                    scene.task
                    if scene.config.get("single_setting", False)
                    else f"{scene.task} L{scene.level}"
                )
                draw.text(
                    (12, 5),
                    f"{identity} | {frame['time_s']:.1f}s | "
                    f"P {frame['progress']:.0%} | {summary['status'].upper()} | "
                    f"Retries {summary['report']['counts']['retry']}",
                    font=font,
                    fill="#263a32",
                )
                if writers:
                    writers[0].send(np.ascontiguousarray(image).tobytes())
                for writer in writers[1:]:
                    writer.send(image)
                if index in keys:
                    image.save(out / f"frame-{index:05d}.png")
                if index == len(frames) - 1:
                    image.save(out / "final.png")
                manifest["completed_frame_indices"].append(index)
                if len(manifest["completed_frame_indices"]) % 30 == 0:
                    atomic_json(out / "manifest.json", manifest)
                print(
                    json.dumps({"frame": index, "time_s": frame["time_s"]}), flush=True
                )
            manifest["warmup"] = renderer.warmup
            manifest["render_stats"] = renderer.renderer.render_stats()
            if args.renderer_service:
                manifest["renderer_service"]["client_timings"] = (
                    renderer.renderer.timings
                )
            expected = len(indices)
            stats = manifest["render_stats"]
            if (
                stats["path_samples"] != expected * args.spp
                or stats["dlss_evaluations"] != expected
                or stats["output_frames"] != expected
                or stats["history_commits"] != expected
            ):
                raise RuntimeError(
                    f"Offline sample counters do not match output frames: {stats}"
                )
        for writer in writers:
            writer.close()
        writers = []
        webp = out / "trajectory.webp"
        if args.video and args.webp:
            from sim_exam.review.webp import INLINE_LIMIT_MB, fit_webp, video_frames

            budget = INLINE_LIMIT_MB if args.webp_max_mb is None else args.webp_max_mb
            if budget and webp.stat().st_size > budget * 1e6:
                # The H.264 file uses CRF 18 by default, close enough to the
                # raw frames to serve as the source for a smaller preview.
                frames_from_mp4, fps, size = video_frames(out / "trajectory.mp4")
                manifest["encodings"]["webp"].update(
                    direct_bytes=webp.stat().st_size,
                    fitted=fit_webp(
                        frames_from_mp4,
                        webp,
                        size=size,
                        fps=fps,
                        max_mb=budget,
                        max_quality=min(args.webp_quality, 85),
                    ),
                )
            manifest["encodings"]["webp"]["bytes"] = webp.stat().st_size
        manifest["status"] = "complete"
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        for writer in writers:
            writer.close()
        atomic_json(out / "manifest.json", manifest)
    print(out)


if __name__ == "__main__":
    main()
