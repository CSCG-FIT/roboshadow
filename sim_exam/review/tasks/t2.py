"""GPU PBR review of measured T2 rigid bodies, FEM bag and flexible string."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sim_exam.core.vulkan import DEFAULT_SPP
from sim_exam.paths import asset_path
from sim_exam.tasks.t2 import teabag_visual
from sim_exam.tasks.t2.geometry import rope_surface

TEABAG = "tasks/f1/teabag-v2"
# Named review cameras (eye, center, vertical field of view in degrees).
VIEWS = {
    "overview": ([0.52, -0.37, 0.88], [0.28, -0.01, 0.06], 42),
    "cup": ([0.52, -0.12, 0.26], [0.30, 0.03, 0.0], 34),
    "pour": ([0.33, -0.33, 0.17], [0.25, 0.03, 0.07], 40),
    "teabag": ([0.36, 0.06, 0.12], [0.26, 0.17, 0.045], 28),
    "cabinet": ([0.02, -0.30, 0.34], [0.45, 0.05, 0.10], 45),
}


def run(
    episode,
    output,
    *,
    stride=3,
    video=False,
    spp=DEFAULT_SPP,
    frame_indices=None,
    width=1280,
    height=960,
    annotate=False,
    view="overview",
):

    from sim_exam.core.scene import Scene
    from sim_exam.core.vulkan import Z_TO_Y, OfflineSceneRenderer
    from sim_exam.review.episode_render import appearance_profile, sample_rate_hz

    episode = Path(episode)
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    scene = Scene.from_dict(json.loads((episode / "scene.json").read_text()))
    trajectory = episode / "trajectory.json"
    if trajectory.exists():
        recorded = json.loads(trajectory.read_text())
        frames = recorded["frames"]
        rate_hz = sample_rate_hz(recorded)
    else:
        trajectory = episode / "trace.jsonl"
        rows = [
            json.loads(line)
            for line in trajectory.read_text().splitlines()
            if line.strip()
        ]
        # Compact action rows between measured samples carry no state.
        frames = [row for row in rows if "bodies" in row]
        # A running episode: one full trace row per measured sample, so their
        # spacing is the sampling rate.
        times = [frame["time_s"] for frame in frames]
        rate_hz = 1 / float(np.median(np.diff(times))) if len(times) > 1 else 10.0
    if not frames:
        raise ValueError("No measured frames")
    topology = scene.metadata["soft_teabag"]
    rest = np.asarray(topology["rest_positions"])
    bag_rest, bag_triangles, bag_uv = teabag_visual.bag_surface()
    staple_rest, staple_triangles = teabag_visual.staple_surface()
    embedded = [
        teabag_visual.embedding(points, rest, topology["bag_origin_m"])
        for points in (bag_rest, staple_rest)
    ]
    indices = (
        sorted(set(range(0, len(frames), stride)) | {len(frames) - 1})
        if video
        else [0, len(frames) - 1]
    )
    if frame_indices is not None:
        if video:
            raise ValueError("Explicit still-frame indices cannot define video timing")
        indices = sorted(set(frame_indices))
        if not indices or indices[0] < 0 or indices[-1] >= len(frames):
            raise ValueError("Frame indices must refer to recorded measured frames")
    appearance, materials = appearance_profile(
        scene, asset_path("render/offline-materials/materials.json")
    )
    color = asset_path(f"{TEABAG}/bag-basecolor.png")
    normal = asset_path(f"{TEABAG}/bag-normal.png")
    manifest = {
        "schema": "sim_exam.f1-soft-review.v1",
        "measured_nodes_only": True,
        "source": str(trajectory.resolve()),
        "source_sha256": hashlib.sha256(trajectory.read_bytes()).hexdigest(),
        "source_frame_indices": indices,
        "times_s": [frames[i]["time_s"] for i in indices],
        "backend": "Renderer_offline/vibot_renderer Vulkan GPU",
        "status": "rendering",
        "completed_frame_indices": [],
        "material_profile": materials,
        "resolution": [width, height],
        "fps": rate_hz / stride if video else None,
    }
    if (episode / "summary.json").exists():
        execution = json.loads((episode / "summary.json").read_text())
        manifest["execution"] = execution["report"]
        manifest["execution_status"] = execution["status"]
        manifest["execution_error"] = execution.get("error")
        manifest["physics_backend"] = execution["backend"]
    font = (
        ImageFont.truetype(str(asset_path("fonts/DejaVuSans.ttf")), 18)
        if annotate
        else None
    )
    summary_path = root / "manifest.json"
    summary_path.write_text(json.dumps(manifest, indent=2))
    images = []
    try:
        with OfflineSceneRenderer(
            scene,
            frames[0]["bodies"],
            root,
            width=width,
            height=height,
            appearance=appearance,
        ) as renderer:
            first = frames[0]["task_feedback"]["soft_teabag"]

            def detail(measured):
                nodes = np.asarray(measured["bag_positions"])
                result = []
                for embedding, faces in zip(
                    embedded, (bag_triangles, staple_triangles)
                ):
                    points = teabag_visual.deform(nodes, embedding)
                    result.append(
                        (
                            points.astype(np.float32),
                            teabag_visual.vertex_normals(points, faces).astype(
                                np.float32
                            ),
                        )
                    )
                return result

            (bag, bag_normals), (staple, staple_normals) = detail(first)
            bag_handle = renderer.renderer.add_mesh(
                bag,
                np.asarray(bag_triangles, np.uint32),
                normals=bag_normals,
                texcoords0=bag_uv,
                material={
                    "base_color": [1.0, 1.0, 1.0],
                    "roughness": 0.92,
                    "metallic": 0.0,
                    "base_color_texture": str(color.resolve()),
                    "normal_texture": str(normal.resolve()),
                },
                dynamic=True,
            )
            staple_handle = renderer.renderer.add_mesh(
                staple,
                np.asarray(staple_triangles, np.uint32),
                normals=staple_normals,
                base_color=[0.40, 0.42, 0.45],
                roughness=0.35,
                metallic=1.0,
                dynamic=True,
            )
            if bag_handle < 0 or staple_handle < 0:
                raise RuntimeError("Bag surface upload failed")
            for handle in (bag_handle, staple_handle):
                renderer.renderer.add_instance(handle, np.array(Z_TO_Y, np.float32))
            vertices, rope_triangles, rope_normals = rope_surface(
                first["rope_positions"]
            )
            rope_handle = renderer.renderer.add_mesh(
                vertices,
                rope_triangles,
                normals=rope_normals,
                base_color=[0.84, 0.80, 0.70],
                roughness=0.94,
                dynamic=True,
            )
            if rope_handle < 0:
                raise RuntimeError("String surface upload failed")
            renderer.renderer.add_instance(rope_handle, np.array(Z_TO_Y, np.float32))
            base = {b["id"]: [*b["position"], *b["quaternion"]] for b in scene.bodies}
            for index in indices:
                frame = frames[index]
                measured = frame["task_feedback"]["soft_teabag"]
                for handle, (points, point_normals) in zip(
                    (bag_handle, staple_handle), detail(measured)
                ):
                    renderer.renderer.update_mesh_vertices(
                        handle, points, point_normals
                    )
                vertices, _, rope_normals = rope_surface(measured["rope_positions"])
                renderer.renderer.update_mesh_vertices(
                    rope_handle, vertices, rope_normals
                )
                poses = {**base, **frame["bodies"]}
                eye, center, fov = VIEWS[view]
                rgba = renderer.capture(
                    poses,
                    eye=np.array(eye),
                    center=np.array(center),
                    fov=fov,
                    spp=spp,
                )
                image = Image.fromarray(rgba).convert("RGB")
                if annotate:
                    draw = ImageDraw.Draw(image)
                    draw.rectangle((0, 0, width, 52), fill=(20, 25, 30))
                    status = manifest.get("execution_status", "unknown").upper()
                    sr = manifest.get("execution", {}).get("SR", "?")
                    title = f"T2 L{scene.level} | Recorded result: {status} | SR={sr} | Measured soft-body replay"
                    caption = f"t={frame['time_s']:.1f}s"
                    water_state = frame["task_feedback"].get("tea_water")
                    if water_state:
                        caption += (
                            f" | cup {water_state['cup_ml']:.1f} mL"
                            f" | spilled {water_state['spilled_ml']:.1f} mL"
                        )
                    draw.text((14, 6), title, fill=(240, 240, 240), font=font)
                    draw.text((14, 29), caption, fill=(210, 215, 220), font=font)
                image.save(root / f"frame-{index:05d}.png")
                images.append(np.asarray(image))
                manifest["completed_frame_indices"].append(index)
                summary_path.write_text(json.dumps(manifest, indent=2))
            manifest["warmup"] = renderer.warmup
            # Output frames only; warm-up refits are in warmup["render_stats"].
            manifest["output_dynamic_blas_refits"] = renderer.renderer.render_stats()[
                "dynamic_blas_refits"
            ]
        Image.fromarray(images[0]).save(root / "initial.png")
        Image.fromarray(images[-1]).save(root / "final.png")
        if video:
            import imageio_ffmpeg

            writer = imageio_ffmpeg.write_frames(
                str(root / "trajectory.mp4"),
                (width, height),
                fps=rate_hz / stride,
                codec="libx264",
                pix_fmt_in="rgb24",
                macro_block_size=2,
                output_params=["-crf", "18"],
            )
            writer.send(None)
            for image in images:
                writer.send(np.ascontiguousarray(image))
            writer.close()
        manifest["status"] = "completed"
    except Exception as exc:
        manifest.update(status="error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        summary_path.write_text(json.dumps(manifest, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m sim_exam review t2", description=__doc__
    )
    p.add_argument("episode")
    p.add_argument("--output", required=True)
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--video", action="store_true")
    p.add_argument("--spp", type=int, default=DEFAULT_SPP)
    p.add_argument("--frame-indices", type=int, nargs="+")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=960)
    p.add_argument("--annotate", action="store_true")
    p.add_argument("--view", choices=sorted(VIEWS), default="overview")
    a = p.parse_args(argv)
    run(
        a.episode,
        a.output,
        stride=a.stride,
        video=a.video,
        spp=a.spp,
        frame_indices=a.frame_indices,
        width=a.width,
        height=a.height,
        annotate=a.annotate,
        view=a.view,
    )


if __name__ == "__main__":
    main()
