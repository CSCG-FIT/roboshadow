"""Render a task's shared station appearance with the existing offline renderer."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    from sim_exam.core.station import robot_link_poses
    from sim_exam.core.vulkan import OfflineSceneRenderer
    from sim_exam.tasks import generate_scene

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="S1")
    parser.add_argument("--level", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variant", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--camera", type=Path, help="Optional eye/center/fov camera JSON"
    )
    parser.add_argument(
        "--mesh-cache",
        type=Path,
        help="Reuse content-hashed offline mesh exports across views",
    )
    parser.add_argument(
        "--view", choices=["overview", "detail", "arm"], default="overview"
    )
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=1200)
    parser.add_argument("--spp", type=int, default=192)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.mesh_cache:
        args.mesh_cache.mkdir(parents=True, exist_ok=True)
        (args.output / "meshes").symlink_to(
            args.mesh_cache.resolve(), target_is_directory=True
        )
    scene = generate_scene(args.task, args.level, args.seed, variant=args.variant)
    (args.output / "scene.json").write_text(
        json.dumps(scene.to_dict(), ensure_ascii=False, indent=2)
    )
    poses = {b["id"]: [*b["position"], *b["quaternion"]] for b in scene.bodies}
    for robot in scene.robots:
        for name, tf in robot_link_poses(robot).items():
            poses[f"{robot['id']}/{name}"] = [
                *tf[:3, 3],
                *Rotation.from_matrix(tf[:3, :3]).as_quat(),
            ]
    views = {
        "overview": dict(eye=[-1.02, -0.99, 1.25], center=[0.17, 0, 0.33], fov=53),
        "detail": dict(eye=[0.91, -0.61, 0.67], center=[0.37, 0, 0.008], fov=46),
        "arm": dict(eye=[-0.56, -0.80, 0.65], center=[0.08, -0.34, 0.24], fov=42),
    }
    camera = json.loads(args.camera.read_text()) if args.camera else views[args.view]
    with OfflineSceneRenderer(
        scene, tuple(poses), args.output, width=args.width, height=args.height
    ) as renderer:
        rgba = renderer.capture(poses, **camera, spp=args.spp)
        Image.fromarray(np.asarray(rgba)[:, :, :3]).save(args.output / "scene.png")
        manifest = {
            "kind": "initial_scene_preview",
            "physics_executed": False,
            "renderer": "existing Renderer_offline / Vulkan RTX",
            "scene_hash": scene.scene_hash,
            "camera": camera,
            "resolution": [args.width, args.height],
            "requested_path_samples": args.spp,
            "render_stats": renderer.renderer.render_stats(),
            "meshes": renderer.mesh_files,
            "screen": "black",
        }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    print(args.output / "scene.png")


if __name__ == "__main__":
    main()
