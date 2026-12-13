"""Render an authored A1 target illustration, never an execution result."""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sim_exam.core.assets import visual_mesh  # noqa: E402
from sim_exam.core.scene import Scene, add_body, primitive_asset  # noqa: E402
from sim_exam.core.vulkan import (  # noqa: E402
    Z_TO_Y,
    OfflineSceneRenderer,
    studio_project,
)
from sim_exam.tasks.p1 import fitted_view  # noqa: E402


def render_card(source, variant, output, spp=256):
    """Target poses are design input, recorded explicitly as reference artwork."""
    goal = source.goals[variant]
    view = fitted_view(source, goal["targets"])
    scene = Scene(
        "P1", source.level, source.seed, source.split, "Reference artwork", {}
    )
    floor_z = np.inf
    for target in goal["targets"]:
        asset = copy.deepcopy(source.assets[target["asset_id"]])
        add_body(
            scene,
            target["body"],
            asset,
            target["position"],
            quaternion=target["quaternion"],
            static=True,
        )
        world = (
            Rotation.from_quat(target["quaternion"]).apply(visual_mesh(asset).vertices)
            + target["position"]
        )
        floor_z = min(floor_z, float(world[:, 2].min()))
    add_body(
        scene,
        "paper",
        primitive_asset("paper", [5, 5, 0.01], "#f4eee3"),
        [0, 0, floor_z - 0.005],
        static=True,
    )
    project = studio_project()
    # The key is visibly stronger than the fill. Its finite size gives soft
    # cast shadows while the path tracer supplies contact shadow and bounce.
    for light, strength, radius in zip(
        project["lights"]["assets"], [5.0, 0.65, 0.0], [0.16, 0.35, 0.30]
    ):
        light.update(intensity=strength, radius=radius)
    for instance, position in zip(
        project["lights"]["instances"],
        [[-0.25, -0.55, 0.85], [0.65, 0.45, 1.1], [0.65, -0.50, 0.45]],
    ):
        instance["translation"] = (Z_TO_Y[:3, :3] @ position).tolist()
    # The renderer's own secondary-ray offset: 2e-5 m self-shadows every
    # surface under the fixed I4 lighting (black paper, striped bricks).
    project["renderer"].update(rtxMaxBounces=8)
    project["tonemapping"]["exposure"] = 1.15
    scene.metadata["offline_project"] = project
    matrix = np.asarray(view["camera_to_world"])
    eye = matrix[:3, 3]
    center = eye + matrix[:3, 2]
    vertical_extent = view["orthographic_width"] * 0.75 * 1.16
    camera = {
        "eye": eye.tolist(),
        "center": center.tolist(),
        "fov": float(np.rad2deg(2 * np.arctan(vertical_extent / 2))),
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "source-scene.json").write_text(
        json.dumps(source.to_dict(), ensure_ascii=False, indent=2)
    )
    poses = {b["id"]: [*b["position"], *b["quaternion"]] for b in scene.bodies}
    with OfflineSceneRenderer(
        scene, tuple(poses), output, width=1600, height=1200
    ) as renderer:
        rgba = renderer.capture(poses, **camera, spp=spp)
        Image.fromarray(np.asarray(rgba)[:, :, :3]).save(output / "reference.png")
        stats = renderer.renderer.render_stats()
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "kind": "authored_goal_reference",
                "physics_executed": False,
                "not_execution_evidence": True,
                "task": "A1",
                "level": source.level,
                "variant": variant,
                "split": source.split,
                "source_scene_hash": source.scene_hash,
                "target_poses": goal["targets"],
                "camera": camera,
                "spp": spp,
                "render_stats": stats,
            },
            indent=2,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--variant", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--spp", type=int, default=256)
    args = parser.parse_args()
    render_card(
        Scene.from_dict(json.loads(args.scene.read_text())),
        args.variant,
        args.output,
        args.spp,
    )


if __name__ == "__main__":
    main()
