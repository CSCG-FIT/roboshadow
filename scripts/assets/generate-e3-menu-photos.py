"""Bake full-size E3 dish photographs from the actual bowl and food assets."""

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sim_exam.core.asset_files import referenced_asset_files  # noqa: E402
from sim_exam.core.assets import visual_mesh  # noqa: E402
from sim_exam.core.scene import (  # noqa: E402
    Scene,
    add_body,
    canonical_hash,
    primitive_asset,
)
from sim_exam.core.vulkan import (  # noqa: E402
    Z_TO_Y,
    OfflineSceneRenderer,
    studio_project,
)
from sim_exam.io import atomic_bytes, atomic_json  # noqa: E402
from sim_exam.paths import asset_root, cache_root  # noqa: E402
from sim_exam.tasks.d4 import (  # noqa: E402
    FOOD_COLORS,
    food_asset,
    food_offset,
    serving_bowl,
)


def image_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def photograph(kind, spp):
    scene = Scene("D4", 1, 0, "test", "Authored dish photograph", {})
    bowl = serving_bowl("menu_bowl")
    food = food_asset("menu_food", kind, FOOD_COLORS[kind], "test")
    food_z = food_offset(food)
    add_body(scene, "bowl", bowl, [0, 0, 0], static=True)
    add_body(scene, "food", food, [0, 0, food_z], static=True)
    bowl_vertices = visual_mesh(bowl).vertices
    food_vertices = visual_mesh(food).vertices + [0, 0, food_z]
    vertices = np.concatenate([bowl_vertices, food_vertices])
    floor_z = float(bowl_vertices[:, 2].min())
    add_body(
        scene,
        "paper",
        primitive_asset("paper", [5, 5, 0.01], "#f4eee3"),
        [0, 0, floor_z - 0.005],
        static=True,
    )
    # The A1 artwork studio: a broad warm key, weak fill and contact shadows.
    project = studio_project()
    for light, intensity, radius in zip(
        project["lights"]["assets"], [5.0, 0.65, 0.0], [0.16, 0.35, 0.30], strict=True
    ):
        light.update(intensity=intensity, radius=radius)
    for light, position in zip(
        project["lights"]["instances"],
        [[-0.25, -0.55, 0.85], [0.65, 0.45, 1.1], [0.65, -0.50, 0.45]],
        strict=True,
    ):
        light["translation"] = (Z_TO_Y[:3, :3] @ position).tolist()
    project["renderer"].update(rtxMaxBounces=8, rtxSecondaryRayOffset=0.00002)
    project["tonemapping"]["exposure"] = 1.15
    scene.metadata["offline_project"] = project
    scene.asset_files = referenced_asset_files({"assets": scene.assets})
    width, height = 1280, 1024
    center = np.array([0, 0, 0.010])
    eye = center + np.array([-0.35, -0.45, 0.75])
    forward = center - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)

    def project_points(points, scale):
        camera_points = (points - eye) @ np.column_stack([right, up, forward])
        xy = camera_points[:, :2] / camera_points[:, 2, None] / scale
        return xy * [height / 2, -height / 2] + [width / 2, height / 2]

    camera_points = (vertices - eye) @ np.column_stack([right, up, forward])
    normalized = camera_points[:, :2] / camera_points[:, 2, None]
    scale = (
        max(
            np.abs(normalized[:, 0]).max() * height / width,
            np.abs(normalized[:, 1]).max(),
        )
        * 1.12
    )
    camera = {
        "eye": eye.tolist(),
        "center": center.tolist(),
        "up": [0, 0, 1],
        "fov": float(np.rad2deg(2 * np.arctan(scale))),
    }
    key = canonical_hash(
        {"scene": scene.scene_hash, "camera": camera, "lighting": project, "spp": spp}
    )
    cache = cache_root() / "e3-menu-photos" / key
    cache.mkdir(parents=True, exist_ok=True)
    raw = cache / "photograph.png"
    if raw.is_file():
        with Image.open(raw) as image:
            image = image.convert("RGB")
    else:
        poses = {
            body["id"]: [*body["position"], *body["quaternion"]]
            for body in scene.bodies
        }
        with OfflineSceneRenderer(
            scene, tuple(poses), cache, width=width, height=height
        ) as renderer:
            rgba = renderer.capture(poses, **camera, spp=spp)
        image = Image.fromarray(np.asarray(rgba)[:, :, :3])
        atomic_bytes(raw, image_bytes(image))
    projected = project_points(vertices, scale)
    low, high = projected.min(axis=0), projected.max(axis=0)
    margin = (high - low) * [0.05, 0.07]
    box = np.r_[np.maximum(0, low - margin), np.minimum([width, height], high + margin)]
    full = image.crop(tuple(np.rint(box).astype(int)))
    # Tight portrait for multi-item cards: retain bowl context around the food,
    # clipping only the outer side rims instead of shrinking a whole photo.
    food_pixels = project_points(food_vertices, scale)
    focus = (food_pixels.min(axis=0) + food_pixels.max(axis=0)) / 2
    close_height = min(height, int((high[1] - low[1]) * 1.12))
    close_width = round(close_height * 0.72)
    left = int(np.clip(focus[0] - close_width / 2, 0, width - close_width))
    top = int(np.clip(focus[1] - close_height * 0.43, 0, height - close_height))
    close = image.crop((left, top, left + close_width, top + close_height))
    return (
        full,
        close,
        {
            "source_scene_hash": scene.scene_hash,
            "source_files": scene.asset_files,
            "camera": camera,
            "lighting": project,
            "spp": spp,
            "full_crop_pixels": np.rint(box).astype(int).tolist(),
            "close_crop_pixels": [left, top, left + close_width, top + close_height],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spp", type=int, default=256)
    args = parser.parse_args()
    root = asset_root()
    if (root / "RELEASE").exists():
        raise SystemExit("Generate in an asset development tree")
    records = {}
    for kind in FOOD_COLORS:
        full, close, info = photograph(kind, args.spp)
        for suffix, image in (("", full), ("-close", close)):
            relative = f"tasks/e3/icons/{kind}{suffix}.png"
            payload = image_bytes(image)
            atomic_bytes(root / relative, payload)
            records[relative] = {"sha256": hashlib.sha256(payload).hexdigest(), **info}
        print(f"Rendered {kind} dish photograph", flush=True)
    atomic_json(
        root / "tasks/e3/icons/manifest.json",
        {
            "generator": "scripts/assets/generate-e3-menu-photos.py",
            "kind": "authored_food_reference",
            "physics_executed": False,
            "not_execution_evidence": True,
            "files": records,
        },
    )
    print(json.dumps({"photos": len(records)}), flush=True)


if __name__ == "__main__":
    main()
