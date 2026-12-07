"""Bake tightly cropped product photos for the seeded D2 order cards."""

import copy
import hashlib
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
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
from sim_exam.io import atomic_json  # noqa: E402
from sim_exam.paths import asset_root, cache_root  # noqa: E402
from sim_exam.tasks import generate_scene  # noqa: E402


def bake(asset, path):
    scene = Scene("reference", 1, 0, "test", "Published icon", {})
    add_body(scene, "item", copy.deepcopy(asset), [0, 0, 0], static=True)
    floor_z = float(visual_mesh(asset).bounds[0, 2])
    background = primitive_asset("paper", [5, 5, 0.01], "#f4eee3")
    add_body(scene, "background", background, [0, 0, floor_z - 0.005], static=True)
    # Match the successful construction-reference artwork lighting.
    project = studio_project()
    for light, strength, radius in zip(
        project["lights"]["assets"], [5.0, 0.65, 0.0], [0.16, 0.35, 0.30]
    ):
        light.update(intensity=strength, radius=radius)
    for instance, position in zip(
        project["lights"]["instances"],
        [[-0.25, -0.55, 0.85], [0.65, 0.45, 1.1], [0.65, -0.50, 0.45]],
    ):
        instance["translation"] = (Z_TO_Y[:3, :3] @ position).tolist()
    project["renderer"].update(rtxMaxBounces=8, rtxSecondaryRayOffset=0.00002)
    project["tonemapping"]["exposure"] = 1.15
    scene.metadata["offline_project"] = project
    extent = max(asset["size"]) * 1.45
    eye = np.array([-1.0, -0.25, 0.50])
    distance = float(np.linalg.norm(eye))
    camera = dict(
        eye=eye.tolist(),
        center=[0, 0, 0],
        up=[0, 0, 1],
        fov=float(np.rad2deg(2 * np.arctan(extent / (2 * distance)))),
    )
    poses = {b["id"]: [*b["position"], *b["quaternion"]] for b in scene.bodies}
    directory = (
        cache_root()
        / "task-icon-pbr"
        / canonical_hash({"asset": asset, "camera": camera, "lighting": project})
    )
    with OfflineSceneRenderer(
        scene, tuple(poses), directory, width=768, height=768
    ) as renderer:
        for _ in range(4):
            rgba = renderer.capture(poses, **camera, spp=256)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(np.asarray(rgba)[:, :, :3])
    # Crop from the actual projected mesh so the product fills a portrait tile.
    forward = -eye / distance
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    points = (visual_mesh(asset).vertices - eye) @ np.column_stack([right, up, forward])
    scale = np.tan(np.deg2rad(camera["fov"]) / 2)
    pixels = points[:, :2] / points[:, 2, None] / scale
    pixels = (pixels * [1, -1] + 1) * 384
    low, high = pixels.min(axis=0), pixels.max(axis=0)
    margin = np.array([0.12, 0.05]) * (high - low)
    box = np.r_[np.maximum(0, low - margin), np.minimum(768, high + margin)]
    image = image.crop(tuple(np.rint(box).astype(int)))
    image.save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = asset_root()
    if (root / "RELEASE").exists():
        raise SystemExit("Use assets dev")
    records = {}
    assets = {}
    for seed in range(32):
        scene = generate_scene("S4", 2, seed, variant=0)
        for asset in scene.assets.values():
            if "sku" in asset:
                assets[asset["sku"]] = asset
        if len(assets) == 8:
            break
    if len(assets) != 8:
        raise ValueError("Incomplete product icon catalog")
    for sku, asset in assets.items():
        relative = f"tasks/d2/icons/{sku.replace(' ', '-')}.png"
        records[relative] = bake(asset, root / relative)
    atomic_json(
        root / "tasks/d2/icons/manifest.json",
        {
            "generator": "scripts/assets/generate-d2-product-photos.py",
            "kind": "authored_asset_icons",
            "physics_executed": False,
            "files": records,
        },
    )
    print(f"Generated {len(records)} icons", flush=True)


if __name__ == "__main__":
    main()
