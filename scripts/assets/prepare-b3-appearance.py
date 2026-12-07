"""Build B3's glossy ABS brick GLBs, deterministically.

Bodies are rounded boxes (convex hull of corner spheres), studs are cylinders
with a chamfered rim; both stay inside the collision boxes. The material is
procedural: the brick colour, low roughness, a thin clear coat and ABS's
refractive index. Baseplates additionally carry four fixed 2x2-stud color
patches in plate-local XY coordinates.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sim_exam.paths import asset_root  # noqa: E402
from sim_exam.tasks import generate_scene  # noqa: E402
from sim_exam.tasks.p3.appearance import (  # noqa: E402
    FOLDER,
    MATERIAL,
    MATERIAL_EXTENSIONS,
    REVISION,
)
from sim_exam.tasks.p3.objects import COLORS  # noqa: E402

ASSETS = asset_root()

BEVEL = {"lego": 0.00025, "duplo": 0.0004}
STUD_CHAMFER = {"lego": 0.00018, "duplo": 0.0003}
SEGMENTS = 40


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rounded_box(size, center, radius):
    half = np.asarray(size) / 2 - radius
    corners = [
        np.asarray(center) + half * np.array(signs)
        for signs in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)
    ]
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=radius)
    points = np.concatenate([sphere.vertices + c for c in corners])
    return trimesh.convex.convex_hull(points)


def stud(center_xy, base_z, height, radius, chamfer):
    angles = np.linspace(0, 2 * np.pi, SEGMENTS, endpoint=False)

    def ring(r, z):
        return np.c_[
            center_xy[0] + r * np.cos(angles),
            center_xy[1] + r * np.sin(angles),
            np.full(SEGMENTS, z),
        ]

    top = base_z + height
    points = np.concatenate(
        [
            ring(radius, base_z - 0.0002),  # sink into the body: no seam
            ring(radius, top - chamfer),
            ring(radius - chamfer, top),
        ]
    )
    return trimesh.convex.convex_hull(points)


def brick_mesh(asset):
    system = asset["brick"]["system"]
    body, *studs = asset["visual_source"]
    parts = [rounded_box(body["size"], body["position"], BEVEL[system])]
    for part in studs:
        diameter, _, height = part["size"]
        parts.append(
            stud(
                part["position"][:2],
                part["position"][2] - height / 2,
                height,
                diameter / 2,
                STUD_CHAMFER[system],
            )
        )
    mesh = trimesh.util.concatenate(parts)
    # Hard crease between faces, smooth across the bevels and stud walls.
    return trimesh.graph.smooth_shade(mesh, angle=np.radians(35))


def linear(color):
    srgb = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)]) / 255
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def marked_plate_texture(asset, size=1024):
    """Plate-local XY colors: image top is +Y, image right is +X."""
    image = Image.new("RGB", (size, size), asset["color"])
    draw = ImageDraw.Draw(image)
    marks = asset["corner_markers"]
    width = round(size * marks["size_studs"] / asset["brick"]["length"])
    height = round(size * marks["size_studs"] / asset["brick"]["width"])
    for name, box in (
        ("near_right", (0, size - height, width - 1, size - 1)),
        ("near_left", (0, 0, width - 1, height - 1)),
        ("far_left", (size - width, 0, size - 1, height - 1)),
        ("far_right", (size - width, size - height, size - 1, size - 1)),
    ):
        draw.rectangle(box, fill=COLORS[marks["colors"][name]])
    return image


def main():
    if (ASSETS / "RELEASE").exists():
        raise SystemExit("Use assets dev; published assets are read-only")
    dest = ASSETS / FOLDER
    dest.mkdir(parents=True, exist_ok=True)
    records = {}
    # Colours are permuted per seed; enough seeds cover every shape/colour pair.
    scenes = (
        generate_scene("P3", level, seed, split=split, variant=0)
        for level in (1, 2, 3)
        for split in ("train", "test")
        for seed in range(48)
    )
    for scene in scenes:
        if True:
            for body in scene.bodies:
                asset = scene.assets[body["asset_id"]]
                if "visual_source" not in asset:
                    continue
                path = ASSETS / asset["visual"][0]["path"]
                if path.name in records:
                    continue
                mesh = brick_mesh(asset)
                marked = "corner_markers" in asset
                texture = marked_plate_texture(asset) if marked else None
                if texture is not None:
                    texture.save(path.with_suffix(".png"))
                mesh.visual = trimesh.visual.TextureVisuals(
                    uv=mesh.vertices[:, :2] / np.asarray(asset["size"][:2]) + 0.5
                    if marked
                    else None,
                    material=trimesh.visual.material.PBRMaterial(
                        name="Moulded ABS",
                        baseColorFactor=[1.0, 1.0, 1.0, 1.0]
                        if marked
                        else [*linear(asset["color"]), 1.0],
                        baseColorTexture=texture,
                        metallicFactor=0.0,
                        roughnessFactor=MATERIAL["roughness"],
                        alphaMode="OPAQUE",
                    ),
                )

                def extensions(tree):
                    for material in tree.get("materials", []):
                        material.setdefault("extensions", {}).update(
                            MATERIAL_EXTENSIONS
                        )
                    tree["extensionsUsed"] = sorted(
                        set(tree.get("extensionsUsed", [])) | set(MATERIAL_EXTENSIONS)
                    )

                path.write_bytes(
                    trimesh.exchange.gltf.export_glb(
                        mesh, tree_postprocessor=extensions
                    )
                )
                records[path.name] = {"sha256": digest(path), "asset": asset["id"]}
                if texture is not None:
                    records[path.name]["texture"] = {
                        "path": path.with_suffix(".png").name,
                        "sha256": digest(path.with_suffix(".png")),
                    }
    manifest = {
        "revision": REVISION,
        "generator": "scripts/assets/prepare-b3-appearance.py",
        "recipe_sha256": digest(Path(__file__)),
        "material": MATERIAL,
        "bevel_m": BEVEL,
        "stud_chamfer_m": STUD_CHAMFER,
        "assets": records,
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared {len(records)} B3 GLBs: {dest}")


if __name__ == "__main__":
    main()
