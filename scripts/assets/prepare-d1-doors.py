"""Author D1 wood-frame glass and solid oak doors, retaining physical hinges."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
sys.path.insert(0, str(ROOT))


def main():
    from sim_exam.core.assets import geometry_mesh
    from sim_exam.core.scene import scene_bounds
    from sim_exam.tasks import generate_scene

    cabinet = generate_scene("S3", 1, 0, variant=0)
    boards = {
        b["id"]: scene_bounds(b, cabinet.assets[b["asset_id"]])
        for b in cabinet.bodies
        if b["id"].startswith("shelf_")
    }

    out = ASSETS / "tasks/d1/doors-v1"
    out.mkdir(parents=True, exist_ok=True)
    # Use the clean reference patch, not the cabinet UV atlas (which contains
    # island boundaries that would appear as seams on a single door panel).
    sample = np.asarray(
        Image.open(
            ASSETS / "tasks/d1/sources/p2-reference-materials/oak-sample.png"
        ).convert("RGB"),
        dtype=np.float32,
    )
    low = gaussian_filter(
        sample, (max(4, sample.shape[0] / 9), max(4, sample.shape[1] / 9), 0)
    )
    colour = np.clip(np.array([191, 158, 112]) + (sample - low) * 0.85, 0, 255).astype(
        np.uint8
    )
    texture = Image.fromarray(colour).resize((2048, 2048), Image.Resampling.LANCZOS)
    wood = trimesh.visual.material.PBRMaterial(
        name="oak",
        baseColorTexture=texture,
        baseColorFactor=[255, 255, 255, 255],
        metallicFactor=0,
        roughnessFactor=0.65,
    )
    glass = trimesh.visual.material.PBRMaterial(
        name="glass",
        baseColorFactor=[245, 250, 255, 255],
        metallicFactor=0,
        roughnessFactor=0.047065556049346924,
        doubleSided=True,
    )
    metal = trimesh.visual.material.PBRMaterial(
        name="handle",
        baseColorFactor=[185, 177, 160, 255],
        metallicFactor=0.85,
        roughnessFactor=0.28,
    )
    extensions = {
        "glass": {
            "KHR_materials_transmission": {"transmissionFactor": 0.95},
            "KHR_materials_ior": {"ior": 1.45},
        }
    }
    manifest = {}
    for kind in ["glass", "wood"]:
        for col in [0, 1]:
            sign = -1 if col == 0 else 1

            def box(size, position, material):
                return (dict(shape="box", size=size, position=position), material)

            row = 1 if kind == "glass" else 0
            gap = 0.002
            bottom = float(boards[f"shelf_floor_{row}"][1][2])
            top = float(boards[f"shelf_floor_{row + 1}"][0][2])
            side = float(boards[f"shelf_side_{1 - col}"][col][1])
            divider = float(boards["shelf_divider"][1 - col][1])
            width, height = abs(side - divider) - 2 * gap, top - bottom - 2 * gap
            front = float(boards[f"shelf_side_{1 - col}"][0][0])
            hinge = [front, side + sign * gap, (top + bottom) / 2]
            # Pin lies on the front outer edge. The entire panel thickness is
            # behind it, so a single revolute hinge can swing clear of the side.
            parts = [box([0.018, width, height], [0.009, sign * width / 2, 0], wood)]
            if kind == "glass":
                parts = [
                    box(
                        [0.006, width - 0.036, height - 0.036],
                        [0.009, sign * width / 2, 0],
                        glass,
                    )
                ]
                parts += [
                    box([0.018, 0.018, height], [0.009, sign * y, 0], wood)
                    for y in [0.009, width - 0.009]
                ]
                parts += [
                    box(
                        [0.018, width - 0.036, 0.018],
                        [0.009, sign * width / 2, z],
                        wood,
                    )
                    for z in [-height / 2 + 0.009, height / 2 - 0.009]
                ]
            handle_y = sign * (width - (0.009 if kind == "glass" else 0.026))
            parts += [
                (
                    dict(
                        shape="cylinder",
                        size=[0.012, 0.012, 0.046],
                        position=[-0.0175, handle_y, z],
                        quaternion=Rotation.from_euler("y", np.pi / 2)
                        .as_quat()
                        .tolist(),
                    ),
                    metal,
                )
                for z in [-0.036, 0.036]
            ]
            parts += [
                (
                    dict(
                        shape="cylinder",
                        size=[0.012, 0.012, 0.084],
                        position=[-0.041, handle_y, 0],
                    ),
                    metal,
                )
            ]
            collision = [p for p, m in parts]
            # The revolute joint is the physical hinge. Hardware surfaces are
            # visual detail, avoiding contact impulses inside the pin assembly.
            fixed_parts = []
            for z in [-height * 0.31, height * 0.31]:
                parts += [
                    (
                        dict(
                            shape="cylinder",
                            size=[0.005, 0.005, 0.022],
                            position=[0, 0, z],
                        ),
                        metal,
                    )
                ]
                parts += [box([0.001, 0.012, 0.020], [-0.0005, sign * 0.006, z], metal)]
                fixed_parts += [
                    box([0.020, 0.001, 0.020], [0.007, -sign * 0.0015, z], metal)
                ]
            scene = trimesh.Scene()
            for index, (part, material) in enumerate(parts):
                mesh = geometry_mesh(part)
                mesh.unmerge_vertices()
                _ = mesh.vertex_normals
                mesh.visual = trimesh.visual.texture.TextureVisuals(
                    uv=mesh.vertices[:, [1, 2]] / 0.25, material=material
                )
                scene.add_geometry(mesh, node_name=f"part_{index}")

            def process(tree):
                for material in tree.get("materials", []):
                    if material.get("name") in extensions:
                        material["extensions"] = extensions[material["name"]]
                        tree["extensionsUsed"] = list(extensions[material["name"]])

            path = out / f"{kind}-{col}.glb"
            temporary = path.with_suffix(".tmp.glb")
            temporary.write_bytes(
                scene.export(file_type="glb", tree_postprocessor=process)
            )
            temporary.replace(path)
            manifest[path.stem] = dict(
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                collision=collision,
                hinge_position=hinge,
                panel_size=[0.018, width, height],
                center_of_mass=[0.009, sign * width / 2, 0],
                bounds=[
                    [-0.047, min(0, sign * width), -height / 2],
                    [0.018, max(0, sign * width), height / 2],
                ],
                size=[0.065, width, height],
                opening=dict(
                    bottom=bottom,
                    top=top,
                    side=side,
                    divider=divider,
                    front=front,
                    gap=gap,
                ),
                material_extensions_by_name=extensions if kind == "glass" else {},
                source="Authored geometry; wood colour from user-requested P2 reference material",
                license="Generated reference texture: provider terms apply; authored geometry: repository license",
            )
            fixed_scene = trimesh.Scene()
            for index, (part, material) in enumerate(fixed_parts):
                mesh = geometry_mesh(part)
                mesh.unmerge_vertices()
                _ = mesh.vertex_normals
                mesh.visual = trimesh.visual.texture.TextureVisuals(
                    uv=np.zeros((len(mesh.vertices), 2)), material=material
                )
                fixed_scene.add_geometry(mesh, node_name=f"mount_{index}")
            fixed_path = out / f"{kind}-{col}-mount.glb"
            temporary = fixed_path.with_suffix(".tmp.glb")
            temporary.write_bytes(fixed_scene.export(file_type="glb"))
            temporary.replace(fixed_path)
            manifest[path.stem]["mount"] = dict(
                file=fixed_path.name,
                sha256=hashlib.sha256(fixed_path.read_bytes()).hexdigest(),
            )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
