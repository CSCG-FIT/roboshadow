"""Oak tea-cabinet and frame-and-panel door visuals for F1 L2/L3.

Follows the D1 cabinet look (oak boards, recessed door panel, brushed metal bar
pull, visible hinge knuckles) while every visual stays inside the existing F1
collision boxes: carcass boards, a 14 mm door slab and the pull standoffs/bar.
The hinge is still the door body's revolute joint; knuckles are visual only.
Wood maps are the CC0 Poly Haven wood_table_001 photographs already in
``station/appearance/piece-tray-wood-v1-*``, toned to oak.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
SOURCE = ASSETS / "station/appearance/piece-tray-wood-v1"
DEST = ASSETS / "tasks/f1/cabinet-v1"
TILE_M = 0.30
MAP_PX = 1024
OAK_RGB = np.array([191, 158, 112], float)  # same oak tone as D1


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def oak_material():
    def load(name):
        image = Image.open(f"{SOURCE}-{name}Texture.png").convert("RGB")
        return image.resize((MAP_PX, MAP_PX), Image.Resampling.LANCZOS)

    sample = np.asarray(load("baseColor"), np.float32)
    low = gaussian_filter(sample, (MAP_PX / 9, MAP_PX / 9, 0))
    # Keep the photographed grain detail, re-centred on the D1 oak tone.
    colour = np.clip(OAK_RGB + (sample - low) * 1.1, 0, 255).astype(np.uint8)
    base = Image.fromarray(colour)
    rough = np.asarray(load("metallicRoughness"), float)
    rough[..., 1] = np.clip(rough[..., 1] * 1.1 + 40, 0, 255)  # satin lacquer
    rough[..., 2] = 0
    maps = {
        "oak-basecolor.png": base,
        "oak-normal.png": load("normal"),
        "oak-metallic-roughness.png": Image.fromarray(np.uint8(rough)),
    }
    for name, image in maps.items():
        image.save(DEST / name)
    return trimesh.visual.material.PBRMaterial(
        name="oak",
        baseColorTexture=maps["oak-basecolor.png"],
        normalTexture=maps["oak-normal.png"],
        metallicRoughnessTexture=maps["oak-metallic-roughness.png"],
        metallicFactor=1.0,
        roughnessFactor=1.0,
    )


METAL = trimesh.visual.material.PBRMaterial(
    name="brushed steel",
    baseColorFactor=[196, 194, 188, 255],
    metallicFactor=0.9,
    roughnessFactor=0.3,
)


def board(size, position, material, grain=None):
    """Box with metric planar UVs, wood grain along its longest dimension."""
    mesh = trimesh.creation.box(extents=size)
    mesh.apply_translation(position)
    mesh.unmerge_vertices()
    axis = int(np.argmax(size)) if grain is None else grain
    uv = np.zeros((len(mesh.vertices), 2))
    for face, normal in zip(mesh.faces, mesh.face_normals):
        k = int(np.argmax(np.abs(normal)))
        along = axis if axis != k else [a for a in range(3) if a != k][0]
        across = [a for a in range(3) if a not in (k, along)][0]
        uv[face] = mesh.vertices[face][:, [across, along]] / TILE_M
    # Offset each board so neighbouring boards do not show the same grain.
    uv += (
        np.frombuffer(hashlib.sha256(str(position).encode()).digest()[:2], np.uint8)
        / 255
    )
    mesh.visual = trimesh.visual.texture.TextureVisuals(uv=uv, material=material)
    return mesh


def cylinder(radius, height, position, material, axis="z"):
    mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=32)
    if axis == "x":
        mesh.apply_transform(
            trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])
        )
    mesh.apply_translation(position)
    mesh.visual = trimesh.visual.texture.TextureVisuals(
        uv=np.zeros((len(mesh.vertices), 2)), material=material
    )
    return mesh


def export(meshes, path):
    scene = trimesh.Scene()
    for index, mesh in enumerate(meshes):
        scene.add_geometry(mesh, node_name=f"part_{index}")
    path.write_bytes(scene.export(file_type="glb"))


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    oak = oak_material()
    # Carcass: identical to the F1 collision boards (cabinet origin on table).
    carcass = [
        board([0.22, 0.35, 0.018], [0.11, 0, 0.009], oak, grain=0),
        board([0.22, 0.35, 0.018], [0.11, 0, 0.271], oak, grain=0),
        board([0.22, 0.018, 0.262], [0.11, -0.166, 0.14], oak),
        board([0.22, 0.018, 0.262], [0.11, 0.166, 0.14], oak),
        board([0.018, 0.35, 0.262], [0.211, 0, 0.14], oak, grain=2),
    ]
    export(carcass, DEST / "cabinet.glb")
    # Door (hinge origin): slab x in [-7, 7] mm, y in [-330, 0], z in +/-122.
    width, height, rail = 0.33, 0.244, 0.045
    door = [board([0.007, width, height], [0.0035, -width / 2, 0], oak, grain=2)]
    for y in [-rail / 2, -width + rail / 2]:  # stiles, vertical grain
        door.append(board([0.007, rail, height], [-0.0035, y, 0], oak, grain=2))
    for z in [height / 2 - rail / 2, -height / 2 + rail / 2]:  # rails
        door.append(
            board(
                [0.007, width - 2 * rail, rail], [-0.0035, -width / 2, z], oak, grain=1
            )
        )
    # Recessed centre panel 4 mm behind the frame face.
    door.append(
        board(
            [0.003, width - 2 * rail, height - 2 * rail],
            [-0.0015, -width / 2, 0],
            oak,
            grain=2,
        )
    )
    # Bar pull within the collision standoffs (x -0.046..-0.006, y -0.28).
    for z in [-0.025, 0.025]:
        door.append(cylinder(0.0055, 0.040, [-0.026, -0.28, z], METAL, axis="x"))
    door.append(cylinder(0.006, 0.062, [-0.046, -0.28, 0], METAL))
    # Hinge knuckles on the pin line (visual; the joint is the physical hinge).
    for z in [-height * 0.31, height * 0.31]:
        door.append(cylinder(0.0035, 0.026, [0.0, 0.0015, z], METAL))
    export(door, DEST / "door.glb")
    files = [
        "cabinet.glb",
        "door.glb",
        "oak-basecolor.png",
        "oak-normal.png",
        "oak-metallic-roughness.png",
    ]
    source = json.loads(
        (ASSETS / "station/appearance/piece-tray-wood-v1.json").read_text()
    )
    manifest = {
        "schema": "robobench.f1-cabinet-appearance.v1",
        "script": "scripts/assets/prepare-f1-cabinet.py",
        "style": "D1-like oak carcass, frame-and-panel door, brushed-steel bar pull and hinge knuckles",
        "physics": "Visual only; F1 collision boxes, door mass, joint and latch unchanged",
        "material": {
            "oak": f"Poly Haven wood_table_001 (CC0-1.0) detail re-centred on RGB {OAK_RGB.astype(int).tolist()}; uv tile {TILE_M} m",
            "metal": "baseColor 196/194/188, metallic 0.9, roughness 0.3",
        },
        "source": source["source"],
        "files": {name: {"sha256": digest(DEST / name)} for name in files},
    }
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["files"], indent=1))


if __name__ == "__main__":
    main()
