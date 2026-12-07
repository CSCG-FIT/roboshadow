"""Author the E1 sage silicone coaster's visual mesh and small-scale PBR grain."""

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
DEST = ASSETS / "tasks/e1/silicone-pad-v1"
N = 1024


def textures():
    rng = np.random.default_rng(923)
    noise = rng.standard_normal((N, N))
    fine = gaussian_filter(noise, 0.7)
    fine /= fine.std()
    medium = gaussian_filter(noise, 3)
    medium /= medium.std()
    broad = gaussian_filter(noise, 45)
    broad /= broad.std()
    x, y = np.meshgrid(np.linspace(-0.05, 0.05, N), np.linspace(0.05, -0.05, N))
    # A shallow moulded perimeter detail, with no baked lighting or fake AO.
    qx, qy = abs(x) - 0.044, abs(y) - 0.044
    distance = (
        np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
        + np.minimum(np.maximum(qx, qy), 0)
        - 0.003
    )
    seam = np.exp(-0.5 * (distance / 0.00016) ** 2)
    height = fine * 0.000003 + medium * 0.000004 - seam * 0.000035
    dy, dx = np.gradient(height, 0.1 / (N - 1))
    normal = np.stack([-dx, dy, np.ones_like(dx)], axis=-1)
    normal /= np.linalg.norm(normal, axis=2)[..., None]
    color = (
        np.array([108, 126, 109])
        + (fine * 0.65 + medium * 0.7 + broad * 0.8 - seam * 1.5)[..., None]
    )
    rough = np.clip(0.81 + fine * 0.016 + medium * 0.009 - seam * 0.025, 0.7, 0.9)
    # The right atlas half is a slightly denser moulded edge. Neutral edge
    # normals avoid stretching top-surface grain over the 4 mm thickness.
    edge = np.array([99, 115, 100]) + fine[..., None] * 0.7
    base = np.concatenate([color, edge], axis=1)
    normals = np.concatenate(
        [(normal + 1) * 127.5, np.broadcast_to([128, 128, 255], (N, N, 3))], axis=1
    )
    roughness = np.concatenate([rough, np.clip(0.72 + fine * 0.012, 0.65, 0.8)], axis=1)
    mr = np.stack(
        [np.ones_like(roughness) * 255, roughness * 255, np.zeros_like(roughness)],
        axis=-1,
    )
    images = {}
    for name, pixels in [
        ("basecolor", base),
        ("normal", normals),
        ("metallic-roughness", mr),
    ]:
        image = Image.fromarray(np.clip(np.rint(pixels), 0, 255).astype(np.uint8))
        image.save(DEST / f"{name}.png")
        images[name] = image
    return trimesh.visual.material.PBRMaterial(
        name="sage_moulded_silicone",
        baseColorTexture=images["basecolor"],
        normalTexture=images["normal"],
        metallicRoughnessTexture=images["metallic-roughness"],
        baseColorFactor=[255, 255, 255, 255],
        roughnessFactor=1.0,
        metallicFactor=0.0,
    )


def pad_mesh(material):
    bevel, radius = 0.00055, 0.003
    directions, centres = [], []
    for sx, sy, start in [(1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)]:
        for angle in np.deg2rad(np.linspace(start, start + 90, 13)):
            directions.append([np.cos(angle), np.sin(angle)])
            centres.append([sx * (0.05 - radius), sy * (0.05 - radius)])
    directions, centres = np.array(directions), np.array(centres)
    count = len(directions)
    profiles = [
        (a, -0.002 + bevel + bevel * np.sin(a)) for a in np.linspace(-np.pi / 2, 0, 7)
    ]
    profiles += [
        (a, 0.002 - bevel + bevel * np.sin(a)) for a in np.linspace(0, np.pi / 2, 7)
    ]
    vertices, normals, uv, faces = [], [], [], []
    rings = []
    for a, z in profiles:
        xy = centres + directions * (radius - bevel * (1 - np.cos(a)))
        ring = np.column_stack([xy, np.full(count, z)])
        rings.append(ring)
        n = np.column_stack([directions * np.cos(a), np.full(count, np.sin(a))])
        vertices.extend(np.vstack([ring, ring[:1]]))
        normals.extend(np.vstack([n, n[:1]]))
        uv.extend(
            np.column_stack(
                [
                    np.linspace(0.502, 0.998, count + 1),
                    np.full(count + 1, (z + 0.002) / 0.004),
                ]
            )
        )
    for row in range(len(profiles) - 1):
        for i in range(count):
            a, b = row * (count + 1) + i, (row + 1) * (count + 1) + i
            faces.extend([[a, a + 1, b], [a + 1, b + 1, b]])
    for ring, sign in [(rings[0], -1), (rings[-1], 1)]:
        start = len(vertices)
        vertices.extend(ring)
        vertices.append([0, 0, ring[0, 2]])
        normals.extend([[0, 0, sign]] * (count + 1))
        cap_uv = np.column_stack([(ring[:, 0] / 0.1 + 0.5) / 2, ring[:, 1] / 0.1 + 0.5])
        uv.extend(cap_uv)
        uv.append([0.25, 0.5])
        for i in range(count):
            face = [start + count, start + i, start + (i + 1) % count]
            faces.append(face if sign > 0 else face[::-1])
    mesh = trimesh.Trimesh(
        vertices=vertices, faces=faces, vertex_normals=normals, process=False
    )
    mesh.visual = trimesh.visual.texture.TextureVisuals(uv=uv, material=material)
    return mesh


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    mesh = pad_mesh(textures())
    mesh.export(DEST / "visual.glb")
    manifest = {
        "revision": "e1-silicone-pad-v1",
        "generator": "scripts/assets/prepare-e1-pad.py",
        "provenance": "Original procedural geometry and PBR textures authored for RoboBench; no external images.",
        "seed": 923,
        "size_m": [0.1, 0.1, 0.004],
        "corner_radius_m": 0.003,
        "edge_bevel_m": 0.00055,
        "material": "Sage silicone, nonmetallic, fine mould grain, shallow perimeter detail; no baked highlights or shadows.",
        "collision_note": "Existing nominal flat 100 x 100 x 4 mm box retained. Cosmetic corner/bevel inset stays below 2 mm; central support plane is unchanged.",
        "files": {
            p.name: {
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "bytes": p.stat().st_size,
            }
            for p in sorted(DEST.iterdir())
            if p.suffix in {".png", ".glb"}
        },
    }
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(DEST)


if __name__ == "__main__":
    main()
