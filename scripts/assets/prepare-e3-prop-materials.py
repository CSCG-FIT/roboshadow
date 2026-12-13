"""Bake opaque ceramic and wood PBR onto the imported Tripo E3 meshes.

Run after import-tripo-assets.py. Keeps geometry and UVs, uses world-oriented
wood on both disk faces and a separate edge mapping, and records provenance.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
ASSETS = ASSETS / "common/generated"
RESOLUTION = 2048


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def surface_atlas(mesh, size):
    """Rasterize physical face orientation and local positions into existing UVs."""
    n = RESOLUTION
    positions = np.zeros((n, n, 3), dtype=np.float32)
    normals = np.zeros_like(positions)
    occupied = np.zeros((n, n), dtype=bool)
    triangles = mesh.triangles * size
    physical_normals = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    physical_normals /= np.maximum(
        np.linalg.norm(physical_normals, axis=1)[:, None], 1e-12
    )
    for face, normal in zip(mesh.faces, physical_normals):
        uv = mesh.visual.uv[face].copy()
        uv[:, 1] = 1 - uv[:, 1]
        uv = uv * (n - 1)
        lo = np.maximum(np.floor(uv.min(0)).astype(int), 0)
        hi = np.minimum(np.ceil(uv.max(0)).astype(int), n - 1)
        xx, yy = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
        a, b, c = uv
        determinant = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(determinant) < 1e-10:
            continue
        w0 = ((b[1] - c[1]) * (xx - c[0]) + (c[0] - b[0]) * (yy - c[1])) / determinant
        w1 = ((c[1] - a[1]) * (xx - c[0]) + (a[0] - c[0]) * (yy - c[1])) / determinant
        w2 = 1 - w0 - w1
        valid = (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5)
        y, x = yy[valid], xx[valid]
        weights = np.stack([w0[valid], w1[valid], w2[valid]], axis=-1)
        positions[y, x] = weights @ mesh.vertices[face]
        normals[y, x] = normal
        occupied[y, x] = True
    # Full gutter padding prevents mip filtering from exposing empty UV space.
    nearest = ndimage.distance_transform_edt(
        ~occupied, return_distances=False, return_indices=True
    )
    return positions[tuple(nearest)], normals[tuple(nearest)]


def prepare(name, size):
    folder = ASSETS / name
    mesh = trimesh.load(folder / "visual.glb", force="mesh")
    positions, normals = surface_atlas(mesh, np.asarray(size))
    rng = np.random.default_rng(922)
    noise = rng.normal(0, 1, (RESOLUTION, RESOLUTION)).astype(np.float32)
    fine = ndimage.gaussian_filter(noise, 0.7)
    if name == "e3_ceramic_bowl":
        inner = (np.sum(positions[:, :, :2] * normals[:, :, :2], axis=2) < -0.05) | (
            normals[:, :, 2] > 0.6
        )
        foot = (positions[:, :, 2] < -0.43) & (normals[:, :, 2] < -0.2)
        color = np.where(inner[:, :, None], [237, 233, 219], [230, 221, 203]).astype(
            float
        )
        color = np.where(foot[:, :, None], [201, 185, 159], color)
        color += fine[:, :, None] * 1.2
        rough = np.where(foot, 0.68, np.where(inner, 0.27, 0.34)) + fine * 0.012
        bump = fine * 0.02
        provenance = {
            "kind": "procedural satin ivory ceramic",
            "surfaces": "glazed interior/exterior; matte unglazed bottom foot",
            "seed": 922,
        }
    else:
        source = folder / "pbr-source/wood_table_001_diff_2k.jpg"
        texture = np.asarray(Image.open(source).convert("RGB"), dtype=float)
        top_bottom = np.abs(normals[:, :, 2]) > 0.6
        u = np.where(
            top_bottom,
            0.33 + positions[:, :, 0] * 0.4 / 1.5,
            np.arctan2(positions[:, :, 1], positions[:, :, 0]) / (2 * np.pi),
        )
        v = np.where(
            top_bottom,
            0.58 + positions[:, :, 1] * 0.4 / 1.5,
            0.72 + positions[:, :, 2] * 0.025 / 1.5,
        )
        coords = [(v % 1) * (texture.shape[0] - 1), (u % 1) * (texture.shape[1] - 1)]
        color = np.stack(
            [
                ndimage.map_coordinates(texture[:, :, i], coords, order=1)
                for i in range(3)
            ],
            axis=-1,
        )
        # Warm oiled finish, with an untreated, rougher underside.
        bottom = normals[:, :, 2] < -0.6
        color = np.array([181, 139, 89]) + 0.65 * (
            color - np.median(color, axis=(0, 1))
        )
        color *= np.where(bottom[:, :, None], 0.94, 1.0)
        luminance = color.mean(axis=2) / 255
        rough = (
            np.where(bottom, 0.62, np.where(top_bottom, 0.42, 0.5))
            + (luminance - 0.5) * 0.08
        )
        bump = ndimage.gaussian_filter(luminance, 0.8) * 0.4
        provenance = {
            "kind": "Poly Haven CC0 wood albedo; derived roughness and subtle normal",
            "source": "pbr-source/wood_table_001_diff_2k.jpg",
            "source_sha256": digest(source),
            "license": "CC0-1.0",
            "license_file": "pbr-source/provenance.json",
            "surfaces": "planar top/bottom grain; cylindrical edge UV; matte underside",
            "physical_source_tile_m": 1.5,
        }
    dy, dx = np.gradient(bump)
    normal = np.stack([-dx, dy, np.ones_like(dx)], axis=-1)
    normal /= np.linalg.norm(normal, axis=2)[:, :, None]
    maps = {
        "baseColorTexture": ("basecolor.png", np.clip(color, 0, 255).astype(np.uint8)),
        "normalTexture": ("normal.png", np.rint((normal + 1) * 127.5).astype(np.uint8)),
        "metallicRoughnessTexture": (
            "metallic-roughness.png",
            np.stack(
                [
                    np.full_like(rough, 255),
                    np.clip(rough * 255, 0, 255),
                    np.zeros_like(rough),
                ],
                axis=-1,
            ).astype(np.uint8),
        ),
    }
    textures = {}
    material = mesh.visual.material
    material.alphaMode = "OPAQUE"
    material.baseColorFactor = [255, 255, 255, 255]
    material.metallicFactor = 0.0
    material.roughnessFactor = 1.0
    for field, (filename, pixels) in maps.items():
        image = Image.fromarray(pixels)
        setattr(material, field, image)
        image.save(folder / filename)
        textures[field] = {
            "file": filename,
            "sha256": digest(folder / filename),
            "size": list(image.size),
        }
    mesh.export(folder / "visual.glb")
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["geometry"]["sha256"] = digest(folder / "visual.glb")
    manifest["textures"] = textures
    manifest["material_override"] = {
        **provenance,
        "script": "scripts/assets/prepare-e3-prop-materials.py",
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(name, "PBR baked; geometry and UVs retained")


if __name__ == "__main__":
    prepare("e3_ceramic_bowl", [0.1, 0.1, 0.04])
    prepare("e3_wooden_turntable", [0.4, 0.4, 0.025])
