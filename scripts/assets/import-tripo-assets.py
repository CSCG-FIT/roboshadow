#!/usr/bin/env python3
"""Normalize V3 representative Tripo P2.0 assets without discarding PBR.

Source downloads stay in data/. Public outputs contain reproducible geometry,
textures, reference images and provenance, never provider credentials or URLs.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
NAMES = (
    "mug",
    "bottle",
    "soap",
    "kettle",
    "salmon_nigiri",
    "tuna_nigiri",
    "steamed_bun",
    "strawberry",
    "e3_ceramic_bowl",
    "e3_wooden_turntable",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def convert(name, source, destination, *, overwrite=False):
    src = source / f"tripo-{name}"
    glb = src / "model.glb"
    task = json.loads((src / "task.json").read_text())
    scene = trimesh.load(glb, force="scene")
    if len(scene.geometry) != 1:
        raise ValueError(
            "Representative importer requires one material mesh; refusing lossy material merging"
        )
    mesh = scene.to_mesh()
    if mesh.visual.kind != "texture":
        raise ValueError("Generated asset has no UV/PBR texture")
    cleanup = {}
    if name == "e3_wooden_turntable":
        # P2 invented disconnected stand pieces below the reference's disk.
        # Weld only a topology copy so the retained source faces keep UV seams.
        topology = mesh.copy()
        topology.merge_vertices(merge_tex=True, merge_norm=True)
        components = trimesh.graph.connected_components(
            topology.face_adjacency,
            nodes=np.arange(len(topology.faces)),
            engine="scipy",
        )
        retained = max(components, key=len)
        cleanup = {
            "operation": "keep largest connected component (serving disk)",
            "source_faces": len(mesh.faces),
            "removed_faces": len(mesh.faces) - len(retained),
        }
        mesh.update_faces(retained)
        mesh.remove_unreferenced_vertices()
    # Tripo GLB is Y-up. Mug handle points toward source -Z. This transform
    # produces benchmark Z-up, with the mug handle toward local +X.
    rotation = Rotation.from_euler("z", -90, degrees=True) * Rotation.from_euler(
        "x", 90, degrees=True
    )
    transform = np.eye(4)
    transform[:3, :3] = rotation.as_matrix()
    mesh.apply_transform(transform)
    original_bounds = mesh.bounds.copy()
    center = np.mean(original_bounds, axis=0)
    if name == "mug":
        # The unhandled cross-axis diameter locates the cylindrical cup body.
        # Near-extreme transverse vertices lie on the cup, not on its handle.
        transverse = mesh.vertices[:, 1]
        radius = np.ptp(transverse) / 2
        strip = np.abs(transverse - np.mean(original_bounds[:, 1])) > 0.9 * radius
        center[0] = np.median(mesh.vertices[strip, 0])
        normalization = np.array([2 * radius, 2 * radius, np.ptp(mesh.vertices[:, 2])])
    else:
        normalization = np.ptp(mesh.vertices, axis=0)
    mesh.apply_translation(-center)
    mesh.apply_scale(1 / normalization)
    if name in {"e3_ceramic_bowl", "e3_wooden_turntable"}:
        # These are solid ceramic/wood props, never transmissive glass.
        mesh.visual.material.alphaMode = "OPAQUE"
        mesh.visual.material.metallicFactor = 0.0
        factor = mesh.visual.material.baseColorFactor
        if factor is not None:
            factor[3] = 255
            mesh.visual.material.baseColorFactor = factor
        if len(mesh.faces) > task["input"]["face_limit"]:
            raise ValueError("Generated mesh exceeds the requested triangle budget")
        cleanup["material"] = "opaque non-metallic ceramic/wood"
    if name == "e3_ceramic_bowl":
        # The plain ivory reference has no dark decals. P2 hallucinated patches
        # into its albedo; repair only those texels from adjacent ceramic color.
        material = mesh.visual.material
        albedo = np.asarray(material.baseColorTexture.convert("RGB")).copy()
        mask = (albedo.min(axis=2) < 150) | (np.ptp(albedo, axis=2) > 80)
        mask = ndimage.binary_dilation(mask, iterations=8)
        if mask.mean() > 0.1:
            raise ValueError("Unexpected bowl texture; automatic patch repair refused")
        nearest = ndimage.distance_transform_edt(
            mask, return_distances=False, return_indices=True
        )
        albedo[mask] = albedo[tuple(nearest[:, mask])]
        material.baseColorTexture = Image.fromarray(albedo)
        normals = np.asarray(material.normalTexture.convert("RGB")).copy()
        normals[mask] = [128, 128, 255]
        material.normalTexture = Image.fromarray(normals)
        roughness = np.asarray(material.metallicRoughnessTexture.convert("RGB")).copy()
        roughness[:, :, 1] = np.maximum(roughness[:, :, 1], 64)
        roughness[:, :, 2] = 0
        material.metallicRoughnessTexture = Image.fromarray(roughness)
        cleanup["albedo_repaired_fraction"] = float(mask.mean())
        cleanup["albedo_repair"] = "nearest ceramic texel for hallucinated dark decals"
        cleanup["roughness_minimum"] = 64 / 255
    out = destination / name
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} already exists; use --overwrite after review")
    out.mkdir(parents=True, exist_ok=True)
    mesh.export(out / "visual.glb")
    material = mesh.visual.material
    textures = {}
    for field, filename in [
        ("baseColorTexture", "basecolor.png"),
        ("normalTexture", "normal.png"),
        ("metallicRoughnessTexture", "metallic-roughness.png"),
    ]:
        texture = getattr(material, field, None)
        if texture is not None:
            texture.save(out / filename)
            textures[field] = {
                "file": filename,
                "sha256": digest(out / filename),
                "size": list(texture.size),
            }
    reference = source / "references" / f"{name}.png"
    prompt = source / "references" / f"{name}-prompt.txt"
    shutil.copy2(reference, out / "reference.png")
    shutil.copy2(prompt, out / "prompt.txt")
    manifest = {
        "schema": "robobench.generated-asset.v1",
        "name": name,
        "purpose": "V3 representative visual asset; not a train/test asset pool",
        "source": {
            "provider": "Tripo",
            "task_id": task["task_id"],
            "model": task["input"]["model_version"],
            "pbr": task["input"].get("pbr"),
            "face_limit": task["input"].get("face_limit"),
            "source_glb_sha256": digest(glb),
        },
        "reference": {
            "model": "gpt-image-2.5-flare",
            "file": "reference.png",
            "sha256": digest(out / "reference.png"),
            "prompt_file": "prompt.txt",
        },
        "coordinates": {
            "source_up": "Y",
            "output_up": "Z",
            "origin": "cup body center" if name == "mug" else "bounding-box center",
            "rotation_xyzw": rotation.as_quat().tolist(),
            "translated_center": center.tolist(),
            "normalization_xyz": normalization.tolist(),
            "scale_semantics": "[body diameter, body diameter, height]"
            if name == "mug"
            else "[overall x, overall y, overall z]",
        },
        "geometry": {
            "file": "visual.glb",
            "sha256": digest(out / "visual.glb"),
            "normalized_bounds": mesh.bounds.tolist(),
            "vertices": len(mesh.vertices),
            "faces": len(mesh.faces),
        },
        "textures": textures,
        "cleanup": cleanup,
        "collision": "not generated; task-authored physical geometry is separate",
        "license": "User-requested generated output; provider terms apply; no third-party CC license asserted",
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                "name": name,
                "output": str(out),
                "bounds": mesh.bounds.tolist(),
                "textures": list(textures),
            }
        )
    )
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="+", choices=NAMES)
    p.add_argument(
        "--source", type=Path, default=ASSETS / "common/generated/sources/tripo"
    )
    p.add_argument("--destination", type=Path, default=ASSETS / "common/generated")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    for name in args.names:
        convert(name, args.source, args.destination, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
