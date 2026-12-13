"""Install original D2 Tripo P2 GLBs without rewriting geometry, UVs or PBR.

Raw provider downloads stay in data/. Public copies include reference images,
prompts, content hashes, and only non-secret generation metadata.
"""

import argparse
import hashlib
import io
import json
import shutil
import struct
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
NAMES = [
    "orange-juice",
    "apple-juice",
    "oat-snack",
    "soap",
    "mint-gum",
    "lemon-gum",
    "milk",
    "water",
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect(path):
    raw = path.read_bytes()
    assert struct.unpack_from("<4sII", raw) == (b"glTF", 2, len(raw))
    offset = 12
    tree, binary = None, None
    while offset < len(raw):
        length, kind = struct.unpack_from("<I4s", raw, offset)
        payload = raw[offset + 8 : offset + 8 + length]
        if kind == b"JSON":
            tree = json.loads(payload)
        elif kind == b"BIN\0":
            binary = payload
        offset += 8 + length
    materials = []
    for material in tree["materials"]:
        pbr = material["pbrMetallicRoughness"]
        maps = {}
        for role, texture in [
            ("basecolor", pbr.get("baseColorTexture")),
            ("normal", material.get("normalTexture")),
            ("metallic_roughness", pbr.get("metallicRoughnessTexture")),
        ]:
            if texture is None:
                raise ValueError(f"Missing {role} PBR map in {path}")
            image = tree["images"][tree["textures"][texture["index"]]["source"]]
            view = tree["bufferViews"][image["bufferView"]]
            start = view.get("byteOffset", 0)
            data = binary[start : start + view["byteLength"]]
            with Image.open(io.BytesIO(data)) as pic:
                size = list(pic.size)
            maps[role] = dict(size=size, sha256=hashlib.sha256(data).hexdigest())
        materials.append(maps)
    return materials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ASSETS / "tasks/d2/sources/pbr")
    parser.add_argument(
        "--output",
        type=Path,
        default=ASSETS / "tasks/d2/products-p2-v1",
    )
    parser.add_argument(
        "--selection", type=Path, help="Reviewed per-SKU model path and yaw overrides"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    selection_path = args.selection or args.source / "selection.json"
    selection = (
        json.loads(selection_path.read_text()) if selection_path.exists() else {}
    )
    assets = {}
    for name in NAMES:
        folder = args.source / "tripo" / name
        choice = selection.get(name, {})
        sources = (
            [ASSETS / choice["model"]]
            if "model" in choice
            else list(folder.rglob("*.glb"))
        )
        if len(sources) != 1:
            raise ValueError(f"Expected exactly one source GLB for {name}: {sources}")
        source = sources[0]
        rotation = Rotation.from_euler(
            "z", choice.get("yaw_degrees", 180), degrees=True
        ) * Rotation.from_euler("x", 90, degrees=True)
        transform = np.eye(4)
        transform[:3, :3] = rotation.as_matrix()
        task = json.loads((source.parent / "task.json").read_text())
        params = task["input"]
        if task["status"] != "success" or params["model_version"] != "P2-20260801":
            raise ValueError(f"Expected a successful P2.0 task for {name}")
        materials = inspect(source)
        geometry = trimesh.load(
            source, force="scene", process=False, skip_materials=True
        )
        geometry.apply_transform(transform)
        # Bounds are measured after Y-up to Z-up conversion; placement uses
        # uniform scale and bottom alignment so package proportions survive.
        bounds = geometry.bounds.tolist()
        destination = args.output / name
        destination.mkdir()
        shutil.copy2(source, destination / "model.glb")
        shutil.copy2(
            args.source / "references" / (name + ".png"), destination / "reference.png"
        )
        shutil.copy2(args.source / (name + "-prompt.txt"), destination / "prompt.txt")
        assets[name] = dict(
            file=name + "/model.glb",
            sha256=sha(source),
            bounds_z_up=bounds,
            quaternion_xyzw=rotation.as_quat().tolist(),
            triangles=sum(len(g.faces) for g in geometry.geometry.values()),
            materials=materials,
            reference_sha256=sha(destination / "reference.png"),
            source=dict(
                provider="Tripo",
                task_id=task["task_id"],
                model=params["model_version"],
                pbr=params["pbr"],
                texture_quality=params["texture_quality"],
                face_limit=params["face_limit"],
                model_seed=params["model_seed"],
                texture_seed=params["texture_seed"],
                credits_consumed=task["credits_consumed"],
            ),
            reference=dict(
                model_requested="gpt-image-2.5-flare",
                file=name + "/reference.png",
                prompt=name + "/prompt.txt",
            ),
            original_glb_bytes_preserved=True,
        )
        print(name, assets[name]["triangles"], materials, flush=True)
    manifest = dict(
        revision="d2-products-p2-v1",
        assets=assets,
        license="User-requested generated output; provider terms apply. No third-party CC license asserted.",
        placement="Y-up to Z-up, front toward -X; uniformly fit inside analytic proxy and align bottom.",
        collision="Existing task-authored collision retained; generated surface detail is visual only.",
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
