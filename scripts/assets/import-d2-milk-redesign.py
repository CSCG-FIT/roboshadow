"""Install the new milk reference and P2 geometry with clean flat-ink PBR."""

import copy
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_path, asset_root  # noqa: E402

ASSETS = asset_root()
SOURCE = ASSETS / "tasks/d2/sources/milk-redesign"
OUTPUT = ASSETS / "tasks/d2/products-material-v5"
OLD = ASSETS / "tasks/d2/products-material-v3"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main():
    materials = module("d2_materials", ROOT / "scripts/assets/prepare-d2-materials.py")
    importer = module("d2_importer", ROOT / "scripts/assets/import-d2-products.py")
    raw = next((SOURCE / "tripo").rglob("model.glb"))
    task = json.loads((raw.parent / "task.json").read_text())
    assert task["input"]["model_version"] == "P2-20260801"
    OUTPUT.mkdir(parents=True, exist_ok=False)
    dest = OUTPUT / "milk"
    dest.mkdir()
    shutil.copy2(raw, dest / "source.glb")
    shutil.copy2(SOURCE / "reference.png", dest / "reference.png")
    shutil.copy2(SOURCE / "prompt.txt", dest / "prompt.txt")
    post = materials.clean("milk", raw, dest / "model.glb", white_cap=False)
    # Recreate the reference's flat printed word instead of P2's invented
    # embossed/doubled letters. Projection changes texture pixels only.
    helper = module("d2_atlas", ROOT / "scripts/assets/prepare-e3-prop-materials.py")
    helper.RESOLUTION = 1024
    source_mesh = trimesh.load(raw, force="mesh", process=False)
    positions, _ = helper.surface_atlas(source_mesh, np.ones(3))
    low, high = source_mesh.bounds
    center = (low + high) / 2
    tree, binary = materials.read_glb(dest / "model.glb")
    maps = materials.images(tree, binary)
    label = Image.new("RGB", (4096, 2048), (239, 240, 237))
    draw = ImageDraw.Draw(label)
    font = ImageFont.truetype(str(asset_path("fonts/DejaVuSans-Bold.ttf")), 380)
    draw.text((2048, 880), "MILK", font=font, fill=(20, 43, 77), anchor="mm")
    label_array = np.asarray(label)
    size = maps["basecolor"][1].size[0]
    color = np.asarray(maps["basecolor"][1]).copy()
    for start in range(0, size, 256):
        yy, xx = np.meshgrid(
            np.linspace(0, 1023, size)[start : start + 256],
            np.linspace(0, 1023, size),
            indexing="ij",
        )
        p = np.stack(
            [
                ndimage.map_coordinates(positions[:, :, i], [yy, xx], order=1)
                for i in range(3)
            ],
            axis=-1,
        )
        h = (p[:, :, 1] - low[1]) / (high[1] - low[1])
        angle = np.arctan2(p[:, :, 2] - center[2], p[:, :, 0] - center[0])
        u = np.clip(0.5 - angle / (2 * np.pi), 0, 1) * 4095
        v = np.clip((0.69 - h) / (0.69 - 0.14), 0, 1) * 2047
        pixels = np.stack(
            [
                ndimage.map_coordinates(label_array[:, :, c], [v, u], order=1)
                for c in range(3)
            ],
            axis=-1,
        )
        substrate = h < 0.86
        color[start : start + 256][substrate] = [239, 240, 237]
        mask = (h >= 0.14) & (h <= 0.69)
        color[start : start + 256][mask] = pixels[mask]
        band = (h >= 0.14) & (h <= 0.23)
        color[start : start + 256][band] = [43, 114, 190]
    materials.write_glb(
        dest / "model.glb",
        dest / "model.glb",
        {maps["basecolor"][0]: Image.fromarray(color)},
    )
    post["output_sha256"] = materials.digest(dest / "model.glb")
    post["operations"].append(
        "Reference-faithful flat MILK ink and blue band projected onto unchanged source UVs; unprinted white HDPE"
    )
    rotation = Rotation.from_euler("z", 180, degrees=True) * Rotation.from_euler(
        "x", 90, degrees=True
    )
    matrix = np.eye(4)
    matrix[:3, :3] = rotation.as_matrix()
    mesh = trimesh.load(raw, force="scene", process=False, skip_materials=True)
    mesh.apply_transform(matrix)
    catalog = json.loads((OLD / "manifest.json").read_text())
    for name, info in catalog["assets"].items():
        if name != "milk":
            info["file"] = "../products-material-v3/" + info["file"]
    params = task["input"]
    info = copy.deepcopy(catalog["assets"]["milk"])
    info.pop("retexture", None)
    info.update(
        file="milk/model.glb",
        sha256=materials.digest(dest / "model.glb"),
        bounds_z_up=mesh.bounds.tolist(),
        quaternion_xyzw=rotation.as_quat().tolist(),
        triangles=sum(len(m.faces) for m in mesh.geometry.values()),
        materials=importer.inspect(dest / "model.glb"),
        reference_sha256=materials.digest(dest / "reference.png"),
        postprocess=post,
        material_revision="d2-milk-redesign-v1",
        geometry_source_file="milk/source.glb",
        geometry_source_sha256=materials.digest(raw),
        reference={
            "model_requested": "gpt-image-2.5-flare",
            "file": "milk/reference.png",
            "prompt": "milk/prompt.txt",
        },
        source={
            "provider": "Tripo",
            "task_id": task["task_id"],
            "model": params["model_version"],
            "pbr": params["pbr"],
            "texture_quality": params["texture_quality"],
            "model_seed": params["model_seed"],
            "texture_seed": params["texture_seed"],
            "credits_consumed": task["credits_consumed"],
        },
    )
    catalog["assets"]["milk"] = info
    catalog["revision"] = "d2-products-material-v5"
    (OUTPUT / "manifest.json").write_text(json.dumps(catalog, indent=2) + "\n")
    (dest / "processing.json").write_text(json.dumps(post, indent=2) + "\n")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
