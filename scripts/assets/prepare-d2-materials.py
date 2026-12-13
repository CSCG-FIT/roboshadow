"""Clean D2 texture atlases and author dielectric package materials.

Retains all geometry, UV, index and node data. Writes a new asset revision;
keeps original P2 and raw texture V3.5 outputs for comparison.
"""

import argparse
import copy
import hashlib
import importlib.util
import io
import json
import struct
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
OLD = ASSETS / "tasks/d2/products-p2-v1"
RUN = ASSETS / "tasks/d2/sources/texture-v35"
DEST = ASSETS / "tasks/d2/products-material-v3"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_glb(path):
    raw = path.read_bytes()
    n = struct.unpack_from("<I", raw, 12)[0]
    return json.loads(raw[20 : 20 + n]), raw[28 + n :]


def view_bytes(tree, binary, index):
    view = tree["bufferViews"][index]
    start = view.get("byteOffset", 0)
    return binary[start : start + view["byteLength"]]


def images(tree, binary):
    m = tree["materials"][0]
    p = m["pbrMetallicRoughness"]
    roles = {
        "basecolor": p["baseColorTexture"],
        "normal": m["normalTexture"],
        "metallic_roughness": p["metallicRoughnessTexture"],
    }
    result = {}
    for name, texture in roles.items():
        index = tree["textures"][texture["index"]]["source"]
        item = tree["images"][index]
        im = Image.open(
            io.BytesIO(view_bytes(tree, binary, item["bufferView"]))
        ).convert("RGB")
        result[name] = (index, im)
    return result


def smooth_normal_buffers(tree, binary):
    """Weld normals at UV seams; leave positions, indices and UV bytes untouched."""

    def array(index, dimensions):
        a = tree["accessors"][index]
        v = tree["bufferViews"][a["bufferView"]]
        dtype = {5126: "<f4", 5125: "<u4", 5123: "<u2"}[a["componentType"]]
        return np.ndarray(
            (a["count"], dimensions),
            dtype=dtype,
            buffer=view_bytes(tree, binary, a["bufferView"]),
            offset=a.get("byteOffset", 0),
            strides=(
                v.get("byteStride", np.dtype(dtype).itemsize * dimensions),
                np.dtype(dtype).itemsize,
            ),
        ).copy()

    payloads = {}
    for mesh in tree["meshes"]:
        for primitive in mesh["primitives"]:
            attrs = primitive["attributes"]
            vertices = array(attrs["POSITION"], 3)
            faces = array(primitive["indices"], 1).reshape(-1, 3)
            m = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
            unique, inverse = np.unique(
                np.round(vertices, 7), axis=0, return_inverse=True
            )
            summed = np.zeros((len(unique), 3))
            for corner in range(3):
                np.add.at(
                    summed,
                    inverse[faces[:, corner]],
                    m.face_normals * m.face_angles[:, corner, None],
                )
            summed /= np.maximum(np.linalg.norm(summed, axis=1, keepdims=True), 1e-12)
            normals = summed[inverse].astype("<f4")
            a = tree["accessors"][attrs["NORMAL"]]
            v = tree["bufferViews"][a["bufferView"]]
            data = bytearray(view_bytes(tree, binary, a["bufferView"]))
            target = np.ndarray(
                normals.shape,
                dtype="<f4",
                buffer=data,
                offset=a.get("byteOffset", 0),
                strides=(v.get("byteStride", 12), 4),
            )
            target[:] = normals
            payloads[a["bufferView"]] = bytes(data)
    return payloads


def write_glb(source, output, replacements, material_update=True, smooth_normals=False):
    tree, binary = read_glb(source)
    original = copy.deepcopy(tree)
    payloads = smooth_normal_buffers(tree, binary) if smooth_normals else {}
    for index, im in replacements.items():
        buffer = io.BytesIO()
        im.save(buffer, format="PNG", compress_level=3)
        payloads[tree["images"][index]["bufferView"]] = buffer.getvalue()
        tree["images"][index]["mimeType"] = "image/png"
    packed = bytearray()
    for index, view in enumerate(tree["bufferViews"]):
        packed.extend(b"\0" * (-len(packed) % 4))
        data = payloads.get(index, view_bytes(original, binary, index))
        view["byteOffset"] = len(packed)
        view["byteLength"] = len(data)
        packed.extend(data)
    if material_update:
        for material in tree["materials"]:
            material["pbrMetallicRoughness"].update(
                metallicFactor=0.0, roughnessFactor=1.0, baseColorFactor=[1, 1, 1, 1]
            )
            material["normalTexture"]["scale"] = 1.0
            material["alphaMode"] = "OPAQUE"
    tree["buffers"][0]["byteLength"] = len(packed)
    packed.extend(b"\0" * (-len(packed) % 4))
    metadata = json.dumps(tree, separators=(",", ":")).encode()
    metadata += b" " * (-len(metadata) % 4)
    raw = (
        struct.pack("<4sII", b"glTF", 2, 28 + len(metadata) + len(packed))
        + struct.pack("<I4s", len(metadata), b"JSON")
        + metadata
        + struct.pack("<I4s", len(packed), b"BIN\0")
        + packed
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(raw)
    checked, checked_binary = read_glb(output)
    for key in ["meshes", "accessors", "nodes", "scenes"]:
        assert checked.get(key) == original.get(key), key
    for i in range(len(original["bufferViews"])):
        if i not in payloads:
            assert view_bytes(original, binary, i) == view_bytes(
                checked, checked_binary, i
            )
    return {
        "position_index_uv_node_buffers_identical": True,
        "shading_normals_smoothed_at_uv_seams": smooth_normals,
        "source_sha256": digest(source),
        "output_sha256": digest(output),
    }


def height_atlas(source):
    spec = importlib.util.spec_from_file_location(
        "d2_atlas", ROOT / "scripts/assets/prepare-e3-prop-materials.py"
    )
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    helper.RESOLUTION = 512
    mesh = trimesh.load(source, force="mesh", process=False)
    positions, _ = helper.surface_atlas(mesh, np.ones(3))
    lo, hi = mesh.bounds
    return Image.fromarray(
        ((positions[:, :, 1] - lo[1]) / (hi[1] - lo[1])).astype(np.float32)
    )


def clean(name, source, out, *, restore_print_from=None, white_cap=True):
    tree, binary = read_glb(source)
    maps = images(tree, binary)
    albedo = maps["basecolor"][1]
    height = height_atlas(source)
    heights = height.resize(albedo.size, Image.Resampling.BILINEAR)
    color = np.asarray(albedo).copy()
    restore_label = restore_print_from is not None
    if restore_label:
        previous = trimesh.load(restore_print_from, force="mesh", process=False)
        current = trimesh.load(source, force="mesh", process=False)
        assert np.allclose(previous.triangles, current.triangles)
        assert np.array_equal(
            previous.visual.uv[previous.faces], current.visual.uv[current.faces]
        )
        old_color = np.asarray(
            previous.visual.material.baseColorTexture.convert("RGB").resize(albedo.size)
        )
        for start in range(0, color.shape[0], 256):
            h = np.asarray(
                heights.crop(
                    (0, start, color.shape[1], min(start + 256, color.shape[0]))
                )
            )
            label = (h >= 0.14) & (h <= 0.73)
            color[start : start + 256][label] = old_color[start : start + 256][label]
        albedo = Image.fromarray(color)
    smooth = np.asarray(albedo.filter(ImageFilter.SMOOTH))
    bottle = name in {"milk", "water", "orange-juice", "apple-juice"}
    # Restrict neutral brightening to near-white stock, preserving dark print.
    for start in range(0, color.shape[0], 256):
        rgb = color[start : start + 256].astype(np.float32)
        h = np.asarray(
            heights.crop((0, start, color.shape[1], min(start + 256, color.shape[0])))
        )
        low = rgb.min(2)
        high = rgb.max(2)
        chroma = high - low
        weight = np.clip((low - 145) / 55, 0, 1) * np.clip((28 - chroma) / 18, 0, 1)
        if name in {"orange-juice", "apple-juice"}:
            weight *= h > 0.87  # white cap, not fruit/juice artwork
        # Lift broad gray mottling without bleaching black/colored lettering.
        target = np.array([240, 240, 237] if name != "water" else [238, 243, 246])
        clean_white = target + (rgb - target) * 0.22
        rgb = rgb * (1 - weight[:, :, None] * 0.72) + clean_white * (
            weight[:, :, None] * 0.72
        )
        # Remove only tiny, low-contrast speckles; keep print edges sharp.
        diff = np.max(np.abs(rgb - smooth[start : start + 256]), axis=2)
        denoise = (diff < 12)[:, :, None] * 0.35
        rgb = rgb * (1 - denoise) + smooth[start : start + 256] * denoise
        if name in {"milk", "water"}:
            unprinted = (h < 0.12) | ((h > 0.73) & (h < 0.87))
            if name == "milk":
                if white_cap:
                    unprinted |= h > 0.89
                else:
                    unprinted &= chroma < 45
                body = np.array([239, 240, 237], dtype=float)
            else:
                body = np.array([188, 214, 226], dtype=float)
            # The unprinted substrate has no designed marks to preserve.
            residual = (rgb - rgb.mean(axis=2, keepdims=True)) * 0.10
            rgb = np.where(unprinted[:, :, None], body + residual, rgb)
        color[start : start + 256] = np.clip(rgb, 0, 255).astype(np.uint8)
    normal = np.asarray(maps["normal"][1], dtype=np.float32) / 127.5 - 1
    h = np.asarray(height.resize(maps["normal"][1].size, Image.Resampling.BILINEAR))
    label = (h >= 0.14) & (h <= 0.73) if bottle else np.ones(h.shape, dtype=bool)
    strength = np.where(label, 0.035, 0.18)
    normal[:, :, :2] *= strength[:, :, None]
    normal[:, :, 2] = np.sqrt(np.maximum(1 - np.sum(normal[:, :, :2] ** 2, axis=2), 0))
    normal = Image.fromarray(
        np.rint((normal + 1) * 127.5).clip(0, 255).astype(np.uint8)
    )
    size = maps["metallic_roughness"][1].size
    h = np.asarray(height.resize(size, Image.Resampling.BILINEAR))
    if bottle:
        rough = np.full(h.shape, 0.24 if name != "water" else 0.19)
        rough[(h >= 0.14) & (h <= 0.73)] = 0.46
        rough[h > 0.87] = 0.34
    else:
        rough = np.full(h.shape, 0.56 if name != "soap" else 0.50)
    mr = np.zeros((*h.shape, 3), dtype=np.uint8)
    mr[:, :, 0] = 255
    mr[:, :, 1] = np.rint(rough * 255).astype(np.uint8)
    final = {
        "basecolor": Image.fromarray(color),
        "normal": normal,
        "metallic_roughness": Image.fromarray(mr),
    }
    info = write_glb(
        source,
        out,
        {maps[role][0]: im for role, im in final.items()},
        smooth_normals=bottle,
    )
    info["milk_original_print_restored_on_verified_identical_uvs"] = restore_label
    info.update(
        operations=[
            "neutral-stock cleanup with print protection",
            "unprinted milk/water substrate cleanup",
            "reduce fictitious embossed print normals",
            "dielectric material; region-specific roughness",
        ],
        roughness_range=[float(rough.min()), float(rough.max())],
        textures={role: list(im.size) for role, im in final.items()},
    )
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=DEST)
    p.add_argument(
        "--cabinet",
        action="store_true",
        help="Tone-map the existing cabinet to satin warm wood",
    )
    p.add_argument(
        "--old-only",
        action="store_true",
        help="Process old milk/water for comparison, without V3.5",
    )
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.cabinet:
        from scipy.ndimage import gaussian_filter

        original = ASSETS / "tasks/d2/cabinet-v1"
        catalog = json.loads((original / "manifest.json").read_text())
        for name, info in catalog["assets"].items():
            source = original / info["file"]
            tree, binary = read_glb(source)
            maps = images(tree, binary)
            rgb = np.asarray(maps["basecolor"][1], dtype=np.float32)
            luminance = rgb @ np.asarray([0.2126, 0.7152, 0.0722])
            broad = gaussian_filter(luminance, 12)
            fine = gaussian_filter(luminance, 1)
            grain = (broad - broad.mean()) * 0.20 + (fine - broad) * 0.25
            rgb = np.asarray([169, 143, 110]) + grain[:, :, None] * np.asarray(
                [1, 0.85, 0.65]
            )
            color = Image.fromarray(np.clip(rgb, 0, 244).astype(np.uint8))
            n = np.asarray(maps["normal"][1], dtype=np.float32) / 127.5 - 1
            n[:, :, :2] *= 0.12
            n[:, :, 2] = np.sqrt(np.maximum(1 - (n[:, :, :2] ** 2).sum(2), 0))
            normal = Image.fromarray(
                np.clip(np.rint((n + 1) * 127.5), 0, 255).astype(np.uint8)
            )
            mr = np.asarray(maps["metallic_roughness"][1]).copy()
            mr[:, :, 1] = np.clip(
                145 + (mr[:, :, 1].astype(float) - 128) * 0.1, 135, 153
            ).astype(np.uint8)
            mr[:, :, 2] = 0
            replacements = {
                maps["basecolor"][0]: color,
                maps["normal"][0]: normal,
                maps["metallic_roughness"][0]: Image.fromarray(mr),
            }
            info["postprocess"] = write_glb(
                source, args.output / info["file"], replacements
            )
            info["sha256"] = digest(args.output / info["file"])
        catalog["revision"] = args.output.name
        catalog["material"] = (
            "Authored warm satin wood; CC0 source albedo tone-mapped, reduced normal strength and grain gloss variation"
        )
        catalog.pop("textures", None)
        (args.output / "manifest.json").write_text(json.dumps(catalog, indent=2) + "\n")
        return
    catalog = json.loads((OLD / "manifest.json").read_text())
    names = ["milk", "water"] if args.old_only else list(catalog["assets"])
    for name in names:
        source = OLD / name / "model.glb"
        info = catalog["assets"][name]
        if name in {"milk", "water"} and not args.old_only:
            source = next((RUN / name).rglob("model.glb"))
            task = json.loads((source.parent / "task.json").read_text())
            assert task["input"]["model_version"] == "v3.5-20260815"
            # Retexturing may repack UVs, but must keep the same physical surface.
            a = trimesh.load(
                OLD / name / "model.glb",
                force="mesh",
                process=False,
                skip_materials=True,
            )
            b = trimesh.load(source, force="mesh", process=False, skip_materials=True)
            assert np.allclose(a.bounds, b.bounds, atol=1e-6)
            from scipy.spatial import cKDTree

            assert (
                max(
                    cKDTree(a.vertices).query(b.vertices)[0].max(),
                    cKDTree(b.vertices).query(a.vertices)[0].max(),
                )
                < 1e-6
            )
            info["retexture"] = {
                "model": task["input"]["model_version"],
                "task_id": task["task_id"],
                "delight": task["input"].get("delight"),
                "credits_consumed": task["credits_consumed"],
                "source_sha256": digest(source),
                "surface_geometry_matches_p2": True,
            }
        print("Processing", name, flush=True)
        post = clean(
            name,
            source,
            args.output / name / "model.glb",
            restore_print_from=OLD / name / "model.glb"
            if name == "milk" and not args.old_only
            else None,
        )
        info["file"] = name + "/model.glb"
        info["sha256"] = post["output_sha256"]
        info["postprocess"] = post
        info["original_glb_bytes_preserved"] = False
        info["material_revision"] = args.output.name
        # Exact new texture hashes are checked with the existing GLB inspector.
        spec = importlib.util.spec_from_file_location(
            "d2_import", ROOT / "scripts/assets/import-d2-products.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        info["materials"] = mod.inspect(args.output / name / "model.glb")
        (args.output / name / "processing.json").write_text(
            json.dumps(post, indent=2) + "\n"
        )
    catalog["revision"] = args.output.name
    for name, info in catalog["assets"].items():
        if name not in names:
            info["file"] = "../products-p2-v1/" + info["file"]
        info["reference"]["file"] = "../products-p2-v1/" + info["reference"]["file"]
        info["reference"]["prompt"] = "../products-p2-v1/" + info["reference"]["prompt"]
    (args.output / "manifest.json").write_text(json.dumps(catalog, indent=2) + "\n")


if __name__ == "__main__":
    main()
