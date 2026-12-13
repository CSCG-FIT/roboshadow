"""Rewrite the R7 lid's materials: a clear, nearly neutral shell and an opaque rim.

  python scripts/assets/prepare-r7-lid-visual.py

Run against an assets dev tree. Reads the accepted fit (pinned by digest in
r7-lid-visual.json) and changes only material JSON and triangle grouping: the
shell's base colour (which tints the light at every surface it crosses) and its
dielectric extensions, and a separate opaque material for the open rim's end
faces. Without it, light entering the 1.3 mm end face is guided inside the wall
until the path-depth limit and the rim renders as a black outline. The
binary of the source is kept as a prefix; new index buffers are appended. The
extensions are embedded per material, and R scenes read them from the GLB.
"""

from __future__ import annotations

import copy
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sim_exam.paths import asset_path, asset_release  # noqa: E402

RECIPE = Path(__file__).with_name("r7-lid-visual.json")
_DTYPES = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_glb(data):
    magic, version, length = struct.unpack_from("<4sII", data)
    if magic != b"glTF" or version != 2 or length != len(data):
        raise ValueError("Expected a complete GLB 2 asset")
    (size,) = struct.unpack_from("<I", data, 12)
    document = json.loads(data[20 : 20 + size])
    (binary_size,) = struct.unpack_from("<I", data, 20 + size)
    binary = data[28 + size : 28 + size + binary_size]
    return document, binary[: document["buffers"][0]["byteLength"]]


def write_glb(document, binary):
    raw = json.dumps(document, separators=(",", ":"), allow_nan=False).encode()
    raw += b" " * (-len(raw) % 4)
    binary = bytes(binary) + b"\0" * (-len(binary) % 4)
    return (
        struct.pack("<4sII", b"glTF", 2, 28 + len(raw) + len(binary))
        + struct.pack("<II", len(raw), 0x4E4F534A)
        + raw
        + struct.pack("<II", len(binary), 0x004E4942)
        + binary
    )


def accessor(document, binary, index):
    item = document["accessors"][index]
    view = document["bufferViews"][item["bufferView"]]
    dtype = np.dtype(_DTYPES[item["componentType"]])
    width = _WIDTHS[item["type"]]
    return np.ndarray(
        (item["count"], width),
        dtype=dtype,
        buffer=binary,
        offset=view.get("byteOffset", 0) + item.get("byteOffset", 0),
        strides=(view.get("byteStride", dtype.itemsize * width), dtype.itemsize),
    ).copy()


def triangles(document, binary):
    """Sorted triangle positions, independent of material grouping."""
    result = []
    for mesh in document["meshes"]:
        for primitive in mesh["primitives"]:
            vertices = accessor(document, binary, primitive["attributes"]["POSITION"])
            faces = accessor(document, binary, primitive["indices"]).reshape(-1, 3)
            result.append(vertices[faces].reshape(-1, 9))
    result = np.concatenate(result)
    return result[np.lexsort(result.T[::-1])]


def main():
    if asset_release() is not None:
        raise SystemExit("Use an asset development tree, never a published release")
    recipe = json.loads(RECIPE.read_text())
    source = recipe["source"]
    data = asset_path(source["path"]).read_bytes()
    if digest(data) != source["sha256"]:
        raise ValueError(f"{source['path']}: digest differs from the recipe")
    document, binary = read_glb(data)
    if any(
        "matrix" in n or "rotation" in n or "translation" in n or "scale" in n
        for n in document["nodes"]
    ):
        raise ValueError("Lid nodes must not carry transforms")
    before = triangles(document, binary)
    output = bytearray(binary)
    shell, rim = recipe["shell"], recipe["rim"]
    names = [m["name"] for m in document["materials"]]
    if sorted(shell["materials"]) != sorted(names):
        raise ValueError(f"Unexpected lid materials {names}")
    for material in document["materials"]:
        pbr = material["pbrMetallicRoughness"]
        pbr.pop("baseColorTexture", None)
        pbr["baseColorFactor"] = [*shell["base_color_linear"], 1.0]
        material["extensions"] = copy.deepcopy(shell["extensions"])
    document["extensionsUsed"] = sorted(shell["extensions"])
    rim_index = len(document["materials"])
    document["materials"].append(
        {
            "name": rim["material"],
            "pbrMetallicRoughness": {
                "baseColorFactor": [*rim["base_color_linear"], 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": rim["roughness"],
            },
            "alphaMode": "OPAQUE",
            "doubleSided": False,
        }
    )
    rim_faces = 0
    for mesh in document["meshes"]:
        primitives = []
        for primitive in mesh["primitives"]:
            vertices = accessor(document, binary, primitive["attributes"]["POSITION"])
            faces = accessor(document, binary, primitive["indices"]).reshape(-1, 3)
            corners = vertices[faces]
            normal = np.cross(
                corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
            )
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-20)
            selected = (corners[:, :, 2].mean(axis=1) >= rim["min_z_m"]) & (
                abs(normal[:, 2]) >= rim["min_normal_z"]
            )
            rim_faces += int(selected.sum())
            for mask, material in (
                (~selected, primitive["material"]),
                (selected, rim_index),
            ):
                if not mask.any():
                    continue
                part = copy.deepcopy(primitive)
                part["material"] = material
                indices = np.asarray(faces[mask], dtype="<u4").ravel()
                output.extend(b"\0" * (-len(output) % 4))
                document["bufferViews"].append(
                    {
                        "buffer": 0,
                        "byteOffset": len(output),
                        "byteLength": indices.nbytes,
                        "target": 34963,
                    }
                )
                output.extend(indices.tobytes())
                part["indices"] = len(document["accessors"])
                document["accessors"].append(
                    {
                        "bufferView": len(document["bufferViews"]) - 1,
                        "componentType": 5125,
                        "count": len(indices),
                        "type": "SCALAR",
                    }
                )
                primitives.append(part)
        mesh["primitives"] = primitives
    if not rim_faces:
        raise ValueError("No rim end faces selected")
    document["buffers"][0]["byteLength"] = len(output)
    if not np.array_equal(triangles(document, bytes(output)), before):
        raise ValueError("Material grouping changed the lid's triangles")
    blob = write_glb(document, output)
    target = asset_path(recipe["output"])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(blob)
    manifest = {
        "schema": recipe["schema"],
        "generator": "scripts/assets/prepare-r7-lid-visual.py",
        "generator_sha256": digest(Path(__file__).read_bytes()),
        "recipe_sha256": digest(RECIPE.read_bytes()),
        "source": source,
        "reference": recipe["reference"],
        "scope": recipe["scope"],
        "physics": "Unchanged collision, mass, inertia and poses; same triangles as the source",
        "visual_mesh": target.name,
        "sha256": digest(blob),
        "rim_faces": rim_faces,
        "material_extensions_by_name": {
            name: shell["extensions"] for name in shell["materials"]
        },
    }
    target.with_name("manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"R7 lid: {rim_faces} rim faces in {rim['material']}; {len(before)} triangles unchanged"
    )


if __name__ == "__main__":
    main()
