"""Import the frozen, reviewed real-replay appearance fit into an asset dev tree.

Inputs live in sources/station/real-replay-appearance, separate from releases.
The recipe pins every fitted GLB by digest; fitting outputs are source assets,
not a promise to reproduce the optimizer from a single reference photograph.
The rendered emitters are the fitted rig's horizontal faces only
(``ceiling_emitters`` in the recipe): the curtain closes every side.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sim_exam.paths import asset_path, asset_release, source_path  # noqa: E402


def horizontal_faces(data):
    """``data`` (GLB, one indexed primitive) keeping only its level triangles."""
    (size,) = struct.unpack_from("<I", data, 12)
    gltf = json.loads(data[20 : 20 + size])
    binary = bytearray(data[28 + size :])
    (primitive,) = [p for mesh in gltf["meshes"] for p in mesh["primitives"]]

    def accessor(index, code):
        """Accessor, its byte offset and its values in triples."""
        item = gltf["accessors"][index]
        view = gltf["bufferViews"][item["bufferView"]]
        start = view.get("byteOffset", 0) + item.get("byteOffset", 0)
        count = item["count"] * (3 if item["type"] == "VEC3" else 1)
        values = struct.unpack_from(f"<{count}{code}", binary, start)
        return item, start, [values[i : i + 3] for i in range(0, count, 3)]

    _, _, positions = accessor(primitive["attributes"]["POSITION"], "f")
    indices, start, triangles = accessor(primitive["indices"], "I")
    if indices["componentType"] != 5125:
        raise ValueError("Emitter indices must be uint32")
    kept = [
        t
        for t in triangles
        if max(positions[i][2] for i in t) - min(positions[i][2] for i in t) < 1e-6
    ]
    flat = [i for t in kept for i in t]
    struct.pack_into(f"<{len(flat)}I", binary, start, *flat)
    indices["count"] = len(flat)
    text = json.dumps(gltf, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    body = struct.pack("<II", len(text), 0x4E4F534A) + text
    body += struct.pack("<II", len(binary), 0x004E4942) + binary
    return struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body


def main():
    if asset_release() is not None:
        raise SystemExit("Use an asset development tree, never a published release")
    recipe = json.loads(
        Path(__file__).with_name("real-replay-calibration.json").read_text()
    )
    source = source_path(recipe["source_directory"])
    # Validate all inputs before writing any output.
    inputs = []
    for entry in recipe["files"]:
        target = asset_path(entry["path"])
        data = (source / entry["path"]).read_bytes()
        if (
            len(data) != entry["size"]
            or hashlib.sha256(data).hexdigest() != entry["sha256"]
        ):
            raise ValueError(f"Appearance input digest mismatch: {entry['path']}")
        inputs.append((target, data))
    profile = asset_path(recipe["profile_path"])
    manifest = profile.with_name("manifest.json")
    ceiling = recipe["ceiling_emitters"]
    emitters = next(d for t, d in inputs if t == asset_path(ceiling["source"]))
    outputs = [
        *inputs,
        (asset_path(ceiling["path"]), horizontal_faces(emitters)),
        (profile, (json.dumps(recipe["profile"], indent=2) + "\n").encode()),
        (manifest, (json.dumps(recipe, indent=2) + "\n").encode()),
    ]
    for path, data in outputs:
        # A development tree mirrors sources/releases with symlinks. Replace
        # the link itself; never follow it back into shared immutable inputs.
        if path.is_symlink():
            path.unlink()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    print(f"Imported {len(inputs)} fitted GLBs, ceiling emitters and profile")


if __name__ == "__main__":
    main()
