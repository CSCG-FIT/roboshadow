"""Import the user-supplied CC-BY chess set, retaining independent textured pieces.

The supplied board atlas has all starting pieces painted onto it. Board maps
therefore reuse a clean wood patch and draw only the task's grid, so moving a
physical piece cannot leave an immovable duplicate printed below it.
"""

import argparse
import copy
import hashlib
import json
import shutil
import struct
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
DEST = ASSETS / "tasks/a3/chinese_chess"
ROTATION = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=float)
KINDS = {
    "pawn": "Soldier",
    "cannon": "Cannon",
    "rook": "Chariot",
    "horse": "Horse",
    "elephant": "Elephant",
    "advisor": "Advisor",
    "king": "General",
}


def normalized_mesh(original):
    mesh = original.copy()
    mesh.vertices = np.asarray(mesh.vertices) @ ROTATION.T
    mesh.vertices -= mesh.bounds.mean(axis=0)
    mesh.vertices /= mesh.extents
    return mesh


def crop_material(mesh):
    """Keep original texels and UV correspondence, including all PBR maps."""
    material = copy.deepcopy(mesh.visual.material)
    w, h = material.baseColorTexture.size
    lo, hi = mesh.visual.uv.min(axis=0), mesh.visual.uv.max(axis=0)
    x0 = max(0, int(np.floor(lo[0] * w)) - 3)
    x1 = min(w, int(np.ceil(hi[0] * w)) + 3)
    y0 = max(0, int(np.floor((1 - hi[1]) * h)) - 3)
    y1 = min(h, int(np.ceil((1 - lo[1]) * h)) + 3)
    for name in ("baseColorTexture", "normalTexture", "metallicRoughnessTexture"):
        image = getattr(material, name, None)
        if image is not None:
            setattr(material, name, image.crop((x0, y0, x1, y1)))
    uv = mesh.visual.uv.copy()
    uv[:, 0] = (uv[:, 0] * w - x0) / (x1 - x0)
    uv[:, 1] = 1 - ((1 - uv[:, 1]) * h - y0) / (y1 - y0)
    mesh.visual = trimesh.visual.texture.TextureVisuals(uv=uv, material=material)
    return [x0, y0, x1, y1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--missing-only",
        action="store_true",
        help="Restore missing piece meshes without replacing the board or provenance",
    )
    args = parser.parse_args()
    if (ASSETS / "RELEASE").exists():
        raise ValueError("Use assets dev; published releases are read-only")
    data = args.source.read_bytes()
    length, _ = struct.unpack_from("<II", data, 12)
    document = json.loads(data[20 : 20 + length])
    source = trimesh.load(args.source, force="scene")
    DEST.mkdir(parents=True, exist_ok=True)
    if args.missing_only:
        manifest = json.loads((DEST / "manifest.json").read_text())
        if hashlib.sha256(data).hexdigest() != manifest["source_sha256"]:
            raise ValueError("Chess source checksum mismatch")
    else:
        shutil.copyfile(args.source, DEST / "source.glb")
    entries = {}
    for side in ("red", "black"):
        for kind, name in KINDS.items():
            suffix = (
                ""
                if side == "red"
                else "_2"
                if kind == "king"
                else "_6"
                if kind == "pawn"
                else "_3"
            )
            geometry = f"{name}{suffix}_chinese_chess_0"
            filename = f"{side}-{kind}.glb"
            if args.missing_only and (DEST / filename).is_file():
                continue
            mesh = normalized_mesh(source.geometry[geometry])
            crop = crop_material(mesh)
            mesh.export(DEST / filename)
            entries[f"{side}-{kind}"] = {
                "source_geometry": geometry,
                "texture_crop_xyxy": crop,
                "file": filename,
            }
    if args.missing_only:
        print(f"Restored {len(entries)} missing source piece types to {DEST}")
        return
    manifest = {
        "source_sha256": hashlib.sha256(data).hexdigest(),
        **document["asset"]["extras"],
        "pieces": entries,
        "transformation": "Y-up to Z-up; recentered and normalized bounding box; exact source texels cropped with remapped UVs",
        "physics": "Existing analytic contacts, masses, dimensions, and task positions retained",
    }
    (DEST / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    (DEST / "LICENSE.md").write_text(
        "# Chinese Chess\n\nBy chung_the_artist. User-supplied source, licensed CC BY 4.0.\n\n"
        "Source: https://sketchfab.com/3d-models/chinese-chess-7ad0f4f0ebbc455d9e9f829c956dda80\n\n"
        "License: https://creativecommons.org/licenses/by/4.0/\n\n"
        "Changes: extracted independent pieces, normalized dimensions, cropped PBR atlases without repainting pieces. "
        "Board uses original box geometry and a clean wood patch with a task-sized grid, removing the baked starting pieces.\n"
    )
    print(
        f"Imported {len(entries)} piece types to {DEST}; run prepare-full-chess-board.py next"
    )


if __name__ == "__main__":
    main()
