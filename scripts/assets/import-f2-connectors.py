"""Import the supplied RJ45 plug (IGES) and Netgear GS105 switch (STEP) for F2 L2.

Both CAD files are tessellated with ``scripts/assets/cad-to-json.cjs`` first.
Each asset becomes one Z-up textured mesh: CAD parts have no textures, so a
small palette image carries per-part colours and every vertex maps to its
part's swatch. Contact geometry is authored separately:

* plug: convex hulls of the IGES body and resting latch lever. The original
  flat cable inside the head is retained; its exposed length is
  simulated separately from the rear face. The clear body is a separate
  material so transmission can be applied to it alone;
* switch: housing box, rubber feet and a five-port jack block whose keyed
  cavities are the same procedural walls the physics uses.

    node scripts/assets/cad-to-json.cjs tasks/f2/RJ45_Ethernet_Plug.iges /tmp/plug.json 0.0002
    node scripts/assets/cad-to-json.cjs "<unzipped>/Netgear GS105 Enet Switch.STEP" /tmp/switch.json 0.0005
    .venv-sim/bin/python scripts/assets/import-f2-connectors.py --plug /tmp/plug.json --switch /tmp/switch.json
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
sys.path.insert(0, str(ROOT))
from sim_exam.tasks.t3 import geometry  # noqa: E402

PLUG_DEST = ASSETS / "tasks/f2/plug-flat-v4"
SWITCH_DEST = ASSETS / "tasks/f2/switch-v1"

# IGES plug frame: +z is the nose, +y the latch. Asset frame: nose -x, latch +z.
PLUG_TO_ASSET = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float)
# STEP switch frame: x width (port row), y thickness, z depth with ports at +z.
# Asset frame: X = port opening direction, Y = thickness, Z up when the switch
# stands on its x=94 mm side face.
SWITCH_TO_ASSET = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    data = json.loads(Path(path).read_text())
    meshes = []
    for m in data["meshes"]:
        v = np.asarray(m["position"], float).reshape(-1, 3)
        f = np.asarray(m["index_array"], np.int64).reshape(-1, 3)
        meshes.append((m["index"], m["name"], v, f, m.get("color")))
    return data["source"], meshes


def hull_part(vertices):
    vertices = np.unique(np.round(vertices, 7), axis=0)
    hull = ConvexHull(vertices)
    points = vertices[hull.vertices]
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    for face, equation in zip(faces, hull.equations):
        a, b, c = points[face]
        if np.dot(np.cross(b - a, c - a), equation[:3]) < 0:
            face[1], face[2] = face[2], face[1]
    return {"shape": "convex", "vertices": points.tolist(), "faces": faces.tolist()}


def part_uvs_by_color(parts):
    """Assign each part a swatch index by colour and return (parts, swatches)."""
    swatches = []
    out = []
    for v, f, rgb in parts:
        rgb = tuple(int(round(c * 255)) for c in rgb)
        if rgb not in swatches:
            swatches.append(rgb)
        out.append((v, f, swatches.index(rgb)))
    return out, swatches


def build_textured(parts, name, *, metallic=0.0, roughness=0.6):
    indexed, swatches = part_uvs_by_color(parts)
    width = len(swatches)
    image = Image.new("RGB", (width, 1))
    for i, rgb in enumerate(swatches):
        image.putpixel((i, 0), rgb)
    vertices, faces, uvs = [], [], []
    offset = 0
    for v, f, index in indexed:
        vertices.append(v)
        faces.append(f + offset)
        uvs.append(np.tile([[(index + 0.5) / width, 0.5]], (len(v), 1)))
        offset += len(v)
    material = trimesh.visual.material.PBRMaterial(
        name=name,
        baseColorTexture=image.resize((width * 8, 8), Image.NEAREST),
        metallicFactor=metallic,
        roughnessFactor=roughness,
        doubleSided=True,
    )
    mesh = trimesh.Trimesh(
        vertices=np.vstack(vertices), faces=np.vstack(faces), process=False
    )
    mesh.visual = trimesh.visual.texture.TextureVisuals(
        uv=np.vstack(uvs), material=material
    )
    return mesh, swatches


def convex_mesh(part):
    return np.asarray(part["vertices"]), np.asarray(part["faces"])


def import_plug(path):
    source, meshes = load(path)
    body = next(m for m in meshes if m[1] == "Body10")
    body_v = body[2]
    # Asset origin: centre of the 7.9 x 11.7 x 22.2 mm body box (latch excluded).
    latch_mask = body_v[:, 1] > 0.00335
    box = body_v[~latch_mask]
    centre = np.array(
        [
            0.0,
            (box[:, 1].min() + box[:, 1].max()) / 2,
            (box[:, 2].min() + box[:, 2].max()) / 2,
        ]
    )
    to_asset = lambda v: (v - centre) @ PLUG_TO_ASSET.T  # noqa: E731
    measured = {
        "body_width_m": float(np.ptp(box[:, 0])),
        "body_height_m": float(np.ptp(box[:, 1])),
        "body_length_m": float(np.ptp(box[:, 2])),
        "latch_width_m": float(np.ptp(body_v[latch_mask][:, 0])),
        "latch_rest_height_m": float(body_v[latch_mask][:, 1].max() - box[:, 1].max()),
    }
    cable = next(m for m in meshes if m[1] == "Kabel")
    cable_v = to_asset(cable[2])
    rear = float(to_asset(box)[:, 0].max())
    cable_centre = (cable_v.min(axis=0) + cable_v.max(axis=0)) / 2
    root = np.array([rear, *cable_centre[1:]])
    # Preserve the jacket embedded inside the transparent head. Everything
    # beyond the rear face belongs to the deformable ribbon, including the
    # original 42 mm exposed section; never export it as a rigid contact hull.
    jacket = trimesh.Trimesh(cable_v, cable[3], process=False).slice_plane(
        [rear, 0, 0], [-1, 0, 0]
    )
    clear_parts = [(to_asset(body_v), body[3], (0.985, 0.989, 0.995))]
    opaque_parts = [(jacket.vertices, jacket.faces, (49 / 255,) * 3)]
    metal_parts = []
    for index, name, v, f, color in meshes:
        if name in {"Body10", "Kabel"}:
            continue  # the jacket is split at the rear face above
        if name.startswith("Pins"):
            metal_parts.append((to_asset(v), f, (0.83, 0.64, 0.28)))
        else:
            opaque_parts.append((to_asset(v), f, tuple(color[:3])))
    clear_mesh, clear_swatches = build_textured(
        clear_parts, "rj45_clear", roughness=0.075
    )
    parts_mesh, part_swatches = build_textured(
        opaque_parts, "rj45_parts", roughness=0.34
    )
    metal_mesh, metal_swatches = build_textured(
        metal_parts, "rj45_gold_contacts", roughness=0.23, metallic=0.88
    )
    scene = trimesh.Scene()
    scene.add_geometry(
        metal_mesh, node_name="rj45_gold_contacts", geom_name="rj45_gold_contacts"
    )
    scene.add_geometry(clear_mesh, node_name="rj45_clear", geom_name="rj45_clear")
    scene.add_geometry(parts_mesh, node_name="rj45_parts", geom_name="rj45_parts")
    PLUG_DEST.mkdir(parents=True, exist_ok=True)
    visual = PLUG_DEST / "visual.glb"
    visual.write_bytes(scene.export(file_type="glb"))
    reloaded = trimesh.load(visual, force="scene", process=False)
    names = {reloaded.geometry[g].visual.material.name for g in reloaded.geometry}
    if names != {"rj45_clear", "rj45_parts", "rj45_gold_contacts"}:
        raise ValueError(f"Unexpected exported materials: {names}")

    collision = {
        "parts": [hull_part(to_asset(box)), hull_part(to_asset(body_v[latch_mask]))],
        "roles": ["body", "latch_rest_lever"],
    }
    (PLUG_DEST / "collision.json").write_text(json.dumps(collision) + "\n")
    combined = trimesh.util.concatenate([clear_mesh, parts_mesh, metal_mesh])
    manifest = {
        "revision": "f2-plug-flat-v4",
        "source": "user attachments in tasks/f2",
        "source_filename": source,
        "source_sha256": digest(ASSETS / "tasks/f2/RJ45_Ethernet_Plug.iges"),
        "license": "not provided with the attachments; no license inferred",
        "script": "scripts/assets/import-f2-connectors.py",
        "visual": {
            "file": "visual.glb",
            "sha256": digest(visual),
            "triangles": len(combined.faces),
            "materials": {
                "rj45_clear": clear_swatches,
                "rj45_parts": part_swatches,
                "rj45_gold_contacts": metal_swatches,
            },
        },
        "collision": {
            "file": "collision.json",
            "sha256": digest(PLUG_DEST / "collision.json"),
            "roles": collision["roles"],
        },
        "measured_m": measured,
        "cable": {
            "source_part": "Kabel",
            "cross_section": "stadium",
            "width_m": float(np.ptp(cable_v[:, 1])),
            "thickness_m": float(np.ptp(cable_v[:, 2])),
            "root_local_m": root.tolist(),
            "color_srgb": [49, 49, 49],
            "material_directory": "tasks/f2/cable-pvc-v1",
            "flexible_length_m": 0.5,
            "rigid_exposed_length_m": 0.0,
        },
        "frame": "origin at the body box centre; nose toward -X, latch toward +Z, cable toward +X",
        "bounds_m": combined.bounds.tolist(),
        "size_m": combined.extents.tolist(),
    }
    (PLUG_DEST / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        "plug",
        json.dumps(
            {
                "measured": measured,
                "size": manifest["size_m"],
                "cable": manifest["cable"],
            }
        ),
    )


def import_switch(path):
    source, meshes = load(path)
    housing = next(m for m in meshes if m[1] == "HOUSING")[2]
    centre = (housing.min(axis=0) + housing.max(axis=0)) / 2
    to_asset = lambda v: (v - centre) @ SWITCH_TO_ASSET.T  # noqa: E731
    exclude_names = {"Plug CONNECTOR", "Enet Switch Power Cord"}
    parts = []
    for index, name, v, f, color in meshes:
        if name in exclude_names or v[:, 0].min() < -0.001 or v[:, 2].min() < -0.102:
            continue  # power adapter, cord and its connector
        if index == 8:
            continue  # simplified CAD jack block; replaced by the keyed block below
        if name == "HOUSING":
            rgb = (0.36, 0.40, 0.46)
        elif name == "COVER":
            rgb = (0.30, 0.33, 0.38)
        elif name.startswith("RUBBER") or name.startswith("HOLE"):
            rgb = (0.08, 0.08, 0.09)
        elif "Washer" in name or "M3" in name:
            rgb = (0.75, 0.75, 0.77)
        else:
            rgb = (0.12, 0.13, 0.15)
        parts.append((to_asset(v), f, rgb))
    for part in geometry.switch_jack_parts():
        v, f = convex_mesh(part) if part["shape"] == "convex" else box_mesh(part)
        parts.append((v, f, (0.06, 0.06, 0.07)))
    mesh, swatches = build_textured(parts, "gs105_switch", metallic=0.2, roughness=0.55)
    SWITCH_DEST.mkdir(parents=True, exist_ok=True)
    visual = SWITCH_DEST / "visual.glb"
    visual.write_bytes(mesh.export(file_type="glb"))
    manifest = {
        "revision": "f2-switch-v1",
        "source": "user attachment in tasks/f2 (netgear-gs105-enet-switch.snapshot.2.zip)",
        "source_sha256": digest(
            ASSETS / "tasks/f2/netgear-gs105-enet-switch.snapshot.2.zip"
        ),
        "license": "not provided with the attachment; no license inferred",
        "script": "scripts/assets/import-f2-connectors.py",
        "visual": {
            "file": "visual.glb",
            "sha256": digest(visual),
            "triangles": len(mesh.faces),
            "swatches": swatches,
        },
        "housing_size_m": np.ptp(housing, axis=0).tolist(),
        "frame": "origin at the housing box centre; +X out of the RJ45 ports, +Y across the thickness, +Z up when standing on the x=94 mm side",
        "excluded_parts": sorted(exclude_names)
        + ["power adapter meshes", "CAD jack block (index 8)"],
        "jack": geometry.SWITCH_JACK,
        "bounds_m": mesh.bounds.tolist(),
        "size_m": mesh.extents.tolist(),
    }
    (SWITCH_DEST / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        "switch",
        json.dumps(
            {
                "housing": manifest["housing_size_m"],
                "size": manifest["size_m"],
                "triangles": len(mesh.faces),
            }
        ),
    )


def box_mesh(part):
    mesh = trimesh.creation.box(extents=part["size"])
    mesh.apply_translation(part.get("position", [0, 0, 0]))
    return mesh.vertices, mesh.faces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plug", type=Path, required=True)
    parser.add_argument("--switch", type=Path)
    args = parser.parse_args()
    import_plug(args.plug)
    if args.switch:
        import_switch(args.switch)


if __name__ == "__main__":
    main()
