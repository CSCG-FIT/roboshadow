"""Resize R8's Hanoi rings and pegs to the measured real ones.

  python scripts/assets/prepare-r8-hanoi-measured.py

Run against an assets dev tree (``assets dev --writable tasks/r8``) of the
published R8 base assets with their finite finger pads (``apply_finger_pads``),
after the fitted appearance (``import-real-replay-calibration.py``); the recipe
``r8-hanoi-measured.json`` pins every input by digest. The delivered rings
are hexagonal prisms with a hexagonal hole and 0.4 mm chamfers, six convex
walls each; the pegs are a base disc and a shaft. This rewrites, in place:

``scene.json``, ``scene-finite-pads.json``
    Each ring's walls moved onto the measured width across flats, wall and
    height (inner and outer faces move along their own normals, the top
    rises; chamfers, faces and contact laws stay), the peg shaft cut to the
    measured height, then size, bounds, mass, centre of mass and inertia
    from the new solids at the delivered density. Rings resting on rings
    keep their recorded gaps: each ring rises by the height change of the
    rings below it in its column.
``teleop.npz``
    The same re-seating in every frame of the reference trajectory
    (comparison data); the recorded commands are unchanged.
``<object>.obj``, ``<object>-appearance.glb``, ``tasks/r8/appearance-calibrated/<object>.glb``
    The same vertex map on the visuals: triangles, normals, UVs, materials
    and textures stay, so the fitted paint stretches with the walls.
``appearance-manifest.json``
    The new visual and physics digests.
``measured-geometry.json``
    Recipe, inputs, outputs and the before/after dimensions.
"""

from __future__ import annotations

import hashlib
import io
import json
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sim_exam.paths import asset_path, asset_release  # noqa: E402

RECIPE = Path(__file__).with_name("r8-hanoi-measured.json")
RECORDS = ("scene.json", "scene-finite-pads.json")
# The delivered hexagons have corners at 0, 60, ... degrees, flats between.
FLATS = np.array([[np.cos(a), np.sin(a)] for a in np.deg2rad(30 + 60 * np.arange(6))])
LEVEL_TOLERANCE_M = 2e-6


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _levels(values, count, what):
    """The ``count`` distinct levels of ``values`` (each within tolerance)."""
    levels = []
    for value in np.sort(values):
        if not levels or value - levels[-1][-1] > LEVEL_TOLERANCE_M:
            levels.append([value])
        else:
            levels[-1].append(value)
    if len(levels) != count:
        raise ValueError(f"{what}: expected {count} levels, found {len(levels)}")
    return np.array([np.mean(level) for level in levels])


def _snap(values, levels, what):
    error = np.abs(values[:, None] - levels[None, :]).min(axis=1)
    if error.max() > LEVEL_TOLERANCE_M:
        raise ValueError(f"{what}: a vertex lies off the delivered profile")


class RingMap:
    """Vertex map of one delivered hexagonal ring onto its measured size."""

    def __init__(self, name, vertices, spec):
        self.name = name
        flat = (vertices[:, :2] @ FLATS.T).max(axis=1)
        self.radii = _levels(flat, 4, f"{name} width")
        self.heights = _levels(vertices[:, 2], 4, f"{name} height")
        low, chamfer, upper, height = self.heights
        if abs(low) > LEVEL_TOLERANCE_M or abs(chamfer - (height - upper)) > 1e-6:
            raise ValueError(f"{name}: expected symmetric end chamfers from z = 0")
        inner, outer = self.radii[0], self.radii[3]
        self.before = {
            "across_flats_m": 2 * outer,
            "wall_m": outer - inner,
            "height_m": height,
            "chamfer_m": chamfer,
        }
        new_outer = spec["across_flats_m"] / 2
        new_inner = new_outer - spec["wall_m"]
        if new_inner + (self.radii[1] - inner) >= new_outer - (outer - self.radii[2]):
            raise ValueError(f"{name}: measured wall leaves no room for its chamfers")
        if spec["height_m"] <= 2 * chamfer:
            raise ValueError(f"{name}: measured height leaves no room for chamfers")
        self.inner_shift = new_inner - inner
        self.outer_shift = new_outer - outer
        self.split = (self.radii[1] + self.radii[2]) / 2
        self.middle = height / 2
        self.lift = spec["height_m"] - height

    def __call__(self, points):
        points = np.asarray(points, float)
        flat = (points[:, :2] @ FLATS.T).max(axis=1)
        _snap(flat, self.radii, self.name)
        _snap(points[:, 2], self.heights, self.name)
        shift = np.where(flat < self.split, self.inner_shift, self.outer_shift)
        result = points.copy()
        result[:, :2] *= ((flat + shift) / flat)[:, None]
        result[:, 2] += np.where(points[:, 2] > self.middle, self.lift, 0.0)
        return result


class PegMap:
    """Vertex map of one delivered peg onto its measured height."""

    def __init__(self, name, parts, height):
        if len(parts) != 2 or any(p["shape"] != "cylinder" for p in parts):
            raise ValueError(f"{name}: expected the delivered base and shaft")
        slender = [p["size"][2] / p["size"][0] for p in parts]
        self.shaft = int(np.argmax(slender))
        shaft, base = parts[self.shaft], parts[1 - self.shaft]
        self.bottom = shaft["position"][2] - shaft["size"][2] / 2
        self.top = shaft["position"][2] + shaft["size"][2] / 2
        if (
            abs(self.bottom - base["size"][2]) > 1e-6
            or abs(2 * base["position"][2] - base["size"][2]) > 1e-9
        ):
            raise ValueError(f"{name}: shaft must stand on the base disc")
        self.name = name
        self.height = height
        self.lift = height - self.top
        self.before = {
            "height_m": self.top,
            "base_diameter_m": base["size"][0],
            "base_height_m": base["size"][2],
            "shaft_diameter_m": shaft["size"][0],
        }

    def parts(self, parts):
        result = json.loads(json.dumps(parts))
        shaft = result[self.shaft]
        shaft["size"][2] = self.height - self.bottom
        shaft["position"][2] = self.bottom + shaft["size"][2] / 2
        return result

    def __call__(self, points):
        points = np.asarray(points, float)
        _snap(points[:, 2], np.array([0.0, self.bottom, self.top]), self.name)
        result = points.copy()
        result[:, 2] += np.where(points[:, 2] > self.bottom + 1e-5, self.lift, 0.0)
        return result


def _ring_mass(parts):
    meshes = []
    for part in parts:
        mesh = trimesh.Trimesh(
            np.asarray(part["vertices"]), np.asarray(part["faces"]), process=False
        )
        hull = mesh.convex_hull
        if (
            not mesh.is_volume
            or len(hull.vertices) != len(mesh.vertices)
            or abs(hull.volume - mesh.volume) > 1e-6 * mesh.volume
        ):
            raise ValueError("A ring wall is no longer its own convex hull")
        meshes.append(mesh)
    solid = trimesh.util.concatenate(meshes)
    return solid.volume, solid.center_mass, solid.moment_inertia


def _peg_mass(parts):
    volume, moment, inertia = 0.0, 0.0, []
    for part in parts:
        radius, length = part["size"][0] / 2, part["size"][2]
        piece = np.pi * radius**2 * length
        volume += piece
        moment += piece * part["position"][2]
        inertia.append((piece, radius, length, part["position"][2]))
    centre = moment / volume
    tensor = np.zeros((3, 3))
    for mass, radius, length, z in inertia:
        across = mass * (3 * radius**2 + length**2) / 12 + mass * (z - centre) ** 2
        tensor += np.diag([across, across, mass * radius**2 / 2])
    return volume, np.array([0.0, 0.0, centre]), tensor


def _mass(kind, parts):
    """Volume, centre of mass and inertia (at unit density) of the solid."""
    return (_ring_mass if kind == "ring" else _peg_mass)(parts)


def _check_mass(item, kind):
    """Delivered mass properties are uniform-density solids of the collision."""
    volume, centre, inertia = _mass(kind, item["collision"])
    density = item["mass"] / volume
    if not (
        np.allclose(centre, item["center_of_mass"], rtol=0, atol=1e-7)
        and np.allclose(
            density * inertia,
            item["inertia"],
            rtol=1e-4,
            atol=1e-5 * np.abs(item["inertia"]).max(),
        )
    ):
        raise ValueError(f"{item['id']}: delivered inertia is not its solid's")
    return density


def _reseat(positions, rings, changes, radius):
    """Ring origins raised by the height change of the rings below them."""
    result = np.array(positions, float)
    for k in rings:
        for j in rings:
            if j == k:
                continue
            below = (
                np.linalg.norm(positions[..., j, :2] - positions[..., k, :2], axis=-1)
                < radius
            ) & (positions[..., j, 2] < positions[..., k, 2])
            result[..., k, 2] += np.where(below, changes[j], 0.0)
    return result


def _glb(data, maps):
    """``data`` with every POSITION accessor of each mesh mapped in place."""
    magic, version, length = struct.unpack_from("<4sII", data)
    if magic != b"glTF" or version != 2 or length != len(data):
        raise ValueError("Expected a complete GLB 2 asset")
    (size,) = struct.unpack_from("<I", data, 12)
    document = json.loads(data[20 : 20 + size])
    (binary_size,) = struct.unpack_from("<I", data, 20 + size)
    binary = bytearray(data[28 + size : 28 + size + binary_size])
    if any(set(node) - {"name", "mesh"} for node in document["nodes"]):
        raise ValueError("Visual nodes must not carry transforms")
    for mesh in document["meshes"]:
        for primitive in mesh["primitives"]:
            item = document["accessors"][primitive["attributes"]["POSITION"]]
            view = document["bufferViews"][item["bufferView"]]
            if item["componentType"] != 5126 or item["type"] != "VEC3":
                raise ValueError("Expected float VEC3 positions")
            offset = view.get("byteOffset", 0) + item.get("byteOffset", 0)
            stride = view.get("byteStride", 12)
            points = np.ndarray(
                (item["count"], 3),
                dtype="<f4",
                buffer=binary,
                offset=offset,
                strides=(stride, 4),
            )
            mapped = maps(points.astype(float)).astype("<f4")
            points[:] = mapped
            item["min"] = [float(v) for v in mapped.min(axis=0)]
            item["max"] = [float(v) for v in mapped.max(axis=0)]
    raw = json.dumps(document, separators=(",", ":"), allow_nan=False).encode()
    raw += b" " * (-len(raw) % 4)
    return (
        struct.pack("<4sII", b"glTF", 2, 28 + len(raw) + len(binary))
        + struct.pack("<II", len(raw), 0x4E4F534A)
        + raw
        + struct.pack("<II", len(binary), 0x004E4942)
        + bytes(binary)
    )


def _binary(data):
    """The binary chunk of GLB ``data``."""
    (size,) = struct.unpack_from("<I", data, 12)
    return data[28 + size :]


def _obj(text, maps):
    lines = text.splitlines()
    rows = [i for i, line in enumerate(lines) if line.startswith("v ")]
    points = np.array([[float(v) for v in lines[i].split()[1:4]] for i in rows])
    for i, point in zip(rows, maps(points)):
        lines[i] = "v " + " ".join(f"{v:.8f}" for v in point)
    return "\n".join(lines) + "\n"


def _npz(data, name, array):
    """``data`` (an .npz) with member ``name`` replaced, the others kept."""
    output = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(data)) as source,
        zipfile.ZipFile(output, "w") as target,
    ):
        for info in source.infolist():
            content = source.read(info)
            if info.filename == name:
                buffer = io.BytesIO()
                np.lib.format.write_array(buffer, array, allow_pickle=False)
                content = buffer.getvalue()
            target.writestr(info, content)
    return output.getvalue()


def main():
    if asset_release() is not None:
        raise SystemExit("Use an asset development tree, never a published release")
    recipe = json.loads(RECIPE.read_text())
    folder, appearance = recipe["directory"], recipe["appearance_directory"]
    rings, pegs = recipe["rings"], recipe["pegs"]
    names = [*pegs["ids"], *rings]
    paths = [
        *(f"{folder}/{record}" for record in RECORDS),
        f"{folder}/teleop.npz",
        f"{folder}/appearance-manifest.json",
        *(f"{folder}/{name}.obj" for name in names),
        *(f"{folder}/{name}-appearance.glb" for name in names),
        *(f"{appearance}/{name}.glb" for name in names),
    ]
    inputs = {path: asset_path(path).read_bytes() for path in paths}
    pinned = {path: digest(data) for path, data in inputs.items()}
    if pinned != recipe["inputs"]:
        changed = sorted(set(pinned.items()) ^ set(recipe["inputs"].items()))
        raise ValueError(f"Inputs differ from the recipe: {changed}")

    records = {r: json.loads(inputs[f"{folder}/{r}"]) for r in RECORDS}
    objects = {item["id"]: item for item in records[RECORDS[0]]["objects"]}
    if any(records[r]["objects"] != records[RECORDS[0]]["objects"] for r in RECORDS):
        raise ValueError("The two scene records disagree on the objects")
    maps, kinds = {}, {}
    for name in rings:
        vertices = np.concatenate(
            [np.asarray(p["vertices"]) for p in objects[name]["collision"]]
        )
        maps[name], kinds[name] = RingMap(name, vertices, rings[name]), "ring"
    for name in pegs["ids"]:
        maps[name] = PegMap(name, objects[name]["collision"], pegs["height_m"])
        kinds[name] = "peg"

    summary, updated = {}, {}
    for name, item in objects.items():
        if name not in maps:
            continue
        density = _check_mass(item, kinds[name])
        new = json.loads(json.dumps(item))
        if kinds[name] == "ring":
            for part in new["collision"]:
                part["vertices"] = maps[name](part["vertices"]).tolist()
            corners = np.concatenate([p["vertices"] for p in new["collision"]])
            bounds = np.array([corners.min(axis=0), corners.max(axis=0)])
        else:
            new["collision"] = maps[name].parts(new["collision"])
            radius = max(p["size"][0] for p in new["collision"]) / 2
            bounds = np.array(
                [[-radius, -radius, 0.0], [radius, radius, maps[name].height]]
            )
        volume, centre, inertia = _mass(kinds[name], new["collision"])
        bounds = np.round(bounds, 7)
        new.update(
            mass=float(density * volume),
            center_of_mass=[float(v) for v in centre],
            inertia=np.round(density * inertia, 12).tolist(),
            size=[float(v) for v in bounds[1] - bounds[0]],
            bounds=bounds.tolist(),
        )
        updated[name] = new
        summary[name] = {
            "before": {**maps[name].before, "mass_kg": item["mass"]},
            "after": {
                **(
                    {**rings[name], "chamfer_m": maps[name].before["chamfer_m"]}
                    if kinds[name] == "ring"
                    else {**maps[name].before, "height_m": pegs["height_m"]}
                ),
                "mass_kg": new["mass"],
            },
            "density_kg_m3": density,
        }
    tower = maps[pegs["ids"][0]].bottom + sum(r["height_m"] for r in rings.values())
    if tower >= pegs["height_m"]:
        raise ValueError("The measured tower would not fit on a measured peg")

    order = list(objects)
    ring_index = [order.index(name) for name in rings]
    changes = {
        order.index(name): rings[name]["height_m"] - maps[name].before["height_m"]
        for name in rings
    }
    initial = np.array([objects[name]["position"] for name in order])
    seated = _reseat(initial, ring_index, changes, recipe["column_radius_m"])
    lifts = {}
    outputs = {}
    for record in RECORDS:
        data = records[record]
        for index, item in enumerate(data["objects"]):
            if item["id"] in updated:
                item.update(json.loads(json.dumps(updated[item["id"]])))
            item["position"] = [float(v) for v in seated[index]]
        text = json.dumps(data, ensure_ascii=False, indent=2)
        if inputs[f"{folder}/{record}"].endswith(b"\n"):
            text += "\n"
        outputs[f"{folder}/{record}"] = text.encode()
    lifts["initial_m"] = {
        order[i]: float(seated[i, 2] - initial[i, 2]) for i in ring_index
    }

    with np.load(io.BytesIO(inputs[f"{folder}/teleop.npz"])) as teleop:
        bodies = [str(b) for b in teleop["reference_bodies"]]
        poses = np.array(teleop["reference_poses"])
    reference_rings = [bodies.index(name) for name in rings]
    reference_changes = {
        bodies.index(order[i]): change for i, change in changes.items()
    }
    reseated = poses.copy()
    reseated[..., :3] = _reseat(
        poses[..., :3], reference_rings, reference_changes, recipe["column_radius_m"]
    )
    lifts["final_m"] = {
        bodies[k]: float(reseated[-1, k, 2] - poses[-1, k, 2]) for k in reference_rings
    }
    outputs[f"{folder}/teleop.npz"] = _npz(
        inputs[f"{folder}/teleop.npz"], "reference_poses.npy", reseated
    )

    for name in names:
        outputs[f"{folder}/{name}.obj"] = _obj(
            inputs[f"{folder}/{name}.obj"].decode(), maps[name]
        ).encode()
        for path in (f"{folder}/{name}-appearance.glb", f"{appearance}/{name}.glb"):
            outputs[path] = _glb(inputs[path], maps[name])
        # The fitted visual is its source GLB's buffer plus the fitted maps.
        source = _binary(outputs[f"{folder}/{name}-appearance.glb"])
        if not _binary(outputs[f"{appearance}/{name}.glb"]).startswith(source):
            raise ValueError(f"{name}: fitted visual no longer extends its source")

    manifest = json.loads(inputs[f"{folder}/appearance-manifest.json"])
    for name in names:
        manifest["objects"][name]["sha256"] = digest(
            outputs[f"{folder}/{name}-appearance.glb"]
        )
    manifest["input_physics_sha256"] = {
        key: digest(outputs[f"{folder}/{key}"])
        for key in manifest["input_physics_sha256"]
    }
    manifest["measured_geometry"] = "measured-geometry.json"
    outputs[f"{folder}/appearance-manifest.json"] = (
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    ).encode()

    record = {
        "schema": recipe["schema"],
        "generator": "scripts/assets/prepare-r8-hanoi-measured.py",
        "generator_sha256": digest(Path(__file__).read_bytes()),
        "recipe_sha256": digest(RECIPE.read_bytes()),
        "reference": recipe["reference"],
        "scope": recipe["scope"],
        "inputs": pinned,
        "outputs": {path: digest(data) for path, data in sorted(outputs.items())},
        "objects": summary,
        "ring_lift_m": lifts,
    }
    outputs[f"{folder}/measured-geometry.json"] = (
        json.dumps(record, indent=2) + "\n"
    ).encode()
    for relative, data in outputs.items():
        path = asset_path(relative)
        # The dev tree mirrors the release with symlinks: replace the link,
        # never write through it.
        if path.is_symlink():
            path.unlink()
        path.write_bytes(data)
    for name, entry in summary.items():
        print(name, json.dumps(entry["after"]))
    print("ring lifts", json.dumps(lifts))


if __name__ == "__main__":
    main()
