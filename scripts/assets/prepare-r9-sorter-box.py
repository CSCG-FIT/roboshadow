"""Replace R9's sorting box with the user's reprint and drop the star block.

  python scripts/assets/prepare-r9-sorter-box.py

Run against an assets dev tree (``assets dev --writable
tasks/r9/real-replay-v1 tasks/r9/appearance-calibrated``) after the R9
import (``import-real-replays.py``, then ``apply_finger_pads``), its
appearance (``prepare-real-replay-appearance.py``) and the fitted appearance
(``import-real-replay-calibration.py``). The recipe ``r9-sorter-box.json``
pins the print in sources and every asset input by digest. The print is a
watertight STL in millimetres, modelled roof down; the recipe's transform
turns it roof up onto the delivered box frame (outline centred, bottom at
z = 0). This rewrites, in place:

``scene.json``, ``scene-finite-pads.json``
    The box's convex collision parts cut from the print: the roof
    (``roof_underside_m`` up) and the walls below are each split along the
    print's own section, simplified by at most ``simplify_tolerance_m``, into
    convex cells (constrained triangulation merged while convex,
    Hertel-Mehlhorn). Each cell becomes the convex hull of its intersection
    with the print's section at every vertex level of the band, so the
    rounded roof and wall edges are kept and no part reaches outside its
    cell's column. Parts keep the delivered box parts' contact material; the
    four table-support capsules stay. Size, bounds, mass, centre of mass and
    inertia come from the print at the delivered density. The star object is
    removed with its contact pairs; every finger shape's run of box pairs is
    rebuilt over the new parts with that run's own laws (one for the convex
    parts, one for the capsules).
``teleop.npz``
    The star leaves the reference trajectory (comparison data); the recorded
    commands are unchanged.
``box.obj``, ``box-appearance.glb``, ``tasks/r9/appearance-calibrated/box.glb``
    The print's surface with the import's box projection and smoothing
    (``prepare-real-replay-appearance.texture_mesh``), the import's maps, and
    for the fitted visual the same fitted maps and material appended to it.
``appearance-manifest.json``
    The new box visual and physics digests, without the star.
``sorter-box.json``
    Recipe, inputs, outputs, removed files, alignment to the delivered box,
    the part decomposition's deviation from the print, and each block's
    clearance in its hole on the delivered and on the new collision parts.

The star's visuals and maps are removed from the dev tree.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import io
import itertools
import json
import struct
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
import trimesh
from PIL import Image
from scipy.optimize import linear_sum_assignment, minimize
from scipy.spatial import ConvexHull, cKDTree
from shapely import affinity
from shapely.geometry import LineString, MultiLineString, MultiPoint, Polygon
from shapely.ops import polygonize, unary_union
from shapely.prepared import prep

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sim_exam.core.assets import geometry_mesh  # noqa: E402
from sim_exam.paths import asset_path, asset_release, source_path  # noqa: E402

RECIPE = Path(__file__).with_name("r9-sorter-box.json")
RECORDS = ("scene.json", "scene-finite-pads.json")
BOX = "box"
# Sections are taken this far below a vertex level (above the band's
# bottom): ten times trimesh's on-plane tolerance, a fifth of the closest
# levels' spacing.
SECTION_OFFSET_M = 1e-7
# Roof section: this far below the roof top (task.yaml).
ROOF_SLICE_DEPTH_M = 0.0015
CHECK_HEIGHTS_M = (
    0.0001,
    0.0003,
    0.001,
    0.01,
    0.021,
    0.0415,
    0.0425,
    0.0435,
    0.044,
    0.0445,
    0.0449,
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _appearance_helpers():
    spec = importlib.util.spec_from_file_location(
        "real_replay_appearance",
        Path(__file__).with_name("prepare-real-replay-appearance.py"),
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# -- sections and convex parts ------------------------------------------------


def section(mesh, height):
    """Material region of watertight ``mesh`` in the plane z = ``height``."""
    segments = trimesh.intersections.mesh_plane(mesh, [0, 0, 1], [0, 0, height])
    lines = MultiLineString(list(np.round(segments[:, :, :2], 10)))
    faces = list(polygonize(unary_union(lines)))
    shells = [Polygon(face.exterior) for face in faces]
    # Even nesting depth is material: the roof's holes and the open cavity
    # are faces of their own inside an outer shell.
    material = [
        face
        for i, face in enumerate(faces)
        if sum(
            shell.contains(face.representative_point())
            for j, shell in enumerate(shells)
            if j != i
        )
        % 2
        == 0
    ]
    region = unary_union(material)
    if region.is_empty or not region.is_valid:
        raise ValueError(f"No valid section of the print at z = {height}")
    return region


def parts_section(parts, height):
    """Union of horizontal cuts of convex ``parts``."""
    polygons = []
    for part in parts:
        mesh = geometry_mesh(part)
        vertices = np.asarray(mesh.vertices)
        if vertices[:, 2].min() > height or vertices[:, 2].max() < height:
            continue
        edges = np.asarray(mesh.edges_unique)
        a, b = vertices[edges[:, 0]], vertices[edges[:, 1]]
        dz = b[:, 2] - a[:, 2]
        crossing = (np.abs(dz) > 1e-12) & ((a[:, 2] - height) * (b[:, 2] - height) <= 0)
        points = (
            a[crossing]
            + (b[crossing] - a[crossing])
            * ((height - a[crossing, 2]) / dz[crossing])[:, None]
        )
        if len(points) >= 3:
            polygon = MultiPoint(points[:, :2]).convex_hull
            if polygon.area > 1e-12:
                polygons.append(polygon)
    return unary_union(polygons)


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def convex_cells(polygon):
    """Convex partition of ``polygon``: its constrained triangulation, with
    diagonals removed longest first while both merged corners stay convex.

    Returns the vertices and each cell's vertex indices (counter-clockwise).
    """
    index, points = {}, []

    def vertex(coordinate):
        key = (round(coordinate[0], 10), round(coordinate[1], 10))
        if key not in index:
            index[key] = len(points)
            points.append(coordinate)
        return index[key]

    pieces = {}
    for k, triangle in enumerate(shapely.constrained_delaunay_triangles(polygon).geoms):
        ids = [vertex(c) for c in list(triangle.exterior.coords)[:3]]
        if _cross(*(points[i] for i in ids)) < 0:
            ids.reverse()
        pieces[k] = ids
    points = np.asarray(points)

    def edges(ids):
        return [(ids[i], ids[(i + 1) % len(ids)]) for i in range(len(ids))]

    owner = {edge: k for k, ids in pieces.items() for edge in edges(ids)}
    diagonals = sorted(
        {tuple(sorted(edge)) for edge in owner if edge[::-1] in owner},
        key=lambda edge: (-np.linalg.norm(points[edge[0]] - points[edge[1]]), edge),
    )
    for a, b in diagonals:
        first, second = owner.get((a, b)), owner.get((b, a))
        if first is None or second is None or first == second:
            continue
        one, two = pieces[first], pieces[second]
        i, j = one.index(a), two.index(b)
        merged = one[i + 1 :] + one[: i + 1] + (two[j + 1 :] + two[: j + 1])[1:-1]
        corners = [merged.index(v) for v in (a, b)]
        if any(
            _cross(
                points[merged[m - 1]],
                points[merged[m]],
                points[merged[(m + 1) % len(merged)]],
            )
            < -1e-14
            for m in corners
        ):
            continue
        for edge in edges(one) + edges(two):
            owner.pop(edge, None)
        del pieces[second]
        pieces[first] = merged
        owner.update({edge: first for edge in edges(merged)})
    cells = [ids for _, ids in sorted(pieces.items())]
    tiles = unary_union([Polygon(points[ids]) for ids in cells])
    if abs(tiles.symmetric_difference(polygon).area) > 1e-12:
        raise ValueError("Convex cells do not tile the section")
    return points, cells


def bounded_hull(start, candidates, tolerance):
    """Hull of ``start`` grown by the farthest outside ``candidates`` until
    every candidate lies within ``tolerance`` of it: inside the candidates'
    own hull, and never more than ``tolerance`` short of it."""
    chosen = np.asarray(start, float)
    candidates = np.asarray(candidates, float)
    while True:
        hull = ConvexHull(chosen)
        normals, offsets = hull.equations[:, :-1], hull.equations[:, -1]
        outside = (candidates @ normals.T + offsets).max(axis=1)
        farthest = int(np.argmax(outside))
        if outside[farthest] <= tolerance:
            return chosen[hull.vertices]
        chosen = np.vstack([chosen[hull.vertices], candidates[farthest]])


def hull_mesh(points):
    """Closed, outward-wound mesh of qhull's facets of ``points``."""
    hull = ConvexHull(points)
    used = np.unique(hull.simplices)
    remap = np.full(len(points), -1)
    remap[used] = np.arange(len(used))
    vertices, faces = points[used], remap[hull.simplices]
    triangles = vertices[faces]
    normals = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    inward = (normals * (triangles[:, 0] - vertices.mean(axis=0))).sum(axis=1) < 0
    faces[inward] = faces[inward][:, ::-1]
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    if not mesh.is_volume:
        raise ValueError("A convex part is not a closed volume")
    return mesh


def band_parts(mesh, low, high, simplify, hull_tolerance):
    """Convex parts of ``mesh`` between ``low`` and ``high`` (see the docstring).

    Neighbouring cells meet on a vertical face. Both take the same points on
    it, decimated once per shared edge, so their hulls share that face and
    leave no seam where the rounded edges cut both.
    """
    z = np.unique(np.round(mesh.vertices[:, 2], 9))
    levels = sorted({low, high, *z[(z > low) & (z < high)]})
    sections = {}
    for level in levels:
        height = level + SECTION_OFFSET_M if level == low else level - SECTION_OFFSET_M
        sections[level] = section(mesh, height)
    # The band's straight-walled part ends it in its widest section; the
    # rounded edges at the other end only take material away from it.
    nominal = max(sections[low], sections[high], key=lambda region: region.area)
    grown = prep(nominal.buffer(1e-7))
    if not all(grown.contains(region) for region in sections.values()):
        raise ValueError(f"Sections between {low} and {high} m are not nested")
    straight = next(level for level, region in sections.items() if region is nominal)
    far = high if straight == low else low
    simplified = nominal.simplify(simplify, preserve_topology=True)
    corners, cells = convex_cells(simplified)
    prepared = {level: prep(region) for level, region in sections.items()}

    def edges(ids):
        return [
            tuple(sorted((ids[k], ids[(k + 1) % len(ids)]))) for k in range(len(ids))
        ]

    uses = Counter(edge for ids in cells for edge in edges(ids))
    shared = {edge for edge, count in uses.items() if count == 2}

    def face_points(edge):
        """Points on the vertical face over ``edge``, within the tolerance."""
        a, b = corners[edge[0]], corners[edge[1]]
        length = float(np.linalg.norm(b - a))
        segment = LineString([a, b])
        found = []
        for level, region in sections.items():
            if region is nominal or prepared[level].covers(segment):
                found += [(0.0, level), (length, level)]
                continue
            cut = segment.intersection(region)
            for piece in getattr(cut, "geoms", [cut]):
                for coordinate in piece.coords:
                    t = float(np.dot(np.subtract(coordinate, a), b - a)) / length
                    found.append((min(max(t, 0.0), length), level))
        found = np.unique(np.round(found, 9), axis=0)
        ends = found[
            found[:, 1] == min(found[:, 1], key=lambda level: abs(level - far))
        ]
        start = np.vstack([[[0.0, straight], [length, straight]], ends])
        if len(np.unique(start, axis=0)) < 3:
            start = np.vstack([start, found[np.argmax(np.abs(found[:, 1] - straight))]])
        kept = bounded_hull(start, found, hull_tolerance)
        t = kept[:, 0:1] / length
        return np.column_stack([a + t * (b - a), kept[:, 1]])

    faces = {edge: face_points(edge) for edge in sorted(shared)}
    parts = []
    for ids in cells:
        cell = Polygon(corners[ids])
        points = []
        for level, region in sections.items():
            if region is nominal or prepared[level].contains(cell):
                pieces = [cell]
            else:
                clipped = cell.intersection(region)
                pieces = [
                    g
                    for g in getattr(clipped, "geoms", [clipped])
                    if g.geom_type == "Polygon"
                ]
            for piece in pieces:
                if piece.area > 0:
                    xy = np.asarray(piece.exterior.coords)[:-1]
                    points.append(np.column_stack([xy, np.full(len(xy), level)]))
        forced = np.vstack(
            [
                np.column_stack([corners[ids], np.full(len(ids), straight)]),
                *(faces[edge] for edge in edges(ids) if edge in faces),
            ]
        )
        # The rest of the surface on a 1 um grid (clipping repeats corners, and
        # the rounded edges' vertex levels differ by fractions of a micron),
        # without near copies of the shared points.
        candidates = np.unique(np.round(np.concatenate(points), 6), axis=0)
        candidates = candidates[cKDTree(forced).query(candidates)[0] > 2e-6]
        start = forced
        if np.ptp(start[:, 2]) == 0:
            start = np.vstack(
                [start, candidates[np.argmax(np.abs(candidates[:, 2] - straight))]]
            )
        parts.append(hull_mesh(bounded_hull(start, candidates, hull_tolerance)))
    return parts, simplified, nominal, sections


def surface_deviation(mesh, parts, samples=200_000):
    """How far the print's surface lies outside every part (material the
    parts miss) or inside one (material they add), at seeded surface samples."""
    points, _ = trimesh.sample.sample_surface(mesh, samples, seed=0)
    nearest = np.full(len(points), np.inf)
    for part in parts:
        hull = ConvexHull(part.vertices)
        near = np.all(
            (points >= part.bounds[0] - 5e-4) & (points <= part.bounds[1] + 5e-4),
            axis=1,
        )
        depth = (points[near] @ hull.equations[:, :3].T + hull.equations[:, 3]).max(
            axis=1
        )
        nearest[near] = np.minimum(nearest[near], depth)
    return {
        "samples": samples,
        "missing_m": float(nearest.max()),
        "added_m": float(-nearest.min()),
    }


# -- mass ---------------------------------------------------------------------


def _check_delivered_mass(item, visual):
    """The delivered box's mass properties are its visual solid's at one density."""
    density = item["mass"] / visual.volume
    solid = visual.copy()
    solid.density = density
    if not (
        np.allclose(solid.center_mass, item["center_of_mass"], rtol=0, atol=1e-7)
        and np.allclose(
            solid.moment_inertia,
            item["inertia"],
            rtol=1e-4,
            atol=1e-4 * np.abs(item["inertia"]).max(),
        )
    ):
        raise ValueError("The delivered box inertia is not its visual solid's")
    return density


# -- holes and clearances -----------------------------------------------------


def block_profile(item):
    """Complete projected outline of a block: every collision part's shadow."""
    return unary_union(
        [
            MultiPoint(np.asarray(geometry_mesh(part).vertices)[:, :2]).convex_hull
            for part in item["collision"]
        ]
    )


def widest_gap(profile, hole):
    """Largest uniform gap of ``profile`` inside ``hole`` over translation and yaw."""
    centre = np.asarray(profile.centroid.coords[0])
    target = np.asarray(hole.centroid.coords[0])
    centred = affinity.translate(profile, *(-centre))

    def placed(values):
        rotated = affinity.rotate(centred, values[2], origin=(0, 0))
        return affinity.translate(rotated, *(target + np.asarray(values[:2]) * 1e-3))

    def cost(values):
        shape = placed(values)
        if not hole.contains(shape):
            return 1.0 + shape.difference(hole).area * 1e6
        return -hole.exterior.distance(shape) * 1e3

    best = None
    for yaw in np.arange(0.0, 360.0, 3.0):
        if best is not None and cost([0, 0, yaw]) > 0:
            continue
        fit = minimize(
            cost,
            [0.0, 0.0, yaw],
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 800},
        )
        if best is None or fit.fun < best.fun:
            best = fit
    return -best.fun * 1e-3, best.x


def holes(parts, top):
    """Apertures of the roof cut ``ROOF_SLICE_DEPTH_M`` below its top."""
    roof = parts_section(parts, top - ROOF_SLICE_DEPTH_M)
    if roof.geom_type != "Polygon":
        raise ValueError("The roof section must be one polygon")
    return [Polygon(ring) for ring in roof.interiors], roof


def hole_table(parts, top, blocks):
    """Each block's hole (one-to-one by the widest gaps) and its gap."""
    apertures, roof = holes(parts, top)
    names = list(blocks)
    cost = np.full((len(names), len(apertures)), 1.0)
    fits = {}
    for row, name in enumerate(names):
        for column, hole in enumerate(apertures):
            if not 0.5 < blocks[name].area / hole.area < 1.0:
                continue
            gap, values = widest_gap(blocks[name], hole)
            if gap > 0:
                cost[row, column] = -gap
                fits[row, column] = values
    rows, columns = linear_sum_assignment(cost)
    table = {}
    for row, column in zip(rows, columns):
        if cost[row, column] >= 0:
            continue
        hole = apertures[column]
        table[names[row]] = {
            "hole_centroid_m": [round(float(v), 7) for v in hole.centroid.coords[0]],
            "hole_area_m2": float(hole.area),
            "block_area_m2": float(blocks[names[row]].area),
            "widest_gap_m": round(float(-cost[row, column]), 7),
            "fit_offset_m": [round(float(v) * 1e-3, 7) for v in fits[row, column][:2]],
            "fit_yaw_deg": round(float(fits[row, column][2]) % 360, 3),
        }
    return table, apertures, roof


# -- visuals ------------------------------------------------------------------


def _glb_parts(data):
    magic, version, length = struct.unpack_from("<4sII", data)
    if magic != b"glTF" or version != 2 or length != len(data):
        raise ValueError("Expected a complete GLB 2 asset")
    (size,) = struct.unpack_from("<I", data, 12)
    document = json.loads(data[20 : 20 + size])
    (binary_size,) = struct.unpack_from("<I", data, 20 + size)
    return document, data[28 + size : 28 + size + binary_size]


def _glb(document, binary):
    raw = json.dumps(document, separators=(",", ":"), allow_nan=False).encode()
    raw += b" " * (-len(raw) % 4)
    binary += b"\0" * (-len(binary) % 4)
    return (
        struct.pack("<4sII", b"glTF", 2, 28 + len(raw) + len(binary))
        + struct.pack("<II", len(raw), 0x4E4F534A)
        + raw
        + struct.pack("<II", len(binary), 0x004E4942)
        + binary
    )


def fitted_visual(source_appearance, source_fitted, appearance):
    """``appearance`` with the fitted maps and material of ``source_fitted``.

    The fitted GLB is its source appearance GLB plus appended image views,
    with only the images (and the buffer) re-pointed; the same holds for the
    result.
    """
    old, old_binary = _glb_parts(source_appearance)
    fitted, fitted_binary = _glb_parts(source_fitted)
    new, new_binary = _glb_parts(appearance)
    count = len(old["bufferViews"])
    same = {
        key: value
        for key, value in fitted.items()
        if key not in ("images", "bufferViews", "buffers")
    }
    if (
        same
        != {
            key: value
            for key, value in old.items()
            if key not in ("images", "bufferViews", "buffers")
        }
        or fitted["bufferViews"][:count] != old["bufferViews"]
        or not fitted_binary.startswith(old_binary)
        or any(image["bufferView"] < count for image in fitted["images"])
        or new.keys() != old.keys()
        or len(new["bufferViews"]) != count
        or [m["name"] for m in new["materials"]]
        != [m["name"] for m in old["materials"]]
    ):
        raise ValueError("The fitted box visual is not its appearance plus fitted maps")
    shift = len(new_binary) - len(old_binary)
    document = copy.deepcopy(new)
    document["bufferViews"] += [
        {**view, "byteOffset": view["byteOffset"] + shift}
        for view in fitted["bufferViews"][count:]
    ]
    document["images"] = copy.deepcopy(fitted["images"])
    for key in ("materials", "textures"):
        document[key] = copy.deepcopy(fitted[key])
    binary = new_binary + fitted_binary[len(old_binary) :]
    document["buffers"] = [{"byteLength": len(binary)}]
    return _glb(document, binary)


# -- contact pairs ------------------------------------------------------------


def rebuild_pairs(pairs, old_parts, new_parts, removed):
    """Drop pairs with ``removed`` bodies; rebuild every finger shape's box run."""
    result, runs = [], 0
    for key, group in itertools.groupby(
        pairs,
        key=lambda p: (
            p["shape0"]["body"],
            p["shape0"]["collision"],
            p["shape1"]["body"],
        ),
    ):
        group = list(group)
        if key[2] in removed or key[0] in removed:
            continue
        if (
            any(BOX in (p["shape0"]["body"], p["shape1"]["body"]) for p in group)
            and key[2] != BOX
        ):
            raise ValueError("Box pairs must name the box second")
        if key[2] != BOX:
            result.extend(group)
            continue
        if [p["shape1"]["collision"] for p in group] != list(range(len(old_parts))):
            raise ValueError(
                "Each finger shape pairs with every delivered box part in order"
            )
        laws = {}
        for pair in group:
            kind = old_parts[pair["shape1"]["collision"]]["shape"]
            law = {k: v for k, v in pair.items() if k not in ("shape0", "shape1")}
            if laws.setdefault(kind, law) != law:
                raise ValueError("One contact law per finger shape and box part kind")
        template = group[0]
        for index, part in enumerate(new_parts):
            pair = copy.deepcopy(template)
            pair["shape1"]["collision"] = index
            pair.update(copy.deepcopy(laws[part["shape"]]))
            result.append(pair)
        runs += 1
    if any(
        body in removed
        for p in result
        for body in (p["shape0"]["body"], p["shape1"]["body"])
    ):
        raise ValueError("Removed bodies are still paired")
    return result, runs


def _npz(data, drop_index):
    """``data`` (teleop.npz) without reference body ``drop_index``."""
    output = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(data)) as source,
        zipfile.ZipFile(output, "w") as target,
    ):
        for info in source.infolist():
            content = source.read(info)
            if info.filename in ("reference_bodies.npy", "reference_poses.npy"):
                array = np.lib.format.read_array(
                    io.BytesIO(content), allow_pickle=False
                )
                array = np.delete(array, drop_index, axis=0 if array.ndim == 1 else 1)
                buffer = io.BytesIO()
                np.lib.format.write_array(buffer, array, allow_pickle=False)
                content = buffer.getvalue()
            target.writestr(info, content)
    return output.getvalue()


# -- main ---------------------------------------------------------------------


def _round(values, places=12):
    rounded = np.round(np.asarray(values, float), places)
    return np.where(rounded == 0, 0.0, rounded).tolist()


def main():
    if asset_release() is not None:
        raise SystemExit("Use an asset development tree, never a published release")
    recipe = json.loads(RECIPE.read_text())
    folder, appearance_folder = recipe["directory"], recipe["appearance_directory"]
    removed = recipe["removed_objects"]
    manifest_path = f"{folder}/appearance-manifest.json"
    manifest = json.loads(asset_path(manifest_path).read_bytes())
    paths = [
        *(f"{folder}/{record}" for record in RECORDS),
        f"{folder}/teleop.npz",
        manifest_path,
        f"{folder}/{BOX}.obj",
        f"{folder}/{BOX}-appearance.glb",
        *(
            f"{folder}/{name}"
            for name in manifest["objects"][BOX]["materials"][0]["maps"].values()
        ),
        f"{appearance_folder}/{BOX}.glb",
    ]
    inputs = {path: asset_path(path).read_bytes() for path in paths}
    pinned = {path: digest(data) for path, data in inputs.items()}
    if pinned != recipe["inputs"]:
        changed = sorted(set(pinned.items()) ^ set(recipe["inputs"].items()))
        raise ValueError(f"Inputs differ from the recipe: {changed}")
    print_bytes = source_path(recipe["source"]["path"]).read_bytes()
    if digest(print_bytes) != recipe["source"]["sha256"]:
        raise ValueError("The print differs from the recipe")

    records = {r: json.loads(inputs[f"{folder}/{r}"]) for r in RECORDS}
    if any(records[r]["objects"] != records[RECORDS[0]]["objects"] for r in RECORDS):
        raise ValueError("The two scene records disagree on the objects")
    objects = {item["id"]: item for item in records[RECORDS[0]]["objects"]}
    old = objects[BOX]
    delivered = trimesh.load(
        io.BytesIO(inputs[f"{folder}/{BOX}.obj"]), file_type="obj", process=True
    )
    density = _check_delivered_mass(old, delivered)

    mesh = trimesh.load(io.BytesIO(print_bytes), file_type="stl", process=True)
    if not mesh.is_watertight or not mesh.is_volume:
        raise ValueError("The print must be one closed solid")
    mesh.apply_scale(recipe["source"]["unit_m"])
    mesh.apply_transform(np.asarray(recipe["print_to_box"]["matrix"]))
    bounds = np.round(mesh.bounds, 7)
    old_bounds = np.asarray(old["bounds"])
    if np.abs(bounds - old_bounds).max() > 1e-6:
        raise ValueError(
            f"The print's outline {bounds} is not the delivered {old_bounds}"
        )
    low, underside, top = 0.0, recipe["roof_underside_m"], float(bounds[1, 2])
    tolerance = recipe["simplify_tolerance_m"], recipe["hull_tolerance_m"]
    roof, roof_cut, roof_nominal, roof_sections = band_parts(
        mesh, underside, top, *tolerance
    )
    walls, wall_cut, wall_nominal, wall_sections = band_parts(
        mesh, low, underside, *tolerance
    )
    if not roof_nominal.interiors or wall_nominal.geom_type != "Polygon":
        raise ValueError("Expected a holed roof over a ring of walls")

    convex = next(p for p in old["collision"] if p["shape"] == "convex")
    material = {k: v for k, v in convex.items() if k not in ("vertices", "faces")}
    if any(
        {k: v for k, v in p.items() if k not in ("vertices", "faces")} != material
        for p in old["collision"]
        if p["shape"] == "convex"
    ):
        raise ValueError("Delivered convex box parts must share one material")
    supports = [copy.deepcopy(p) for p in old["collision"] if p["shape"] != "convex"]
    if [p["shape"] for p in supports] != ["capsule"] * 4:
        raise ValueError("Expected the delivered box's four support capsules")
    collision = [
        {
            "shape": "convex",
            "vertices": _round(part.vertices),
            "faces": part.faces.tolist(),
            **copy.deepcopy(material),
        }
        for part in roof + walls
    ] + supports

    # Deviation of the parts from the print: sections and volume. The parts'
    # sections keep the print's holes at every vertex level and between.
    checks, topology = [], 0
    levels = np.unique(np.round(mesh.vertices[:, 2], 9))
    heights = sorted(
        {*CHECK_HEIGHTS_M, *np.round(levels[(levels > low) & (levels < top)] - 2e-7, 9)}
    )
    convex_parts = collision[: len(roof) + len(walls)]
    for height in heights:
        true = section(mesh, height)
        cut = parts_section(convex_parts, height)
        if cut.geom_type != true.geom_type or len(cut.interiors) != len(true.interiors):
            raise ValueError(f"The parts' section at z = {height} is not the print's")
        topology += 1
        if height in CHECK_HEIGHTS_M:
            checks.append(
                {
                    "z_m": height,
                    "hausdorff_m": float(true.hausdorff_distance(cut)),
                    "parts_outside_print_m2": float(cut.difference(true).area),
                    "print_outside_parts_m2": float(true.difference(cut).area),
                }
            )
    deviation = surface_deviation(mesh, roof + walls)
    part_volume = float(sum(part.volume for part in roof + walls))

    solid = mesh.copy()
    solid.density = density
    new = copy.deepcopy(old)
    new.update(
        mass=float(density * mesh.volume),
        center_of_mass=_round(solid.center_mass),
        inertia=_round(solid.moment_inertia),
        size=[float(v) for v in bounds[1] - bounds[0]],
        bounds=bounds.tolist(),
        collision=collision,
        collision_geoms=len(collision),
    )

    # Holes and clearances, delivered and new, on the collision parts.
    blocks = {
        name: block_profile(item) for name, item in objects.items() if name != BOX
    }
    before, old_holes, old_roof = hole_table(old["collision"], top, blocks)
    kept = {name: profile for name, profile in blocks.items() if name not in removed}
    after, new_holes, new_roof = hole_table(new["collision"], top, kept)
    if len(new_holes) != len(kept) or set(after) != set(kept):
        raise ValueError("Each remaining block needs exactly one hole in the print")
    wall_height = 0.021
    old_walls = parts_section(old["collision"], wall_height)
    new_walls = parts_section(new["collision"], wall_height)
    alignment = {
        "outline_bounds_m": float(np.abs(bounds - old_bounds).max()),
        "roof_outline_hausdorff_m": float(
            Polygon(old_roof.exterior).hausdorff_distance(Polygon(new_roof.exterior))
        ),
        "wall_outer_hausdorff_m": float(
            Polygon(old_walls.exterior).hausdorff_distance(Polygon(new_walls.exterior))
        ),
        "wall_inner_hausdorff_m": float(
            Polygon(old_walls.interiors[0]).hausdorff_distance(
                Polygon(new_walls.interiors[0])
            )
        ),
        "hole_centroid_shift_m": {
            name: round(
                float(
                    np.linalg.norm(
                        np.subtract(
                            after[name]["hole_centroid_m"],
                            before[name]["hole_centroid_m"],
                        )
                    )
                ),
                7,
            )
            for name in after
        },
    }

    # Scene records, contact pairs and the reference trajectory.
    outputs, runs = {}, {}
    for record in RECORDS:
        data = records[record]
        data["objects"] = [
            copy.deepcopy(new) if item["id"] == BOX else item
            for item in data["objects"]
            if item["id"] not in removed
        ]
        data["contact_pairs"], runs[record] = rebuild_pairs(
            data["contact_pairs"], old["collision"], collision, set(removed)
        )
        text = json.dumps(data, ensure_ascii=False, indent=2)
        if inputs[f"{folder}/{record}"].endswith(b"\n"):
            text += "\n"
        outputs[f"{folder}/{record}"] = text.encode()
    with np.load(io.BytesIO(inputs[f"{folder}/teleop.npz"])) as teleop:
        bodies = [str(b) for b in teleop["reference_bodies"]]
    teleop_data = inputs[f"{folder}/teleop.npz"]
    for name in removed:
        teleop_data = _npz(teleop_data, bodies.index(name))
        bodies.remove(name)
    outputs[f"{folder}/teleop.npz"] = teleop_data

    # Visuals.
    helpers = _appearance_helpers()
    entry = manifest["objects"][BOX]
    (material_entry,) = entry["materials"]
    maps = {
        channel: Image.open(io.BytesIO(inputs[f"{folder}/{filename}"])).copy()
        for channel, filename in material_entry["maps"].items()
    }
    surface = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    obj = trimesh.exchange.obj.export_obj(
        surface, include_normals=False, include_color=False, include_texture=False
    )
    outputs[f"{folder}/{BOX}.obj"] = obj.encode()
    recipe_appearance = json.loads(
        Path(__file__).with_name("real-replay-appearance.json").read_text()
    )
    textured = helpers.texture_mesh(
        surface, maps, recipe_appearance["tile_m"], material_entry["name"]
    )
    scene = trimesh.Scene()
    scene.add_geometry(textured, node_name=material_entry["name"])
    visual = trimesh.exchange.gltf.export_glb(scene)
    outputs[f"{folder}/{BOX}-appearance.glb"] = visual
    outputs[f"{appearance_folder}/{BOX}.glb"] = fitted_visual(
        inputs[f"{folder}/{BOX}-appearance.glb"],
        inputs[f"{appearance_folder}/{BOX}.glb"],
        visual,
    )
    exported = trimesh.load(
        io.BytesIO(visual), file_type="glb", force="scene", process=False
    )
    bounds_error = float(np.max(abs(exported.bounds - mesh.bounds)))
    if bounds_error > 1e-7:
        raise ValueError(f"Export changed the box visual bounds by {bounds_error} m")

    # Every file of a removed object: its mesh, visuals, maps and crops.
    removed_files = sorted(
        f"{directory}/{path.name}"
        for name in removed
        for directory in (folder, appearance_folder)
        for path in asset_path(directory).iterdir()
        if path.name.startswith(f"{name}-") or path.stem == name
    )
    for name in removed:
        manifest["objects"].pop(name)
    (part,) = entry["source_parts"]
    entry.update(
        sha256=digest(visual),
        source_parts=[
            {
                "source": recipe["source"]["path"],
                **{key: part[key] for key in ("source_color", "color", "profile")},
                "triangles": len(mesh.faces),
            }
        ],
        visual_bounds_m=mesh.bounds.tolist(),
        export_bounds_error_m=bounds_error,
        geometry="sorter-box.json",
    )
    manifest["input_physics_sha256"] = {
        key: digest(outputs[f"{folder}/{key}"])
        for key in manifest["input_physics_sha256"]
    }
    outputs[manifest_path] = (
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    ).encode()

    summary = {
        "schema": recipe["schema"],
        "generator": "scripts/assets/prepare-r9-sorter-box.py",
        "generator_sha256": digest(Path(__file__).read_bytes()),
        "recipe_sha256": digest(RECIPE.read_bytes()),
        "reference": recipe["reference"],
        "scope": recipe["scope"],
        "source": recipe["source"],
        "inputs": pinned,
        "outputs": {path: digest(data) for path, data in sorted(outputs.items())},
        "removed_files": removed_files,
        "objects": {
            BOX: {
                state: {
                    "collision_parts": len(item["collision"]),
                    "mass_kg": item["mass"],
                    "size_m": item["size"],
                }
                for state, item in (("before", old), ("after", new))
            }
        },
        "removed_objects": removed,
        "alignment": alignment,
        "parts": {
            "roof": len(roof),
            "walls": len(walls),
            "supports": len(supports),
            "roof_vertices": len(roof_cut.exterior.coords)
            + sum(len(r.coords) for r in roof_cut.interiors),
            "wall_vertices": len(wall_cut.exterior.coords)
            + sum(len(r.coords) for r in wall_cut.interiors),
            "simplify_hausdorff_m": {
                "roof": float(roof_nominal.hausdorff_distance(roof_cut)),
                "walls": float(wall_nominal.hausdorff_distance(wall_cut)),
            },
            "section_levels": {"roof": len(roof_sections), "walls": len(wall_sections)},
            "volume_m3": {"print": float(mesh.volume), "parts": part_volume},
            "sections": checks,
            "sections_with_the_print_holes": topology,
            "surface_deviation": deviation,
            "contact_pair_runs": runs,
        },
        "mass": {
            "density_kg_m3": density,
            "before_kg": old["mass"],
            "after_kg": new["mass"],
        },
        "holes": {
            "roof_slice_depth_m": ROOF_SLICE_DEPTH_M,
            "before": before,
            "after": after,
        },
    }
    outputs[f"{folder}/sorter-box.json"] = (
        json.dumps(summary, indent=2) + "\n"
    ).encode()
    for relative, data in outputs.items():
        path = asset_path(relative)
        # The dev tree mirrors the release with symlinks: replace the link,
        # never write through it.
        if path.is_symlink():
            path.unlink()
        path.write_bytes(data)
    for relative in removed_files:
        asset_path(relative).unlink()
    print(json.dumps({k: summary[k] for k in ("alignment", "mass")}, indent=1))
    print(json.dumps(summary["parts"], indent=1))
    for name in blocks:
        print(
            name,
            "before",
            before.get(name, {}).get("widest_gap_m"),
            "after",
            after.get(name, {}).get("widest_gap_m"),
        )


if __name__ == "__main__":
    main()
