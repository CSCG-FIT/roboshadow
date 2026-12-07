"""Build the R6 basket's visual mesh: perforated floor and walls on its collision.

  python scripts/assets/prepare-r6-basket-visual.py

Run against an assets dev tree, after import-real-replays.py. The recipe
(r6-basket-visual.json) gives the shell, the measured floor hole grid and the
wall hole clusters; the floor top, inner and outer wall faces, handle windows,
handle bars and rim lip lie on the delivered collision. Every visual vertex is
checked to lie inside the collision parts, so the visual never shows material
where the physics has none. Writes only <output>/basket.glb and manifest.json;
collision, mass and poses are never written. Materials are visual estimates.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import manifold3d as mf
import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from shapely.geometry import Point, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sim_exam.paths import asset_path, asset_release  # noqa: E402

RECIPE = Path(__file__).with_name("r6-basket-visual.json")
TOLERANCE_M = 3e-4


def digest(data):
    return hashlib.sha256(data).hexdigest()


def appearance_helpers():
    """Surface maps and box-projected UVs shared with the other R props."""
    spec = importlib.util.spec_from_file_location(
        "real_replay_appearance",
        Path(__file__).with_name("prepare-real-replay-appearance.py"),
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def manifold_from(vertices, faces):
    mesh = mf.Mesh(
        vert_properties=np.asarray(vertices, np.float32),
        tri_verts=np.asarray(faces, np.uint32),
    )
    solid = mf.Manifold(mesh)
    if solid.status() != mf.Error.NoError or solid.volume() <= 0:
        raise ValueError(f"Invalid solid: {solid.status()}")
    return solid


def inner_face(body, z):
    """Half extents and corner radius of the flared inner wall face at ``z``."""
    low, high = body["inner_bottom"], body["inner_top"]
    t = (z - low["z_m"]) / (high["z_m"] - low["z_m"])
    half = np.asarray(low["half_m"]) + t * np.subtract(high["half_m"], low["half_m"])
    radius = low["corner_radius_m"] + t * (
        high["corner_radius_m"] - low["corner_radius_m"]
    )
    return half, radius


def flare(body):
    """Outward run per unit height of the straight walls (equal on both axes)."""
    low, high = body["inner_bottom"], body["inner_top"]
    run = np.subtract(high["half_m"], low["half_m"]) / (high["z_m"] - low["z_m"])
    if abs(run[0] - run[1]) > 1e-3:
        raise ValueError("Basket walls must flare equally on both axes")
    return float(run.mean())


def corner_angles(segments):
    """(sign x, sign y, angle) around the loop, counter-clockwise from +x."""
    return [
        (sx, sy, angle)
        for sx, sy, start in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270))
        for angle in np.deg2rad(np.linspace(start, start + 90, segments + 1))
    ]


def rounded_rect(half, radius, segments):
    square = mf.CrossSection.square(
        [2 * (half[0] - radius), 2 * (half[1] - radius)], center=True
    )
    return square.offset(radius, mf.JoinType.Round, circular_segments=4 * segments)


def wall_ring(body, segments, lip=True):
    """Sweep the wall profile (n outward from the inner face, z) around the loop."""
    wall = body["wall_m"]
    r = wall / 2  # fully rounded top edge
    bottom, top = body["inner_bottom"]["z_m"], body["inner_top"]["z_m"]
    parts = [
        box(0, bottom, wall, top - r),
        Point(r, top - r).buffer(r, quad_segs=segments),
    ]
    if lip:
        rim = body["lip"]
        parts.append(
            Point(rim["offset_m"], rim["z_m"]).buffer(
                rim["radius_m"], quad_segs=segments
            )
        )
    profile = unary_union(parts)
    profile = np.asarray(orient(profile.simplify(1e-6), 1.0).exterior.coords)[:-1]
    rings = []
    for sx, sy, angle in corner_angles(segments):
        normal = np.array([np.cos(angle), np.sin(angle)])
        ring = []
        for n, z in profile:
            half, radius = inner_face(body, z)
            centre = (half - radius) * [sx, sy]
            ring.append([*(centre + (radius + n) * normal), z])
        rings.append(ring)
    rings = np.asarray(rings)
    count, width = rings.shape[:2]
    faces = []
    for k in range(count):
        for j in range(width):
            a, b = k * width + j, k * width + (j + 1) % width
            c, d = (
                ((k + 1) % count) * width + (j + 1) % width,
                ((k + 1) % count) * width + j,
            )
            faces += [(a, b, c), (a, c, d)]
    faces = np.array(faces)
    vertices = rings.reshape(-1, 3)
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    if mesh.volume < 0:
        faces = faces[:, ::-1]
    return manifold_from(vertices, faces)


def placed(solid, matrix):
    return solid.transform(np.asarray(matrix, float)[:3])


def cylinder_along(point, direction, length, radius, segments):
    """Cylinder centred on ``point`` with its axis along ``direction``."""
    rotation = Rotation.align_vectors([direction], [[0, 0, 1]])[0].as_matrix()
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = point
    return placed(
        mf.Manifold.cylinder(length, radius, -1, segments, center=True), matrix
    )


def window_edge(window, z):
    """|y| of the handle window's side edge, which flares with the wall."""
    (z0, y0), (z1, y1) = window["edge_abs_y_m"]
    return y0 + (z - z0) * (y1 - y0) / (z1 - z0)


def window_section(window, segments):
    """Window outline in the short wall's (y, z): rounded bottom, flared sides."""
    r, bottom = window["corner_radius_m"], window["bottom_z_m"]
    centre_y = window_edge(window, bottom + r) - r
    top = window["top_z_m"]
    outline = unary_union(
        [
            box(-centre_y, bottom, centre_y, top),
            *(
                Point(sign * centre_y, bottom + r).buffer(r, quad_segs=segments)
                for sign in (-1, 1)
            ),
            Polygon(
                [
                    (-window_edge(window, bottom + r), bottom + r),
                    (window_edge(window, bottom + r), bottom + r),
                    (window_edge(window, top), top),
                    (-window_edge(window, top), top),
                ]
            ),
        ]
    ).intersection(box(-1, bottom, 1, top))
    return outline


def bar_section(window, body):
    """The handle insert: the wall above the window, between its flared edges."""
    top = body["inner_top"]["z_m"] + 0.01
    z = window["top_z_m"]
    return Polygon(
        [
            (-window_edge(window, z), z),
            (window_edge(window, z), z),
            (window_edge(window, top), top),
            (-window_edge(window, top), top),
        ]
    )


def short_wall_prism(outline):
    """Both short walls' (y, z) outline, extruded along x through the walls."""
    section = mf.CrossSection([np.asarray(orient(outline, 1.0).exterior.coords)[:-1]])
    # Local (u, v, w) -> world (x = w, y = u, z = v).
    prism = (
        section.extrude(0.06)
        .translate([0, 0, 0.09])
        .transform(np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0]], float))
    )
    return prism + prism.mirror([1, 0, 0])


def floor_holes(spec, segments):
    pitch = spec["pitch_m"]
    table = spec["diameter_mm_by_abs_index"]
    holes = []
    for j in range(-spec["max_row"], spec["max_row"] + 1):
        for i in range(-spec["max_index_sum"], spec["max_index_sum"] + 1):
            if abs(i) + abs(j) > spec["max_index_sum"]:
                continue
            if spec["skip_centre"] and i == j == 0:
                continue
            diameter = table[str(abs(j))][abs(i)] * 1e-3
            holes.append(((i * pitch, j * pitch), diameter))
    return holes


def wall_holes(body, spec):
    """Hole centres, drill axes and diameters, mirrored from the +x/+y corner.

    The long walls carry a staggered diamond cluster beside each corner, larger
    holes in its middle; the short walls a small grid between window and corner.
    Each hole is drilled along the wall normal, which leans down by the flare.
    """
    tilt = np.arctan(flare(body))

    def mid_wall(z):
        half, radius = inner_face(body, z)
        return half + body["wall_m"] / 2, radius + body["wall_m"] / 2

    holes = []

    def add(point, normal, z, diameter):
        for mirror in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
            direction = np.r_[np.multiply(normal, mirror) * np.cos(tilt), -np.sin(tilt)]
            holes.append((np.r_[np.multiply(point, mirror), z], direction, diameter))

    cluster = spec["long_wall_cluster"]
    (hs, hz), (span_i, span_j) = cluster["half_step_m"], cluster["half_extent_steps"]
    d_centre, d_edge = cluster["diameter_m"]
    for j in range(-span_j, span_j + 1):
        for i in range(-span_i, span_i + 1):
            reach = abs(i) / span_i + abs(j) / span_j
            if (i + j) % 2 or reach > 1:
                continue
            z = cluster["centre_z_m"] + j * hz
            # s: along the mid-wall from the corner's end into the long wall.
            s = cluster["centre_from_corner_m"] + i * hs
            half, radius = mid_wall(z)
            corner = half - radius
            if s >= 0:
                point, normal = [corner[0] - s, half[1]], [0.0, 1.0]
            else:
                angle = np.pi / 2 + s / radius
                normal = [np.cos(angle), np.sin(angle)]
                point = corner + radius * np.asarray(normal)
            add(point, normal, z, d_centre - (d_centre - d_edge) * reach)
    grid = spec["short_wall_grid"]
    for z in grid["z_m"]:
        half, _ = mid_wall(z)
        for y in grid["abs_y_m"]:
            add([half[0], y], [1.0, 0.0], z, grid["diameter_m"])
    return holes


def build(recipe):
    body, segments = recipe["body"], recipe["segments_per_quarter"]
    sides = recipe["hole_segments"]
    tub = wall_ring(body, segments) + rounded_rect(
        body["floor_half_m"], body["floor_corner_radius_m"], segments
    ).extrude(body["floor_m"])

    # The handle: a window through each short wall, and above it the same
    # flared wall in the insert's material (no rim lip there, as in the collision).
    window = recipe["handle_window"]
    window_cut = short_wall_prism(window_section(window, segments))
    bar_region = short_wall_prism(bar_section(window, body))
    bars = wall_ring(body, segments, lip=False) ^ bar_region
    floor = floor_holes(recipe["floor_holes"], sides)
    walls = wall_holes(body, recipe["wall_holes"])
    drills = [
        cylinder_along(
            [x, y, body["floor_m"] / 2],
            [0, 0, 1],
            body["floor_m"] + 0.004,
            d / 2,
            sides,
        )
        for (x, y), d in floor
    ] + [
        cylinder_along(point, normal, body["wall_m"] + 0.002, d / 2, sides)
        for point, normal, d in walls
    ]
    # The drills are disjoint (they reach 1 mm past each face, short of the
    # corner centres), so compose them rather than union them.
    shell = tub - (window_cut + bar_region)
    shell = shell - mf.Manifold.compose(drills)
    return shell, bars, {"floor_holes": len(floor), "wall_holes": len(walls)}


def collision_parts(source):
    scene = json.loads(source.read_text())
    basket = next(o for o in scene["objects"] if o["id"] == "basket")
    convex, capsules = [], []
    for part in basket["collision"]:
        if part["shape"] == "convex":
            convex.append(ConvexHull(np.asarray(part["vertices"])).equations)
        elif part["shape"] == "capsule":
            axis = Rotation.from_quat(part["quaternion"]).apply([0, 0, 1])
            half = (part["size"][2] - part["size"][0]) / 2
            centre = np.asarray(part["position"])
            capsules.append(
                (centre - half * axis, centre + half * axis, part["size"][0] / 2)
            )
        else:
            raise ValueError(f"Unexpected basket collision shape {part['shape']}")
    return convex, capsules


def excess(points, convex, capsules):
    """Distance outside the union of the collision parts (0 inside)."""
    best = np.full(len(points), np.inf)
    for equations in convex:
        signed = (points @ equations[:, :3].T + equations[:, 3]).max(axis=1)
        best = np.minimum(best, signed)
    for a, b, radius in capsules:
        ab = b - a
        t = np.clip((points - a) @ ab / max(ab @ ab, 1e-12), 0, 1)
        distance = np.linalg.norm(points - (a + t[:, None] * ab), axis=1) - radius
        best = np.minimum(best, distance)
    return np.maximum(best, 0)


def main():
    if asset_release() is not None:
        raise SystemExit("Use an asset development tree, never a published release")
    recipe = json.loads(RECIPE.read_text())
    helper = appearance_helpers()
    profiles = json.loads(helper.RECIPE.read_text())
    source = asset_path(recipe["collision_source"])
    convex, capsules = collision_parts(source)
    shell, bars, counts = build(recipe)
    destination = asset_path(recipe["output"])
    destination.mkdir(parents=True, exist_ok=True)

    scene = trimesh.Scene()
    materials, checks = [], {}
    for name, solid in (("body", shell), ("handle", bars)):
        mesh = solid.to_mesh()
        part = trimesh.Trimesh(
            mesh.vert_properties[:, :3], mesh.tri_verts, process=False
        )
        outside = float(excess(part.vertices, convex, capsules).max())
        if outside > TOLERANCE_M:
            raise ValueError(
                f"basket {name}: visual extends {outside} m past collision"
            )
        checks[name] = {
            "triangles": len(part.faces),
            "max_outside_collision_m": outside,
        }
        spec = recipe["materials"][name]
        profile = profiles["profiles"][spec["profile"]]
        material_name = f"basket-{name}"
        maps = helper.surface_maps(
            profile,
            spec["color"],
            profiles["texture_size"],
            profiles["tile_m"],
            int(digest(material_name.encode())[:8], 16),
        )
        for channel, image in maps.items():
            image.save(destination / f"{material_name}-{channel}.png")
        scene.add_geometry(
            helper.texture_mesh(part, maps, profiles["tile_m"], material_name),
            node_name=material_name,
        )
        materials.append({"name": material_name, **spec, "parameters": profile})
    blob = trimesh.exchange.gltf.export_glb(scene)
    output = destination / "basket.glb"
    output.write_bytes(blob)
    manifest = {
        "schema": recipe["schema"],
        "generator": "scripts/assets/prepare-r6-basket-visual.py",
        "generator_sha256": digest(Path(__file__).read_bytes()),
        "recipe_sha256": digest(RECIPE.read_bytes()),
        "appearance_recipe_sha256": digest(helper.RECIPE.read_bytes()),
        "collision_source": recipe["collision_source"],
        "collision_source_sha256": digest(source.read_bytes()),
        "reference": recipe["reference"],
        "scope": recipe["scope"],
        "physics": "Unchanged collision, mass, inertia and poses; visual vertices lie inside the collision parts",
        "visual_mesh": output.name,
        "sha256": digest(blob),
        "holes": counts,
        "checks": checks,
        "materials": materials,
        "bounds_m": scene.bounds.tolist(),
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"R6 basket: {counts['floor_holes']} floor and {counts['wall_holes']} wall holes, {checks}"
    )


if __name__ == "__main__":
    main()
