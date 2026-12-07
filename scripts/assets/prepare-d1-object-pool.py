"""Build the D1 object pool: physical-size P2 visuals with fitted convex contacts.

Inputs (generator sources, ``sources/tasks/d1/object-pool-v1/<name>/``):
``reference.png`` + ``reference.json`` (image prompt, model, date),
``model.glb`` (Tripo P2.0 image-to-model download) + ``tripo.json`` (task id,
model version, parameters, credits). Outputs (asset root,
``tasks/d1/object-pool-v1/``): ``<name>.glb`` (metres, z up, origin at the
bounding-box centre, one textured PBR mesh), ``<name>.json`` (collision parts,
mass properties, empty-space probes and grasp sites, the schema of
``tasks/d1/mesh-collision-v1``) and ``manifest.json`` (category, split, file
digests and provenance of every pool model, including the four representative
models of ``p2-reference-v1``).

Run inside the image (``sx``) with ``SIM_EXAM_ASSETS`` pointing at a
development tree: ``python scripts/assets/prepare-d1-object-pool.py [NAME ...]``.
"""

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sim_exam.paths import asset_root, source_path  # noqa: E402

DIRECTORY = "tasks/d1/object-pool-v1"
SOURCES = "tasks/d1/object-pool-v1"
LICENSE = "User-requested Tripo P2.0 output from a generated reference image; provider terms apply."

# The four representatives keep their normalised P2 meshes and contacts; the
# scale gives the physical size the task used before (height or diameter).
REPRESENTATIVES = {
    "tableware-ceramic-cup": ("tableware", "train", 2, 0.075, "ceramic cup"),
    "stationery-tape-roll": ("stationery", "train", 1, 0.055, "tape roll"),
    "fruit-orange": ("fruit", "train", 1, 0.055, "orange"),
    "toiletries-small-bottle": ("toiletries", "train", 2, 0.092, "small bottle"),
}

# name: category, split, label, contact method, target height (m), widest
# horizontal extent allowed (m), extra. Scale is min(height, width) fit.
# Grasp envelope: Piper opening <= 70 mm minus 1.2 mm pads, so every body
# grasped across has <= 58 mm; items stay inside the 69 x 69 x 92 mm envelope
# the cabinet cells, target spots and insertion planner were laid out for.
POOL = {
    "fruit-apple": ("fruit", "test", "apple", "hull", 0.060, 0.054, {"oblate": 0.8}),
    "fruit-lemon": ("fruit", "test", "lemon", "hull", 0.046, 0.068, {}),
    "fruit-peach": ("fruit", "train", "peach", "hull", 0.060, 0.054, {"oblate": 0.8}),
    "stationery-masking-tape": (
        "stationery",
        "test",
        "masking tape",
        "ring",
        0.030,
        0.057,
        {},
    ),
    "stationery-clear-tape": (
        "stationery",
        "test",
        "clear tape",
        "ring",
        0.030,
        0.052,
        {},
    ),
    "stationery-clip-tin": (
        "stationery",
        "train",
        "paper-clip tin",
        "hull",
        0.030,
        0.056,
        {},
    ),
    "toiletries-roll-on": ("toiletries", "test", "roll-on", "bands", 0.090, 0.042, {}),
    "toiletries-shampoo-bottle": (
        "toiletries",
        "test",
        "shampoo bottle",
        "bands",
        0.090,
        0.044,
        {},
    ),
    "toiletries-lotion-bottle": (
        "toiletries",
        "train",
        "lotion bottle",
        "bands",
        0.092,
        0.046,
        {},
    ),
    "tableware-straight-mug": (
        "tableware",
        "test",
        "straight mug",
        "mug",
        0.078,
        0.069,
        {"max_body": 0.054},
    ),
    "tableware-belly-mug": (
        "tableware",
        "train",
        "belly mug",
        "mug",
        0.075,
        0.069,
        {"max_body": 0.056},
    ),
    "unmatched-candle": (
        "unmatched",
        "test",
        "pillar candle",
        "bands",
        0.075,
        0.052,
        {"color_name": "white", "color": "#ebe8e1"},
    ),
    "unmatched-padlock": (
        "unmatched",
        "test",
        "padlock",
        "bands",
        0.066,
        0.052,
        {"color_name": "silver", "color": "#bcc0c5"},
    ),
    "unmatched-desk-bell": (
        "unmatched",
        "test",
        "desk bell",
        "bands",
        0.060,
        0.062,
        {"color_name": "silver", "color": "#bcc0c5"},
    ),
    "unmatched-chess-king": (
        "unmatched",
        "train",
        "chess king",
        "bands",
        0.090,
        0.045,
        {"color_name": "black", "color": "#2b2a29"},
    ),
    "unmatched-hourglass": (
        "unmatched",
        "train",
        "hourglass",
        "bands",
        0.090,
        0.052,
        {"color_name": "black", "color": "#2b2a29"},
    ),
    "unmatched-piggy-bank": (
        "unmatched",
        "train",
        "piggy bank",
        "bands",
        0.060,
        0.062,
        {"color_name": "white", "color": "#ebe8e1"},
    ),
}
SECTORS = 24
BANDS = 8
TEXTURE_SIZE = {
    "baseColorTexture": 2048,
    "normalTexture": 1024,
    "metallicRoughnessTexture": 1024,
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def convex(vertices, maximum=64):
    """Hull part with at most ``maximum`` vertices (farthest-point subset)."""
    points = np.unique(np.round(np.asarray(vertices, float), 7), axis=0)
    points = points[ConvexHull(points).vertices]
    if len(points) > maximum:
        selected = list(
            dict.fromkeys(
                int(f(points[:, i])) for i in range(3) for f in (np.argmin, np.argmax)
            )
        )
        distance = np.min(
            [np.sum((points - points[i]) ** 2, axis=1) for i in selected], axis=0
        )
        while len(selected) < maximum:
            index = int(np.argmax(distance))
            selected.append(index)
            distance = np.minimum(
                distance, np.sum((points - points[index]) ** 2, axis=1)
            )
        points = points[selected]
    hull = trimesh.Trimesh(
        vertices=points, faces=ConvexHull(points).simplices
    ).convex_hull
    return dict(
        shape="convex", vertices=hull.vertices.tolist(), faces=hull.faces.tolist()
    )


def contains(parts, point, margin=0.0):
    return any(
        np.max(ConvexHull(p["vertices"]).equations @ np.r_[point, 1]) <= margin
        for p in parts
    )


def clip(mesh, origin, normal):
    piece = mesh.slice_plane(origin, normal)
    return piece if piece is not None and len(piece.vertices) >= 4 else None


def band_parts(mesh, bands):
    low, high = mesh.bounds[:, 2]
    edges = np.linspace(low - 1e-4, high + 1e-4, bands + 1)
    parts = []
    for a, b in zip(edges[:-1], edges[1:]):
        piece = clip(mesh, [0, 0, a], [0, 0, 1])
        piece = piece and clip(piece, [0, 0, b], [0, 0, -1])
        if piece is not None and np.ptp(piece.vertices[:, 2]) > 1e-4:
            parts.append(convex(piece.vertices))
    return parts


def sector_parts(mesh, center, sectors, keep=None):
    parts = []
    for angle in np.arange(sectors) * 2 * np.pi / sectors:
        end = angle + 2 * np.pi / sectors
        origin = [center[0], center[1], 0]
        piece = clip(mesh, origin, [-np.sin(angle), np.cos(angle), 0])
        piece = piece and clip(piece, origin, [np.sin(end), -np.cos(end), 0])
        if piece is None:
            continue
        points = (
            piece.vertices if keep is None else piece.vertices[keep(piece.vertices)]
        )
        if len(points) >= 4 and np.linalg.matrix_rank(points - points.mean(0)) == 3:
            parts.append(convex(points))
    return parts


def oriented(name, method):
    """Raw P2 download -> z-up, physical size, handle along +x, centred mesh."""
    root = source_path(f"{SOURCES}/{name}")
    raw = (root / "model.glb").read_bytes()
    scene = trimesh.load(io.BytesIO(raw), file_type="glb", force="scene", process=False)
    if len(scene.geometry) != 1:
        raise ValueError(f"{name}: expected one textured mesh")
    transform, geometry = scene.graph[scene.graph.nodes_geometry[0]]
    mesh = scene.geometry[geometry].copy()
    mesh.apply_transform(transform)
    if mesh.visual.kind != "texture":
        raise ValueError(f"{name}: generated mesh has no UV texture")
    # glTF is y-up; the task frame is z-up.
    turn = np.eye(4)
    turn[:3, :3] = Rotation.from_euler("x", 90, degrees=True).as_matrix()
    mesh.apply_transform(turn)
    category, split, label, _, height, width, extra = POOL[name]
    xy = mesh.vertices[:, :2]
    if method == "mug":
        # The handle is the horizontal point farthest from the body axis; the
        # foot (lowest 15 %) has no handle and gives the axis.
        z = mesh.vertices[:, 2]
        foot = xy[z < z.min() + 0.15 * np.ptp(z)]
        middle = (foot.min(axis=0) + foot.max(axis=0)) / 2
        far = xy[np.argmax(np.linalg.norm(xy - middle, axis=1))] - middle
        yaw = -np.arctan2(far[1], far[0])
    else:
        # Principal horizontal axis along x (long axis of a lying lemon).
        values, vectors = np.linalg.eigh(np.cov((xy - xy.mean(0)).T))
        major = vectors[:, np.argmax(values)]
        yaw = -np.arctan2(major[1], major[0])
    spin = np.eye(4)
    spin[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    mesh.apply_transform(spin)
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    extents = mesh.extents
    scale = min(height / extents[2], width / max(extents[:2]))
    if "max_body" in extra:
        scale = min(scale, extra["max_body"] / extents[1])
    mesh.apply_scale(scale)
    if "oblate" in extra:
        # Height as a fraction of the width: the proportions of a
        # representative orange (44 x 55 mm).
        mesh.apply_scale(
            [1, 1, extra["oblate"] * max(mesh.extents[:2]) / mesh.extents[2]]
        )
    return mesh, raw, scale


def mug_parts(mesh):
    """Base, wall and handle hulls that leave the cup, mouth and handle hole open."""
    v = mesh.vertices
    low, high = mesh.bounds
    # Body axis from the foot, which carries no handle; the handle is a
    # narrow branch on +x, so the sides and back give the body profile.
    foot = v[v[:, 2] < low[2] + 0.15 * (high[2] - low[2])]
    center = (foot[:, :2].min(axis=0) + foot[:, :2].max(axis=0)) / 2
    radius = float(np.max(np.abs(v[:, 1] - center[1])))
    rho = np.linalg.norm(v[:, :2] - center, axis=1)

    def lane(p):
        return (p[:, 0] > center[0]) & (np.abs(p[:, 1] - center[1]) < 0.5 * radius)

    edges = np.linspace(low[2], high[2], 41)
    body_side = ~lane(v)
    profile = np.array(
        [
            rho[body_side & (v[:, 2] >= a) & (v[:, 2] <= b)].max(initial=0.0)
            for a, b in zip(edges[:-1], edges[1:])
        ]
    )
    mids = (edges[:-1] + edges[1:]) / 2

    def body_radius(z):
        return np.interp(z, mids, profile)

    tolerance = 0.002
    fc = mesh.triangles_center
    frho = np.linalg.norm(fc[:, :2] - center, axis=1)
    handle_faces = lane(fc) & (frho > body_radius(fc[:, 2]) + tolerance)
    handle = mesh.submesh([np.flatnonzero(handle_faces)], append=True)
    body = mesh.submesh([np.flatnonzero(~handle_faces)], append=True)
    # Inner floor: the highest surface near the axis.
    axis_points = v[rho < 0.35 * radius]
    floor = float(axis_points[:, 2].max())
    if floor > low[2] + 0.5 * (high[2] - low[2]):
        raise ValueError("mug interior floor not found below mid-height")
    base_top = floor + 0.001
    base = clip(body, [0, 0, base_top], [0, 0, -1])
    parts = [convex(base.vertices)]
    wall = clip(body, [0, 0, base_top - 0.0005], [0, 0, 1])
    # Height bands keep a rounded inner bottom from bridging into the cavity.
    zs = np.linspace(base_top - 0.0005, high[2] + 1e-4, 4)
    for a, b in zip(zs[:-1], zs[1:]):
        band = clip(wall, [0, 0, a], [0, 0, 1])
        band = band and clip(band, [0, 0, b], [0, 0, -1])
        if band is not None:
            parts += sector_parts(band, center, 16)
    # Handle: angular segments about the loop centre in the x-z plane.
    hv = handle.vertices
    hz = float((hv[:, 2].min() + hv[:, 2].max()) / 2)
    attach_x = center[0] + body_radius(hz)
    near = hv[np.abs(hv[:, 2] - hz) < 0.003]
    outer_x = float(near[:, 0].max())
    loop = np.array([(attach_x + outer_x) / 2, hz])
    for angle in np.arange(10) * 2 * np.pi / 10:
        end = angle + 2 * np.pi / 10
        origin = [loop[0], 0, loop[1]]
        piece = clip(handle, origin, [-np.sin(angle), 0, np.cos(angle)])
        piece = piece and clip(piece, origin, [np.sin(end), 0, -np.cos(end)])
        if (
            piece is not None
            and np.linalg.matrix_rank(piece.vertices - piece.vertices.mean(0)) == 3
        ):
            parts.append(convex(piece.vertices))
    inner_x = float(near[near[:, 0] > attach_x, 0].min())
    hole = [(attach_x + inner_x) / 2, float(center[1]), hz]
    empty = [
        dict(
            name="cup_interior", point=[*center.tolist(), float((floor + high[2]) / 2)]
        ),
        dict(name="cup_lower_interior", point=[*center.tolist(), floor + 0.006]),
        dict(name="cup_mouth", point=[*center.tolist(), float(high[2] - 0.003)]),
        dict(name="handle_hole", point=hole),
    ]
    branch = near[near[:, 0] > (inner_x + outer_x) / 2]
    site_low, site_high = branch.min(axis=0), branch.max(axis=0)
    grasp = [
        dict(
            name="handle",
            position=((site_low + site_high) / 2).tolist(),
            closing_axis=[0, 1, 0],
            width=float(site_high[1] - site_low[1]),
            tilts_deg=[65, 75, 85, 90, 50, 35, 0],
            component="outer vertical handle branch; pinch across Y, no hook attachment",
        )
    ]
    method = (
        "mug: base hull below the inner floor, 3 height bands x 16 angular wall sectors "
        "of the body faces, 10 angular handle segments about the loop centre"
    )
    return parts, empty, grasp, method


def contacts(name, mesh, method):
    geometry = mesh.copy()
    geometry.merge_vertices(merge_tex=True, merge_norm=True)
    empty, grasp = [], []
    if method == "hull":
        parts = [convex(geometry.vertices, 96)]
        description = "convex hull of the installed mesh"
    elif method == "bands":
        parts = band_parts(geometry, BANDS)
        description = f"{BANDS} convex hulls of clipped equal height bands"
    elif method == "ring":
        low, high = geometry.bounds
        center = (low[:2] + high[:2]) / 2
        parts = sector_parts(geometry, center, SECTORS)
        empty = [
            dict(name="tape_through_hole", point=[*center.tolist(), float(z)])
            for z in np.array([-0.3, 0, 0.3]) * (high[2] - low[2])
        ]
        description = f"{SECTORS} convex hulls of angularly clipped sectors; through-hole retained"
    elif method == "mug":
        parts, empty, grasp, description = mug_parts(geometry)
    else:
        raise ValueError(method)
    for probe in empty:
        probe["empty"] = not contains(parts, probe["point"])
        if not probe["empty"]:
            raise ValueError(f"{name}: contact parts fill {probe['name']}")
    return parts, empty, grasp, description


def mass_properties(parts):
    meshes = [
        trimesh.Trimesh(vertices=p["vertices"], faces=p["faces"], process=False)
        for p in parts
    ]
    volumes = np.array([m.volume for m in meshes])
    centers = np.array([m.center_mass for m in meshes])
    com = np.average(centers, axis=0, weights=volumes)
    inertia = np.zeros((3, 3))
    for m, volume, center in zip(meshes, volumes, centers):
        d = center - com
        inertia += m.moment_inertia + volume * (
            np.dot(d, d) * np.eye(3) - np.outer(d, d)
        )
    return com, inertia / volumes.sum(), float(volumes.sum())


def resized_material(material):
    for key, size in TEXTURE_SIZE.items():
        image = getattr(material, key, None)
        if image is not None and max(image.size) > size:
            setattr(material, key, image.resize((size, size), Image.LANCZOS))
    return material


def build(name, destination):
    category, split, label, method, *_rest, extra = POOL[name]
    root = source_path(f"{SOURCES}/{name}")
    mesh, raw, scale = oriented(name, method)
    mesh.visual.material = resized_material(mesh.visual.material)
    glb = destination / f"{name}.glb"
    glb.write_bytes(trimesh.Scene(mesh).export(file_type="glb"))
    check = trimesh.load(glb, force="mesh", process=False)
    if check.visual.kind != "texture" or not np.allclose(
        check.bounds, mesh.bounds, atol=1e-6
    ):
        raise ValueError(f"{name}: exported GLB does not round-trip")
    parts, empty, grasp, description = contacts(name, mesh, method)
    vertices = np.concatenate([p["vertices"] for p in parts])
    bounds = np.array([vertices.min(axis=0), vertices.max(axis=0)])
    com, inertia, volume = mass_properties(parts)
    glb_sha = digest(glb.read_bytes())
    collision = dict(
        source=f"{DIRECTORY}/{name}.glb",
        source_sha256=glb_sha,
        units="metres",
        method=description,
        source_watertight=bool(mesh.is_watertight),
        parts=parts,
        bounds=bounds.tolist(),
        center_of_mass=com.tolist(),
        empty_space_probes=empty,
        grasp_sites=grasp,
        inertia_per_unit_mass=inertia.tolist(),
        hull_volume_m3=volume,
        notes="Mass centroid sums hull volumes; overlaps may bias mass properties.",
    )
    path = destination / f"{name}.json"
    path.write_text(json.dumps(collision, separators=(",", ":")) + "\n")
    reference = json.loads((root / "reference.json").read_text())
    tripo = json.loads((root / "tripo.json").read_text())
    material = mesh.visual.material
    entry = dict(
        category=category,
        split=split,
        label=label,
        visual=f"{DIRECTORY}/{name}.glb",
        visual_sha256=glb_sha,
        visual_bounds=mesh.bounds.tolist(),
        scale=1.0,
        collision=f"{DIRECTORY}/{name}.json",
        collision_sha256=digest(path.read_bytes()),
        collision_parts=len(parts),
        size_m=(bounds[1] - bounds[0]).round(5).tolist(),
        triangles=len(mesh.faces),
        textures={
            key: list(getattr(material, key).size)
            for key in TEXTURE_SIZE
            if getattr(material, key, None) is not None
        },
        provenance=dict(
            reference_image=dict(
                file=f"sources/{SOURCES}/{name}/reference.png",
                sha256=digest((root / "reference.png").read_bytes()),
                tool=reference["tool"],
                model=reference["model"],
                prompt=reference["prompt"],
                date=reference["date"],
            ),
            image_to_3d=dict(
                file=f"sources/{SOURCES}/{name}/model.glb",
                sha256=digest(raw),
                tool="Tripo image-to-model (tripo CLI)",
                model=tripo["model"],
                task_id=tripo["task_id"],
                parameters=tripo["parameters"],
                credits=tripo["credits_consumed"],
                date=tripo["date"],
            ),
            processing=dict(
                generator="scripts/assets/prepare-d1-object-pool.py",
                steps=[
                    "glTF y-up to z-up",
                    "yaw: handle or principal horizontal axis along +x",
                    "origin at bounding-box centre",
                    f"uniform scale {scale:.6g} to the listed physical envelope",
                    *(
                        [f"vertical scale to height = {extra['oblate']} x width"]
                        if "oblate" in extra
                        else []
                    ),
                    "decimated by the provider (face_limit) and textures resized "
                    + json.dumps(TEXTURE_SIZE),
                ],
            ),
            license=LICENSE,
        ),
    )
    if "color_name" in extra:
        # Unmatched items keep their texture; the name states the colour that
        # must differ from every example colour (red, blue, yellow, green).
        entry.update(color_name=extra["color_name"], color=extra["color"])
    print(name, category, split, len(parts), "parts", entry["size_m"], flush=True)
    return entry


def representative(name):
    category, split, axis, extent, label = REPRESENTATIVES[name]
    assets = asset_root()
    visual = json.loads((assets / "tasks/d1/p2-reference-v1/manifest.json").read_text())
    info = visual["assets"][name]
    bounds = np.asarray(info["bounds"])
    path = assets / f"tasks/d1/mesh-collision-v1/{name}.json"
    collision = json.loads(path.read_text())
    scale = float(extent / (bounds[1, axis] - bounds[0, axis]))
    size = (
        np.asarray(collision["bounds"])[1] - np.asarray(collision["bounds"])[0]
    ) * scale
    return dict(
        category=category,
        split=split,
        label=label,
        visual=f"tasks/d1/p2-reference-v1/{info['file']}",
        visual_sha256=info["sha256"],
        visual_bounds=info["bounds"],
        scale=scale,
        collision=f"tasks/d1/mesh-collision-v1/{name}.json",
        collision_sha256=digest(path.read_bytes()),
        collision_parts=len(collision["parts"]),
        size_m=size.round(5).tolist(),
        triangles=info["triangles"],
        provenance=dict(
            manifest="tasks/d1/p2-reference-v1/manifest.json",
            source_asset=info["source_asset"],
            license=visual["license"],
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="pool models to rebuild (default all)")
    parser.add_argument(
        "--skip-failures", action="store_true", help="leave out models that fail review"
    )
    args = parser.parse_args()
    destination = asset_root() / DIRECTORY
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "manifest.json"
    previous = (
        json.loads(manifest_path.read_text())["models"]
        if manifest_path.exists()
        else {}
    )
    models = {name: representative(name) for name in REPRESENTATIVES}
    for name in POOL:
        if not source_path(f"{SOURCES}/{name}/model.glb").exists():
            print(name, "skipped: no source model", flush=True)
            continue
        if args.names and name not in args.names and name in previous:
            models[name] = previous[name]
        else:
            try:
                models[name] = build(name, destination)
            except ValueError as error:
                if not args.skip_failures:
                    raise
                print(name, "REJECTED:", error, flush=True)
    manifest = dict(
        version="d1-object-pool-v1",
        units="metres after the listed scale; z up; origin at the bounding-box centre",
        envelope_m=dict(max_grasp_width=0.058, max_footprint=0.069, max_height=0.092),
        models=dict(sorted(models.items())),
    )
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    print(len(models), "models ->", manifest_path)


if __name__ == "__main__":
    main()
