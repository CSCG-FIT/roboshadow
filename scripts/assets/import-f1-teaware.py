"""Split the supplied blue-and-white tea set into F1 teacup, saucer and teapot.

The Sketchfab GLB (CC-BY-4.0, Sami Ullah) contains one merged mesh. Connected
components are classified by measured size and position, rotated to Z-up and
uniformly scaled so the teacup body is 73 mm wide. Every visual keeps its
original UVs and base-colour texture. Collision is authored separately:

* teacup: solid foot/floor bands, hollow annular wall sectors and an open
  handle loop; one set of parts serves robot, tag, FEM bag and water contacts;
* saucer: solid revolved sectors under the measured top surface;
* teapot: rigid-only solid bands for the robot and table, plus a particle-only
  triangle shell (body, lid, spout) for water. The source body wall is closed
  behind the spout, so a 17 mm strainer opening and a short liner through the
  wall thickness are cut into that water shell. The visual remains unchanged.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
SOURCE = ASSETS / "tasks/f1/teapot_and_cups_teapot_set_3d_model.glb"
DEST = ASSETS / "tasks/f1/teaware-v1"
CUP_DIAMETER_M = 0.073
# glTF +Y up to scene +Z up: (x, y, z) -> (x, -z, y), a proper rotation.
Y_TO_Z = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
SECTORS = 24
MAX_HULL_VERTICES = 64
STRAINER_RADIUS_M = 0.0085


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def components(mesh):
    welded = np.round(mesh.vertices, 7)
    _, inverse = np.unique(welded, axis=0, return_inverse=True)
    faces = inverse.reshape(-1)[mesh.faces]
    count = int(inverse.max()) + 1
    rows = np.r_[faces[:, 0], faces[:, 1]]
    cols = np.r_[faces[:, 1], faces[:, 2]]
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(count, count))
    _, labels = connected_components(graph, directed=False)
    face_labels = labels[faces[:, 0]]
    return [np.flatnonzero(face_labels == label) for label in np.unique(face_labels)]


def submesh(mesh, faces):
    faces = np.concatenate(faces) if isinstance(faces, list) else faces
    used, inverse = np.unique(mesh.faces[faces], return_inverse=True)
    result = trimesh.Trimesh(
        vertices=mesh.vertices[used],
        faces=inverse.reshape(-1, 3),
        process=False,
    )
    result.visual = trimesh.visual.texture.TextureVisuals(
        uv=mesh.visual.uv[used], material=mesh.visual.material
    )
    return result


def classify(mesh):
    """Return face groups keyed by role; asserts the expected set composition."""
    groups = {"cup": [], "handle": [], "saucer": [], "tray": [], "disc": []}
    pot = []
    for faces in components(mesh):
        v = mesh.vertices[np.unique(mesh.faces[faces])]
        extent = np.ptp(v, axis=0)
        center = (v.min(0) + v.max(0)) / 2
        if extent[:2].max() > 0.30:
            groups["tray"].append(faces)
        elif extent[2] < 1e-6:
            groups["disc"].append(faces)  # flat authored tea surfaces
        elif extent[2] < 0.02 and extent[:2].min() > 0.09:
            groups["saucer"].append(faces)
        elif abs(extent[2] - 0.043) < 0.004 and abs(extent[0] - CUP_DIAMETER_M) < 0.004:
            groups["cup"].append(faces)
        else:
            pot.append((faces, center, extent, v))
    if [len(groups[k]) for k in ["cup", "saucer", "tray"]] != [5, 5, 1]:
        raise ValueError("Unexpected tea-set composition")
    cup_centers = [
        (lambda v: (v.min(0) + v.max(0)) / 2)(mesh.vertices[mesh.faces[f].reshape(-1)])
        for f in groups["cup"]
    ]
    remaining = []
    for faces, center, extent, v in pot:
        distance = min(np.linalg.norm(center[:2] - c[:2]) for c in cup_centers)
        if len(faces) < 2000 and center[2] < 0.05 and distance < 0.06:
            groups["handle"].append(faces)
        else:
            remaining.append((faces, center, extent, v))
    body = max(remaining, key=lambda item: item[2][2] * (item[3][:, 2].min() < 0.005))
    axis = body[1][:2]
    lid = [r for r in remaining if r[3][:, 2].min() > 0.09]
    others = [r for r in remaining if r is not body and all(r is not x for x in lid)]
    if len(lid) != 1 or len(others) != 2 or len(groups["handle"]) != 5:
        raise ValueError("Could not identify teapot body, lid, spout and handle")
    # Spout rises higher and is larger than the handle.
    spout, handle = sorted(others, key=lambda r: -len(r[0]))
    groups.update(pot_body=body[0], lid=lid[0][0], spout=spout[0], pot_handle=handle[0])
    groups["pot_axis"] = axis
    return groups


def rotation_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def normalize(parts, axis_xy, facing, z_mode):
    """Rotate about the body axis so `facing` points to +X, then center."""
    angle = -np.arctan2(facing[1] - axis_xy[1], facing[0] - axis_xy[0])
    rotation = rotation_z(angle)
    out = {}
    for name, part in parts.items():
        part = part.copy()
        part.vertices = (part.vertices - [*axis_xy, 0]) @ rotation.T
        out[name] = part
    z = np.concatenate([p.vertices[:, 2] for p in out.values()])
    offset = (z.min() + z.max()) / 2 if z_mode == "center" else z.min()
    for part in out.values():
        part.vertices[:, 2] -= offset
    return out, {"rotation_z_rad": float(angle), "z_offset_m": float(offset)}


def section_radii(mesh, z):
    segments = trimesh.intersections.mesh_plane(mesh, [0, 0, 1], [0, 0, z])
    if not len(segments):
        return None
    return np.linalg.norm(segments.reshape(-1, 3)[:, :2], axis=1)


def cavity_profile(body, floor, top, rows=64):
    """Measured [z, r_inner, r_outer] of an upright axisymmetric shell."""
    profile = []
    for z in np.linspace(floor + 1e-4, top - 1e-4, rows):
        radii = section_radii(body, z)
        if radii is None:
            continue
        profile.append([z, float(radii.min()), float(radii.max())])
    profile = np.asarray(profile)
    thin = profile[:, 2] - profile[:, 1] < 0.0008
    # Only the rounded lip may converge; stop the profile just below it.
    if thin.any():
        first = int(np.argmax(thin))
        if first < len(profile) * 0.8:
            raise ValueError("Measured wall is thinner than the contact model allows")
        profile = profile[:first]
    return profile


def inner_floor(body, radius=0.003):
    v = body.vertices
    near = v[np.linalg.norm(v[:, :2], axis=1) < radius]
    mid = (v[:, 2].min() + v[:, 2].max()) / 2
    return float(near[near[:, 2] < mid, 2].max())


def clip(mesh, origin, normal):
    triangles = mesh.triangles
    distances = (triangles - origin) @ np.asarray(normal)
    inside = distances >= 0
    retained = list(triangles[np.all(inside, axis=1)])
    crossing = np.any(inside, axis=1) & ~np.all(inside, axis=1)
    for tri, distance in zip(triangles[crossing], distances[crossing]):
        polygon = []
        for i in range(3):
            j = (i + 1) % 3
            if distance[i] >= 0:
                polygon.append(tri[i])
            if (distance[i] >= 0) != (distance[j] >= 0):
                t = np.clip(distance[i] / (distance[i] - distance[j]), 0, 1)
                polygon.append(tri[i] + t * (tri[j] - tri[i]))
        retained.extend(
            [polygon[0], polygon[i], polygon[i + 1]] for i in range(1, len(polygon) - 1)
        )
    vertices = np.asarray(retained).reshape(-1, 3)
    return trimesh.Trimesh(
        vertices=vertices, faces=np.arange(len(vertices)).reshape(-1, 3), process=False
    )


def hull(points, **extra):
    points = np.unique(np.round(np.asarray(points), 9), axis=0)
    if len(points) < 4 or np.linalg.matrix_rank(points - points.mean(0), tol=1e-7) < 3:
        return None
    points = points[ConvexHull(points).vertices]
    if len(points) > MAX_HULL_VERTICES:
        # Farthest-point subset of true hull vertices: the part can only shrink
        # slightly inside the measured surface, never grow outside it.
        chosen = [int(np.argmax(np.linalg.norm(points - points.mean(0), axis=1)))]
        distance = np.linalg.norm(points - points[chosen[0]], axis=1)
        while len(chosen) < MAX_HULL_VERTICES:
            chosen.append(int(np.argmax(distance)))
            distance = np.minimum(
                distance, np.linalg.norm(points - points[chosen[-1]], axis=1)
            )
        points = points[chosen]
    h = ConvexHull(points)
    faces = h.simplices.copy()
    normals = np.cross(
        points[faces[:, 1]] - points[faces[:, 0]],
        points[faces[:, 2]] - points[faces[:, 0]],
    )
    flip = np.sum(normals * h.equations[:, :3], axis=1) < 0
    faces[flip] = faces[flip, ::-1]
    return {
        "shape": "convex",
        "vertices": points.tolist(),
        "faces": faces.tolist(),
        **extra,
    }


def band(mesh, low, high):
    return clip(clip(mesh, [0, 0, low], [0, 0, 1]), [0, 0, high], [0, 0, -1])


def solid_bands(mesh, edges, **extra):
    parts = [
        hull(band(mesh, a, b).vertices, **extra) for a, b in zip(edges[:-1], edges[1:])
    ]
    return [p for p in parts if p is not None]


def wall_sectors(profile, heights, **extra):
    inner = np.interp(heights, profile[:, 0], profile[:, 1])
    outer = np.interp(heights, profile[:, 0], profile[:, 2])
    half = np.pi / SECTORS
    parts = []
    for i in range(len(heights) - 1):
        for angle in np.arange(SECTORS) * 2 * half:
            vertices = [
                [r * np.cos(a), r * np.sin(a), h]
                for h, ri, ro in [
                    (heights[i], inner[i], outer[i]),
                    (heights[i + 1], inner[i + 1], outer[i + 1]),
                ]
                # Outer chord is pushed out so the polygonal wall circumscribes
                # the measured round surface instead of cutting into it.
                for a in [angle - half, angle + half]
                for r in [ri, ro / np.cos(half)]
            ]
            parts.append(hull(vertices, **extra))
    return parts


def loop_sectors(handle, pieces=8, **extra):
    """Convex pieces around a handle loop, keeping its finger opening empty."""
    v = handle.vertices
    center = (v.min(0) + v.max(0)) / 2
    parts = []
    edges = np.linspace(-np.pi, np.pi, pieces + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        # Loop lies in the XZ plane; sector about the Y axis through its center.
        n1 = np.array([-np.sin(a), 0, np.cos(a)])
        n2 = np.array([np.sin(b), 0, -np.cos(b)])
        piece = clip(clip(handle, center, n1), center, n2)
        if len(piece.faces):
            part = hull(piece.vertices, **extra)
            if part is not None:
                parts.append(part)
    return parts, center


def loop_with_grip_bar(handle, pieces=16, bar_x=None, bar_z=(None, None), **extra):
    """Loop sectors, with the outer vertical bar as one straight convex piece.

    Radial sectors of a round bar are wedges: their large faces are the cut
    planes, so a flat finger pad pressing the bar sees a tilted contact normal
    and pushes the pot down instead of lifting it. The finger-grip bar is
    therefore clipped out as one piece whose side faces are the bar's own.
    """
    v = handle.vertices
    center = (v.min(0) + v.max(0)) / 2
    x0 = bar_x if bar_x is not None else center[0] + 0.5 * (v[:, 0].max() - center[0])
    zlo, zhi = bar_z
    bar = clip(handle, [x0, 0, 0], [1, 0, 0])
    bar = clip(clip(bar, [0, 0, zlo], [0, 0, 1]), [0, 0, zhi], [0, 0, -1])
    inner, _ = loop_sectors(clip(handle, [x0, 0, 0], [-1, 0, 0]), pieces, **extra)
    outer = clip(handle, [x0, 0, 0], [1, 0, 0])
    arcs = [
        clip(outer, [0, 0, zhi], [0, 0, 1]),
        clip(outer, [0, 0, zlo], [0, 0, -1]),
    ]
    # The leftovers above and below the bar are short arc ends: one hull each.
    parts = [hull(bar.vertices, **extra)]
    parts += [hull(arc.vertices, **extra) for arc in arcs if len(arc.faces)]
    return [p for p in parts if p is not None] + inner, center


def saucer_parts(saucer, rings=10, **extra):
    v = saucer.vertices
    radius = np.linalg.norm(v[:, :2], axis=1)
    edges = np.linspace(0, radius.max(), rings + 1)
    # Upper-surface height at each ring edge; convex ring pieces then follow
    # the measured dish instead of lifting it to the ring's highest point.
    heights = np.array([float(v[np.abs(radius - r) < 0.0015, 2].max()) for r in edges])
    bottom = float(v[:, 2].min())
    half = np.pi / SECTORS
    parts = []
    angles = np.arange(SECTORS) * 2 * half
    # The flat centre well is one convex disc; outer rings are sectors.
    disc = [
        [edges[1] / np.cos(half) * np.cos(a), edges[1] / np.cos(half) * np.sin(a), z]
        for a in angles - half
        for z in [bottom, heights[1]]
    ] + [[0, 0, bottom], [0, 0, heights[0]]]
    parts = [hull(disc, **extra)]
    for i in range(1, rings):
        for angle in angles:
            points = []
            for r, h in [(edges[i], heights[i]), (edges[i + 1], heights[i + 1])]:
                for a in [angle - half, angle + half]:
                    r_out = r / np.cos(half)
                    points += [
                        [r_out * np.cos(a), r_out * np.sin(a), z] for z in [bottom, h]
                    ]
            part = hull(points, **extra)
            if part is not None:
                parts.append(part)
    return parts, np.c_[edges, heights].tolist()


def shell_mass(meshes, mass):
    """Porcelain surface mass distribution; returns COM and inertia at COM."""
    combined = trimesh.util.concatenate(meshes)
    area = combined.area_faces
    centers = combined.triangles_center
    weight = area / area.sum() * mass
    com = weight @ centers
    d = centers - com
    inertia = np.einsum("i,ij->j", weight, d**2)
    tensor = np.diag(
        [inertia[1] + inertia[2], inertia[0] + inertia[2], inertia[0] + inertia[1]]
    )
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        tensor[i, j] = tensor[j, i] = -float(weight @ (d[:, i] * d[:, j]))
    return com.tolist(), tensor.tolist()


def export_visual(meshes, path):
    mesh = trimesh.util.concatenate(meshes)
    mesh.visual = trimesh.visual.texture.TextureVisuals(
        uv=np.vstack([m.visual.uv for m in meshes]), material=meshes[0].visual.material
    )
    path.write_bytes(mesh.export(file_type="glb"))
    return mesh


def strainer_shell(body, lid, spout, profile):
    """Water-only shell: body with an opening behind the spout, liner, lid, spout."""
    spout_center = spout.vertices.mean(axis=0)
    direction = np.r_[spout_center[:2], 0]
    direction /= np.linalg.norm(direction)
    # Junction: spout vertices lying on the body outer surface.
    radius = np.linalg.norm(spout.vertices[:, :2], axis=1)
    outer = np.interp(spout.vertices[:, 2], profile[:, 0], profile[:, 2])
    joint = spout.vertices[
        (radius < outer + 0.002) & (spout.vertices[:, 2] > profile[0, 0])
    ]
    low, high = joint[:, 2].min(), joint[:, 2].max()
    tangent = np.cross([0, 0, 1], direction)
    radius = STRAINER_RADIUS_M

    def half_width(height):
        lateral = np.abs(joint[np.abs(joint[:, 2] - height) < 0.0025] @ tangent)
        return lateral.max() if len(lateral) else 0.0

    # Lowest opening whose whole circle lies 2 mm inside the spout junction.
    z = None
    for candidate in np.arange(low + radius, high - radius, 0.0005):
        heights = candidate + radius * np.linspace(-1, 1, 9)
        need = radius * np.sqrt(1 - np.linspace(-1, 1, 9) ** 2) + 0.002
        if all(half_width(h) >= n for h, n in zip(heights, need)) and (
            candidate - radius > low + 0.002
        ):
            z = float(candidate)
            break
    if z is None:
        raise ValueError("Spout junction is smaller than the strainer opening")
    origin = np.array([0, 0, z])
    centers = body.triangles_center - origin
    along = centers @ direction
    off_axis = np.linalg.norm(centers - np.outer(along, direction), axis=1)
    keep = ~((along > 0) & (off_axis < STRAINER_RADIUS_M))
    cut = trimesh.Trimesh(body.vertices, body.faces[keep], process=False)
    r_in = float(np.interp(z, profile[:, 0], profile[:, 1]))
    r_out = float(np.interp(z, profile[:, 0], profile[:, 2]))
    liner = trimesh.creation.cylinder(
        radius=STRAINER_RADIUS_M,
        segment=[
            origin + (r_in - 0.004) * direction,
            origin + (r_out + 0.004) * direction,
        ],
        sections=32,
    )
    # Open tube: drop the two end caps, whose normals are parallel to the axis.
    side = np.abs(liner.face_normals @ direction) < 0.5
    liner = trimesh.Trimesh(liner.vertices, liner.faces[side], process=False)
    shell = trimesh.util.concatenate(
        [
            trimesh.Trimesh(m.vertices, m.faces, process=False)
            for m in [cut, liner, lid, spout]
        ]
    )
    return shell, {
        "center_m": origin.tolist(),
        "direction": direction.tolist(),
        "radius_m": STRAINER_RADIUS_M,
        "junction_z_m": [float(low), float(high)],
        "removed_body_faces": int((~keep).sum()),
    }


def spout_outlet(spout):
    """Highest spout ring: centroid of the top 3 mm of spout vertices."""
    v = spout.vertices
    top = v[v[:, 2] > v[:, 2].max() - 0.003]
    center = top.mean(axis=0)
    radius = float(np.linalg.norm(top[:, :2] - center[:2], axis=1).max())
    return center.tolist(), radius


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if DEST.exists() and not args.overwrite:
        parser.error(f"{DEST} exists; pass --overwrite")
    DEST.mkdir(parents=True, exist_ok=True)
    scene = trimesh.load(SOURCE, force="scene", process=False)
    attribution = scene.metadata.get("extras") or {}
    if not attribution:
        import struct

        raw = SOURCE.read_bytes()
        length = struct.unpack_from("<I", raw, 12)[0]
        attribution = json.loads(raw[20 : 20 + length])["asset"].get("extras", {})
    mesh = scene.to_geometry()
    mesh.vertices = mesh.vertices @ Y_TO_Z.T
    # Measure the scale from the first cup-sized component (source ~24.35 mm).
    probe = components(mesh)
    cups = []
    for faces in probe:
        v = mesh.vertices[np.unique(mesh.faces[faces])]
        e = np.ptp(v, axis=0)
        if 0.012 < e[2] < 0.016 and 0.022 < e[0] < 0.027:
            cups.append(e[0])
    scale = CUP_DIAMETER_M / float(np.median(cups))
    mesh.vertices *= scale
    groups = classify(mesh)

    # Teacup set: the cup nearest the +X/-Y corner, its handle and saucer.
    def center(faces):
        v = mesh.vertices[np.unique(mesh.faces[faces])]
        return (v.min(0) + v.max(0)) / 2

    cup_faces = min(groups["cup"], key=lambda f: -center(f)[0] + center(f)[1])
    cup_center = center(cup_faces)
    handle_faces = min(
        groups["handle"], key=lambda f: np.linalg.norm(center(f)[:2] - cup_center[:2])
    )
    saucer_faces = min(
        groups["saucer"], key=lambda f: np.linalg.norm(center(f)[:2] - cup_center[:2])
    )
    cup_parts, cup_frame = normalize(
        {"body": submesh(mesh, cup_faces), "handle": submesh(mesh, handle_faces)},
        cup_center[:2],
        center(handle_faces),
        "center",
    )
    saucer_center = center(saucer_faces)
    saucer_parts_mesh, saucer_frame = normalize(
        {"saucer": submesh(mesh, saucer_faces)},
        saucer_center[:2],
        saucer_center + [1, 0, 0],
        "center",
    )
    pot_parts, pot_frame = normalize(
        {
            "body": submesh(mesh, groups["pot_body"]),
            "lid": submesh(mesh, groups["lid"]),
            "spout": submesh(mesh, groups["spout"]),
            "handle": submesh(mesh, groups["pot_handle"]),
        },
        groups["pot_axis"],
        center(groups["pot_handle"]),
        "center",
    )

    # ---- teacup ---------------------------------------------------------
    body, handle = cup_parts["body"], cup_parts["handle"]
    floor = inner_floor(body)
    base = float(body.vertices[:, 2].min())
    rim = float(body.vertices[:, 2].max())
    profile = cavity_profile(body, floor, rim)
    cup_collision = solid_bands(body, np.linspace(base, floor, 4), collision_mode="all")
    heights = np.r_[floor, np.linspace(floor + 0.004, profile[-1, 0], 10)]
    cup_collision += wall_sectors(profile, heights, collision_mode="all")
    handle_parts, handle_center = loop_sectors(handle, collision_mode="all")
    cup_collision += handle_parts
    cup_visual = export_visual([body, handle], DEST / "teacup.glb")
    cup_com, cup_inertia = shell_mass([body, handle], 0.12)
    (DEST / "teacup-collision.json").write_text(
        json.dumps({"parts": cup_collision}) + "\n"
    )

    # ---- saucer ---------------------------------------------------------
    saucer = saucer_parts_mesh["saucer"]
    saucer_collision, saucer_surface = saucer_parts(saucer, collision_mode="all")
    export_visual([saucer], DEST / "saucer.glb")
    (DEST / "saucer-collision.json").write_text(
        json.dumps({"parts": saucer_collision}) + "\n"
    )
    saucer_well = [row for row in saucer_surface if row[0] < 0.030]

    # ---- teapot ---------------------------------------------------------
    pbody, lid, spout, phandle = (
        pot_parts[k] for k in ["body", "lid", "spout", "handle"]
    )
    pfloor = inner_floor(pbody)
    pbase = float(pbody.vertices[:, 2].min())
    ptop = float(pbody.vertices[:, 2].max())
    pprofile = cavity_profile(pbody, pfloor, ptop, rows=96)
    edges = np.r_[np.linspace(pbase, ptop, 13)]
    pot_collision = solid_bands(pbody, edges, collision_mode="rigid")
    pot_collision += solid_bands(
        lid,
        np.linspace(lid.vertices[:, 2].min(), lid.vertices[:, 2].max(), 4),
        collision_mode="rigid",
    )
    pot_collision += solid_bands(
        spout,
        np.linspace(spout.vertices[:, 2].min(), spout.vertices[:, 2].max(), 7),
        collision_mode="rigid",
    )
    # Outer vertical bar (finger grip) as one straight piece; see the docstring.
    phandle_parts, phandle_center = loop_with_grip_bar(
        phandle, pieces=16, bar_x=0.0713, bar_z=(-0.006, 0.0145), collision_mode="rigid"
    )
    pot_collision += phandle_parts
    shell, strainer = strainer_shell(pbody, lid, spout, pprofile)
    shell.merge_vertices(digits_vertex=6)
    (DEST / "teapot-water-shell.glb").write_bytes(shell.export(file_type="glb"))
    export_visual([pbody, lid, spout, phandle], DEST / "teapot.glb")
    pot_com, pot_inertia = shell_mass([pbody, lid, spout, phandle], 0.42)
    (DEST / "teapot-collision.json").write_text(
        json.dumps({"parts": pot_collision}) + "\n"
    )
    outlet, outlet_radius = spout_outlet(spout)
    handle_v = phandle.vertices

    def bounds(meshes):
        v = np.vstack([m.vertices for m in meshes])
        return [v.min(0).tolist(), v.max(0).tolist()]

    def volume_ml(profile, top=None):
        p = np.asarray(profile)
        if top is not None:
            p = p[p[:, 0] <= top]
        return float(np.trapezoid(np.pi * p[:, 1] ** 2, p[:, 0]) * 1e6)

    files = {
        name: {"sha256": digest(DEST / name)}
        for name in [
            "teacup.glb",
            "teacup-collision.json",
            "saucer.glb",
            "saucer-collision.json",
            "teapot.glb",
            "teapot-collision.json",
            "teapot-water-shell.glb",
        ]
    }
    manifest = {
        "schema": "robobench.f1-teaware.v1",
        "source": {
            "file": str(SOURCE.relative_to(ASSETS)),
            "sha256": digest(SOURCE),
            **attribution,
        },
        "script": "scripts/assets/import-f1-teaware.py",
        "units": "metres, kilograms",
        "up_axis": "+Z",
        "uniform_scale_from_source_metres": scale,
        "scale_basis": f"teacup body outer diameter {CUP_DIAMETER_M * 1000:.0f} mm",
        "files": files,
        "teacup": {
            "origin": "body bounding-box center; handle toward +X",
            "frame": cup_frame,
            "bounds_m": bounds([body, handle]),
            "size_m": np.ptp(
                np.vstack([body.vertices, handle.vertices]), axis=0
            ).tolist(),
            "body_bounds_m": bounds([body]),
            "floor_m": floor,
            "rim_m": rim,
            "profile": profile.tolist(),
            "capacity_ml": volume_ml(profile),
            "handle_loop_center_m": handle_center.tolist(),
            "mass_kg": 0.12,
            "center_of_mass_m": cup_com,
            "inertia_kg_m2": cup_inertia,
            "collision_parts": len(cup_collision),
            "triangles": len(cup_visual.faces),
        },
        "saucer": {
            "origin": "bounding-box center",
            "frame": saucer_frame,
            "bounds_m": bounds([saucer]),
            "size_m": np.ptp(saucer.vertices, axis=0).tolist(),
            "top_surface_m": saucer_surface,
            "well_top_m": max(row[1] for row in saucer_well),
            "collision_parts": len(saucer_collision),
        },
        "teapot": {
            "origin": "body axis; center of full height; handle toward +X",
            "frame": pot_frame,
            "bounds_m": bounds([pbody, lid, spout, phandle]),
            "size_m": np.ptp(
                np.vstack([m.vertices for m in [pbody, lid, spout, phandle]]), axis=0
            ).tolist(),
            "floor_m": pfloor,
            "body_top_m": ptop,
            "profile": pprofile.tolist(),
            "body_capacity_ml": volume_ml(pprofile),
            "spout_outlet_m": outlet,
            "spout_outlet_radius_m": outlet_radius,
            "spout_bounds_m": bounds([spout]),
            "strainer": strainer,
            "handle_loop_center_m": phandle_center.tolist(),
            "handle_bounds_m": [handle_v.min(0).tolist(), handle_v.max(0).tolist()],
            "mass_kg": 0.42,
            "center_of_mass_m": pot_com,
            "inertia_kg_m2": pot_inertia,
            "collision_parts": len(pot_collision),
            "water_shell_triangles": len(shell.faces),
            "water_shell_note": "Particle-only shell. Source body wall behind the spout is closed; a 17 mm strainer opening with a wall liner is cut here only. Visual unchanged.",
        },
        "mass_note": "Estimated porcelain masses distributed over the visual surface; not weighed.",
        "collision_note": "Authored convex approximations separate from the visual; imported detail is not collision-qualified beyond these parts.",
        "license": attribution.get("license"),
    }
    (DEST / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    (DEST / "ATTRIBUTION.md").write_text(
        f"# {attribution.get('title')}\n\n"
        f"Author: {attribution.get('author')}\n\n"
        f"Source: {attribution.get('source')}\n\n"
        f"License: {attribution.get('license')}\n\n"
        "Changes: split into one teacup, one saucer and the teapot; rotated to Z-up and "
        f"uniformly scaled by {scale:.4f}; tray, other cups and flat tea surfaces omitted. "
        "Base-colour texture and UVs are retained; the specular extension is not exported. "
        "Separate convex collision, a water-only teapot shell with a strainer opening, and "
        "estimated mass properties were added. The original file is unchanged at "
        f"`{SOURCE.relative_to(ASSETS)}`.\n"
    )
    print(
        json.dumps(
            {
                "scale": scale,
                "teacup_size": manifest["teacup"]["size_m"],
                "teacup_capacity_ml": manifest["teacup"]["capacity_ml"],
                "teapot_size": manifest["teapot"]["size_m"],
                "teapot_capacity_ml": manifest["teapot"]["body_capacity_ml"],
                "saucer_size": manifest["saucer"]["size_m"],
                "strainer": strainer,
                "outlet": outlet,
                "parts": [
                    len(cup_collision),
                    len(saucer_collision),
                    len(pot_collision),
                ],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
