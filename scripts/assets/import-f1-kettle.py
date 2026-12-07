"""Import the Soviet kettle (Sketchfab, CC-BY-4.0) as the F1 L3 pouring vessel.

The source ships with its bail handle folded down beside the lid. The bail is
rotated upright about its hinge (the two ears) so that a top-down gripper can
pinch the bar over the lid; the mesh stays one rigid body (the hinge is not
simulated). The kettle is converted to Z-up and scaled uniformly by
``--scale`` (default 0.07: body 97 mm wide, bar centre 101 mm above the base).

Outputs in ``tasks/f1/kettle-v1/``:

* ``kettle.glb``: visual with the original UVs, base-colour texture reduced to
  2048 px, the spout tip opened (its flat cap dropped);
* ``kettle-collision.json``: rigid-only convex parts (body bands, lid, knob,
  spout pieces, bail bar and arms);
* ``kettle-water-shell.glb``: particle-only shell: a revolved cavity 1.4 mm
  inside the measured outer surface, closed at the floor and under the lid,
  whose spout opening lofts into one tube along the widened spout to the tip;
* ``manifest.json`` with the cavity profile, outlet, bail bar and mass data.

uv run --no-project --with trimesh --with scipy --with pillow \
  python scripts/assets/import-f1-kettle.py --overwrite
"""

import argparse
import hashlib
import importlib.util
import json
import struct
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
SOURCE = ASSETS / "tasks/f1/soviet_kettle.glb"
DEST = ASSETS / "tasks/f1/kettle-v1"
Y_TO_Z = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
WALL = 0.02  # source units: cavity offset inside the outer surface
CAVITY_FLOOR = 0.02
CAVITY_CEILING = 0.86  # under the lid seat; the lid closes the kettle
SPOUT_TIP_WIDENING = 2.0
MASS_KG = 0.10
"""Thin enamelled steel kettle at ~10 cm: estimated, not weighed."""


def load_helpers():
    spec = importlib.util.spec_from_file_location(
        "teaware", Path(__file__).with_name("import-f1-teaware.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def attribution():
    raw = SOURCE.read_bytes()
    length = struct.unpack_from("<I", raw, 12)[0]
    return json.loads(raw[20 : 20 + length])["asset"].get("extras", {})


def bounds_of(faces, mesh):
    v = mesh.vertices[np.unique(mesh.faces[faces])]
    return v.min(0), v.max(0)


def classify(mesh, parts):
    """Source frame (Y up): bail, spout, dropped pieces and the rest (body)."""
    groups = {"bail": [], "spout": [], "body": [], "dropped": []}
    corners = mesh.vertices[mesh.faces]
    # Welded to their neighbours, the flat cap on the spout tip and the hidden
    # disc inside the neck are dropped face by face: the cap closes the
    # outlet the water must leave through.
    cap = (corners[:, :, 1] > 0.885).all(1) & (corners[:, :, 0] < -0.9).all(1)
    disc = ((corners[:, :, 1] > 0.682) & (corners[:, :, 1] < 0.689)).all(1) & (
        np.hypot(corners[:, :, 0], corners[:, :, 2]) < 0.47
    ).all(1)
    # A separate plate sits inside the spout tip (a whistle insert); it would
    # wall off the water channel, so it is dropped with its own component.
    labels = trimesh.graph.connected_component_labels(
        mesh.face_adjacency, node_count=len(mesh.faces)
    )
    insert = np.zeros(len(mesh.faces), bool)
    for label in np.unique(labels):
        faces = np.flatnonzero(labels == label)
        lo, hi = bounds_of(faces, mesh)
        if len(faces) <= 100 and lo[0] > -1.08 and hi[0] < -0.8 and lo[1] > 0.7:
            if abs(lo[2]) < 0.04 and abs(hi[2]) < 0.04:
                insert[faces] = True
    dropped = np.flatnonzero(cap | disc | insert)
    print(f"dropped faces: cap {cap.sum()}, disc {disc.sum()}, insert {insert.sum()}")
    groups["dropped"].append(dropped)
    parts = [np.setdiff1d(faces, dropped) for faces in parts]
    parts = [faces for faces in parts if len(faces)]
    for faces in parts:
        lo, hi = bounds_of(faces, mesh)
        if lo[1] > 0.85 and lo[2] < -0.43 and hi[2] < 0.15:
            groups["bail"].append(faces)
        elif lo[0] < -0.75:
            # Welded, the spout shares vertices with the body: split by face
            # centre, the body surface being a 0.70 radius cylinder.
            centres = mesh.triangles_center[faces]
            groups["spout"].append(faces[centres[:, 0] < -0.715])
            groups["body"].append(faces[centres[:, 0] >= -0.715])
        else:
            groups["body"].append(faces)
    return groups


def stand_bail(mesh, bail_faces, pivot_y, pivot_z):
    """Rotate the folded bail 90 deg about the ear hinge (source X axis)."""
    used = np.unique(mesh.faces[np.concatenate(bail_faces)])
    v = mesh.vertices[used]
    y, z = v[:, 1] - pivot_y, v[:, 2] - pivot_z
    v[:, 1], v[:, 2] = pivot_y - z, pivot_z + y
    mesh.vertices[used] = v


def widen_spout(mesh, spout_faces, factor):
    """Inflate the spout section about its centreline, linearly to ``factor``
    at the tip (source frame). The source tip is 4.8 x 3.4 mm at 0.07 scale,
    which 3 mm SPH samples cannot pass; the base (shared with the body) is
    unchanged."""
    used = np.unique(mesh.faces[np.concatenate(spout_faces)])
    v = mesh.vertices[used]
    x0, x1 = -0.72, float(v[:, 0].min())
    t = np.clip((x0 - v[:, 0]) / (x0 - x1), 0.0, 1.0)
    # Section centre along the spout from the vertices themselves.
    bins = np.linspace(x1, x0, 12)
    centres = []
    for a, b in zip(bins[:-1], bins[1:]):
        sel = (v[:, 0] >= a) & (v[:, 0] < b)
        if sel.sum() >= 3:
            centres.append(
                [(a + b) / 2, *((v[sel, 1:].min(0) + v[sel, 1:].max(0)) / 2)]
            )
    centres = np.asarray(centres)
    cy = np.interp(v[:, 0], centres[:, 0], centres[:, 1])
    cz = np.interp(v[:, 0], centres[:, 0], centres[:, 2])
    f = 1 + (factor - 1) * t
    v[:, 1] = cy + (v[:, 1] - cy) * f
    v[:, 2] = cz + (v[:, 2] - cz) * f
    mesh.vertices[used] = v


def outer_profile(body, step=0.02):
    """Max radius of the body per height band (Z up, scaled)."""
    v = body.vertices
    r = np.hypot(v[:, 0], v[:, 1])
    rows = []
    for z0 in np.arange(0.0, CAVITY_CEILING * 1.0001, step):
        sel = (v[:, 2] >= z0) & (v[:, 2] < z0 + step)
        if sel.any():
            rows.append([z0 + step / 2, float(r[sel].max())])
    return np.asarray(rows)


def section_extent(spout, x):
    """Y/Z extent of the spout surface at plane x = const (Z-up frame)."""
    lines = spout.section(plane_origin=[x, 0, 0], plane_normal=[1, 0, 0])
    v = lines.vertices
    return v[:, 1].min(), v[:, 1].max(), v[:, 2].min(), v[:, 2].max()


def grid_faces(rows, cols, closed_cols=True, drop=None):
    faces = []
    for i in range(rows - 1):
        for j in range(cols if closed_cols else cols - 1):
            if drop is not None and drop(i, j):
                continue
            a = i * cols + j
            b = i * cols + (j + 1) % cols
            c = (i + 1) * cols + (j + 1) % cols
            d = (i + 1) * cols + j
            faces += [[a, b, c], [a, c, d]]
    return np.asarray(faces)


def cavity_shell(profile, hole, sectors=96):
    """Revolved cavity wall with floor and ceiling; cells inside ``hole`` dropped.

    ``hole`` = (z_center, half_height, half_width) of an ellipse on the wall
    around the -X direction (toward the spout), in arc length.
    """
    z = profile[:, 0]
    r = profile[:, 1]
    theta = np.arange(sectors) * 2 * np.pi / sectors
    verts = np.array(
        [[ri * np.cos(t), ri * np.sin(t), zi] for zi, ri in zip(z, r) for t in theta]
    )
    zc, hh, hw = hole

    def in_hole(i, j):
        # A cell is opened when its centre lies in the ellipse: a 3 mm SPH
        # sample needs a clear opening, and the liner tube seals the ragged
        # edge from inside.
        t = theta[j] + np.pi / sectors
        arc = 0.5 * (r[i] + r[i + 1]) * np.arctan2(np.sin(t - np.pi), np.cos(t - np.pi))
        zm = 0.5 * (z[i] + z[i + 1])
        return ((zm - zc) / hh) ** 2 + (arc / hw) ** 2 < 1

    wall = grid_faces(len(z), sectors, drop=in_hole)
    opened = {
        (i, j) for i in range(len(z) - 1) for j in range(sectors) if in_hole(i, j)
    }
    print(f"cavity wall cells opened for the spout: {len(opened)}")

    # Boundary cycle of the opened cells, walked edge by edge so that the
    # spout tube starts exactly on the staircase edge of the remaining wall:
    # a loop merely sorted by angle left notches that leaked (kettle8).
    def vid(i, j):
        return i * sectors + (j % sectors)

    edges = set()
    for i, j in opened:
        for (di, dj), (a, b) in [
            ((-1, 0), (vid(i, j), vid(i, j + 1))),
            ((1, 0), (vid(i + 1, j), vid(i + 1, j + 1))),
            ((0, -1), (vid(i, j), vid(i + 1, j))),
            ((0, 1), (vid(i, j + 1), vid(i + 1, j + 1))),
        ]:
            if (i + di, (j + dj) % sectors) not in opened:
                edges.add((a, b))
    adjacent = {}
    for a, b in edges:
        adjacent.setdefault(a, []).append(b)
        adjacent.setdefault(b, []).append(a)
    if any(len(v) != 2 for v in adjacent.values()):
        raise SystemExit("Spout opening boundary is not a single cycle")
    start = min(adjacent)
    loop, previous, current = [start], None, start
    while True:
        nxt = [k for k in adjacent[current] if k != previous]
        nxt = nxt[0] if previous is None else nxt[0]
        if nxt == start:
            break
        loop.append(nxt)
        previous, current = current, nxt
    loop = np.array(loop)
    lv = verts[loop]
    angle = np.arctan2(lv[:, 2] - zc, -lv[:, 1])
    if np.sum(np.diff(np.unwrap(angle))) < 0:
        loop = loop[::-1]
    floor_center = len(verts)
    verts = np.vstack([verts, [[0, 0, z[0]]], [[0, 0, z[-1]]]])
    ceiling_center = floor_center + 1
    caps = []
    for j in range(sectors):
        k = (j + 1) % sectors
        caps.append([floor_center, k, j])
        top = (len(z) - 1) * sectors
        caps.append([ceiling_center, top + j, top + k])
    return trimesh.Trimesh(verts, np.vstack([wall, caps]), process=False), loop


def spout_tube(cavity, loop, sections):
    """Loft the hole loop out along the spout: one open channel to the tip.

    ``sections`` rows are [x, centre_y, centre_z, half_y, half_z] along -X.
    Ring 0 is the loop itself, so the tube shares the wall's vertices and the
    water sees no seam, pocket or double wall anywhere along the channel.
    """
    verts = cavity.vertices.copy()
    lv = verts[loop]
    zc = lv[:, 2].mean()
    # Ring angles follow the loop's arc length, so the staircase loop maps
    # monotonically onto the elliptical rings without folds.
    step = np.linalg.norm(np.diff(np.vstack([lv, lv[:1]]), axis=0), axis=1)
    phi0 = np.arctan2(lv[0, 2] - zc, -lv[0, 1])
    phi = phi0 + 2 * np.pi * np.concatenate([[0.0], np.cumsum(step[:-1])]) / step.sum()
    rings = [loop]
    for x, cy, cz, hy, hz in sections:
        # phi measures from -Y (the loop's angle convention), so Y mirrors.
        ring = np.c_[np.full(len(phi), x), cy - hy * np.cos(phi), cz + hz * np.sin(phi)]
        rings.append(np.arange(len(verts), len(verts) + len(phi)))
        verts = np.vstack([verts, ring])
    faces = []
    n = len(phi)
    for a, b in zip(rings[:-1], rings[1:]):
        for k in range(n):
            faces += [
                [a[k], b[k], b[(k + 1) % n]],
                [a[k], b[(k + 1) % n], a[(k + 1) % n]],
            ]
    return trimesh.Trimesh(verts, np.vstack([cavity.faces, faces]), process=False)


def shell_mass(meshes, mass):
    """Thin-shell mass over the surface; returns COM and inertia about the COM."""
    combined = trimesh.util.concatenate(
        [trimesh.Trimesh(m.vertices, m.faces, process=False) for m in meshes]
    )
    area = combined.area_faces
    centers = combined.triangles_center
    weight = area / area.sum() * mass
    com = (weight @ centers) / mass
    d = centers - com
    second = np.einsum("i,ij->j", weight, d**2)
    tensor = np.diag(
        [second[1] + second[2], second[0] + second[2], second[0] + second[1]]
    )
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        tensor[i, j] = tensor[j, i] = -float(weight @ (d[:, i] * d[:, j]))
    return com.tolist(), tensor.tolist()


def pour_start_angle(profile, outlet, direction, volume_ml):
    """Tilt (deg) about the horizontal axis at which the cavity level reaches the outlet."""
    z, r = profile[:, 0], profile[:, 1]
    step = 0.002
    xy = np.arange(-r.max(), r.max(), step) + step / 2
    zz = np.arange(z[0], z[-1], step) + step / 2
    pts = np.stack(np.meshgrid(xy, xy, zz, indexing="ij"), -1).reshape(-1, 3)
    pts = pts[np.hypot(pts[:, 0], pts[:, 1]) < np.interp(pts[:, 2], z, r)]
    cell = step**3 * 1e6
    axis = np.cross([0, 0, 1.0], direction)
    for angle in np.arange(0.0, 90.0, 0.5):
        rot = trimesh.transformations.rotation_matrix(np.deg2rad(angle), axis)[:3, :3]
        tilted = pts @ rot.T
        lip = rot @ outlet
        below = (tilted[:, 2] < lip[2]).sum() * cell
        if below <= volume_ml:
            return float(angle)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=float, default=0.07)
    parser.add_argument("--water-ml", type=float, default=300.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if DEST.exists() and not args.overwrite:
        parser.error(f"{DEST} exists; pass --overwrite")
    DEST.mkdir(parents=True, exist_ok=True)
    helpers = load_helpers()
    scale = args.scale

    scene = trimesh.load(SOURCE, force="scene", process=False)
    mesh = scene.to_geometry()
    material = mesh.visual.material
    uv = mesh.visual.uv
    parts = helpers.components(mesh)
    groups = classify(mesh, parts)
    if len(groups["bail"]) < 3 or len(groups["spout"]) != 1:
        raise SystemExit(
            f"Unexpected split: {len(groups['bail'])} bail, {len(groups['spout'])} spout"
        )

    # Hinge: centre of the two ears (source frame).
    v = mesh.vertices
    ears = v[
        (v[:, 1] > 0.88)
        & (v[:, 1] < 0.96)
        & (np.abs(v[:, 0]) > 0.51)
        & (np.abs(v[:, 0]) < 0.6)
        & (np.abs(v[:, 2]) < 0.04)
    ]
    pivot_y, pivot_z = float(ears[:, 1].mean()), float(ears[:, 2].mean())
    stand_bail(mesh, groups["bail"], pivot_y, pivot_z)
    widen_spout(mesh, groups["spout"], SPOUT_TIP_WIDENING)

    # Z-up, scaled, origin on the body axis at the bottom of the base.
    mesh.vertices = mesh.vertices @ Y_TO_Z.T
    body_v = mesh.vertices[np.unique(mesh.faces[np.concatenate(groups["body"])])]
    centre = (body_v[:, :2].min(0) + body_v[:, :2].max(0)) / 2
    mesh.vertices[:, :2] -= centre
    mesh.vertices[:, 2] -= mesh.vertices[:, 2].min()
    mesh.vertices *= scale

    def sub(faces):
        return helpers.submesh(mesh, faces)

    body = sub(groups["body"])
    spout = sub(groups["spout"])
    bail = sub(groups["bail"])
    bail_v = bail.vertices
    bar_v = bail_v[bail_v[:, 2] > bail_v[:, 2].max() - 0.16 * scale]
    bar_lo, bar_hi = bar_v.min(0), bar_v.max(0)
    bar_center = ((bar_lo + bar_hi) / 2).tolist()
    bar_size = (bar_hi - bar_lo).tolist()
    body_top = float(body.vertices[:, 2].max())

    # Visual: original UVs, reduced base-colour texture, metal look.
    image = material.baseColorTexture
    if image is not None and max(image.size) > 2048:
        image = image.resize((2048, 2048))
    visual_material = trimesh.visual.material.PBRMaterial(
        name="kettle",
        baseColorTexture=image,
        metallicFactor=0.6,
        roughnessFactor=0.35,
        doubleSided=True,
    )
    keep = np.concatenate(groups["body"] + groups["spout"] + groups["bail"])
    used, inverse = np.unique(mesh.faces[keep], return_inverse=True)
    visual = trimesh.Trimesh(mesh.vertices[used], inverse.reshape(-1, 3), process=False)
    visual.visual = trimesh.visual.texture.TextureVisuals(
        uv=uv[used], material=visual_material
    )
    (DEST / "kettle.glb").write_bytes(visual.export(file_type="glb"))

    # Rigid collision: body bands, knob, spout pieces, bar and arms.
    profile_outer = outer_profile(body, step=0.02 * scale)
    profile_outer[:, 0] = profile_outer[:, 0]
    knob = body.vertices[
        (body.vertices[:, 2] > 0.95 * scale)
        & (np.hypot(body.vertices[:, 0], body.vertices[:, 1]) < 0.12 * scale)
    ]
    shell_body = helpers.clip(body, [0, 0, 0.95 * scale], [0, 0, -1])
    edges = np.array([0, 0.12, 0.35, 0.62, 0.72, 0.8, 0.87, 0.95]) * scale
    collision = helpers.solid_bands(shell_body, edges, collision_mode="rigid")
    collision.append(helpers.hull(knob, collision_mode="rigid"))
    for x0, x1 in [(-1.09, -0.95), (-0.95, -0.82), (-0.82, -0.66)]:
        piece = helpers.clip(
            helpers.clip(spout, [x0 * scale, 0, 0], [1, 0, 0]),
            [x1 * scale, 0, 0],
            [-1, 0, 0],
        )
        part = helpers.hull(piece.vertices, collision_mode="rigid")
        if part is not None:
            collision.append(part)
    collision.append(helpers.hull(bar_v, collision_mode="rigid"))
    for sign in [-1, 1]:
        arm = bail_v[(np.sign(bail_v[:, 0]) == sign) & (bail_v[:, 2] <= bar_lo[2])]
        collision.append(helpers.hull(arm, collision_mode="rigid"))
    collision = [p for p in collision if p is not None]
    (DEST / "kettle-collision.json").write_text(json.dumps({"parts": collision}))

    # Water shell: cavity inside the outer surface, one lofted channel along
    # the (widened) spout, open at the tip.
    z_rows = np.linspace(CAVITY_FLOOR, CAVITY_CEILING, 43) * scale
    r_out = np.interp(z_rows, profile_outer[:, 0], profile_outer[:, 1])
    r_in = r_out - WALL * scale
    profile = np.c_[z_rows, r_in, r_out]
    tip_x = float(spout.vertices[:, 0].min())
    xs = np.linspace(-0.735 * scale, tip_x + 0.006 * scale / 0.07, 10)
    sections = []
    for x in xs:
        y0, y1, z0, z1 = section_extent(spout, x)
        margin = 0.0006
        sections.append(
            [
                x,
                (y0 + y1) / 2,
                (z0 + z1) / 2,
                (y1 - y0) / 2 - margin,
                (z1 - z0) / 2 - margin,
            ]
        )
    sections = np.asarray(sections)
    hole_z, hole_hz, hole_hy = (
        sections[0, 2],
        sections[0, 4] * 0.9,
        sections[0, 3] * 0.9,
    )
    cavity, loop = cavity_shell(profile, (hole_z, hole_hz, hole_hy))
    shell = spout_tube(cavity, loop, sections)
    outlet_channel = sections[-1]
    (DEST / "kettle-water-shell.glb").write_bytes(shell.export(file_type="glb"))

    com, inertia = shell_mass([body, spout, bail], MASS_KG)
    # Outlet: the open end of the water channel at the spout tip.
    outlet = [
        float(outlet_channel[0]),
        float(outlet_channel[1]),
        float(outlet_channel[2]),
    ]
    outlet_radius = float(max(outlet_channel[3], outlet_channel[4]))
    capacity = float(np.trapezoid(np.pi * r_in**2, z_rows) * 1e6)
    start_angle = pour_start_angle(
        profile, np.asarray(outlet), [-1.0, 0, 0], args.water_ml
    )
    all_v = np.vstack([body.vertices, spout.vertices, bail.vertices])
    base = body.vertices[body.vertices[:, 2] < 0.004]
    files = {
        name: {"sha256": digest(DEST / name)}
        for name in ["kettle.glb", "kettle-collision.json", "kettle-water-shell.glb"]
    }
    info = attribution()
    manifest = {
        "schema": "robobench.f1-kettle.v1",
        "source": {
            "file": str(SOURCE.relative_to(ASSETS)),
            "sha256": digest(SOURCE),
            **info,
        },
        "script": "scripts/assets/import-f1-kettle.py",
        "units": "metres, kilograms",
        "up_axis": "+Z",
        "origin": "body axis at the bottom of the base; spout toward -X; bail bar along X",
        "uniform_scale_from_source": scale,
        "bail_note": "Source bail folded beside the lid; rotated 90 deg upright about the ear hinge and kept rigid with the body.",
        "spout_note": f"Spout section inflated about its centreline, linearly to {SPOUT_TIP_WIDENING}x at the tip, so the outlet passes 3 mm water samples; visual, collision and water shell share the widened spout.",
        "files": files,
        "bounds_m": [all_v.min(0).tolist(), all_v.max(0).tolist()],
        "size_m": np.ptp(all_v, axis=0).tolist(),
        "profile": profile.tolist(),
        "profile_note": "[z, inner radius, outer radius]; cavity wall 1.4 mm inside the measured outer surface, floor and lid-seat ceiling closed.",
        "capacity_ml": capacity,
        "rim_m": float(CAVITY_CEILING * scale),
        "body_top_m": body_top,
        "base_radius_m": float(np.hypot(base[:, 0], base[:, 1]).max())
        if len(base)
        else None,
        "spout_outlet_m": outlet,
        "spout_outlet_radius_m": outlet_radius,
        "spout_direction": [-1.0, 0.0, 0.0],
        "spout_channel_sections_m": sections.tolist(),
        "bail_bar_center_m": bar_center,
        "bail_bar_size_m": bar_size,
        "bail_bar_clearance_over_lid_m": float(bar_lo[2] - body_top),
        "recommended_water_ml": args.water_ml,
        "pour_start_angle_deg": start_angle,
        "mass_kg": MASS_KG,
        "center_of_mass_m": com,
        "inertia_kg_m2": inertia,
        "collision_parts": len(collision),
        "triangles": len(visual.faces),
        "water_shell_triangles": len(shell.faces),
        "mass_note": "Estimated thin-steel mass over the visual surface; not weighed.",
        "collision_note": "Authored convex approximations separate from the visual; the water shell is particle-only.",
        "license": info.get("license"),
    }
    (DEST / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    (DEST / "ATTRIBUTION.md").write_text(
        f"# {info.get('title')}\n\nAuthor: {info.get('author')}\n\nSource: {info.get('source')}\n\n"
        f"License: {info.get('license')}\n\nChanges: bail handle rotated upright about its hinge, "
        f"rotated to Z-up and uniformly scaled by {scale}; the spout section widened to {SPOUT_TIP_WIDENING}x at the tip; "
        "the spout tip cap, a whistle insert and a hidden disc were dropped; base-colour texture reduced to 2048 px and exported as a metallic PBR material "
        "(the specular-glossiness maps are not exported). Separate convex collision, a water-only "
        f"cavity shell and estimated mass properties were added. The original file is unchanged at "
        f"`{SOURCE.relative_to(ASSETS)}`.\n"
    )
    print(
        json.dumps(
            {
                k: manifest[k]
                for k in [
                    "size_m",
                    "capacity_ml",
                    "spout_outlet_m",
                    "bail_bar_center_m",
                    "bail_bar_size_m",
                    "bail_bar_clearance_over_lid_m",
                    "pour_start_angle_deg",
                    "center_of_mass_m",
                    "collision_parts",
                    "water_shell_triangles",
                ]
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
