"""Procedurally generate D3's inspection vessel pool with measured defects.

Parametric glazed mugs and deep small bowls, sized so the Piper gripper closes
across the body (<= 60 mm). Every
object is watertight lathe/sweep geometry with analytic UVs and baked PBR maps;
nothing is imported. Defects come from a seed and are measured on the final
mesh or texture; a sample that misses the D3 size floor is regenerated.

uv run --no-project --with manifold3d --with trimesh --with scipy --with pillow \
  --with opencv-python-headless --with networkx \
  python scripts/assets/generate-d3-vessels.py --output tasks/d3/vessels-v1
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import cv2
import manifold3d as mf
import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage
from scipy.spatial import ConvexHull, cKDTree

VERSION = "d3-vessels-v1"
TEX = 1024
BODY_V = (0.0, 0.78)
HANDLE_V = (0.80, 0.94)
FRACTURE_V = (0.955, 0.995)
PART = {"outer": 0, "rim": 1, "inner": 2, "foot": 3, "handle": 4, "fracture": 5}
# Minimum sizes from docs/sim-task-spec.md, D3 defect library.
SPEC = {
    "chip_chord_mm": 25.0,
    "crack_length_mm": 40.0,
    "crack_width_mm": 2.0,
    "stain_extent_mm": 15.0,
}

# Per split: every defect class, plus enough acceptable pieces for an all-good L3.
POOL = (
    [("mug", "none")] * 3
    + [
        ("mug", d)
        for d in ("chip", "handle_broken", "handle_missing", "crack", "stain")
    ]
    + [("bowl", "none")] * 3
    + [("bowl", d) for d in ("chip", "crack", "stain")]
)

# Twelve good items and eight independent examples of every defect per split.
POOL += [("mug", "none")] * 3 + [("bowl", "none")] * 3
POOL += [
    (kind, defect) for kind, defect in POOL[:14] if defect != "none" for _ in range(7)
]

GLAZES = {
    "white": (0.93, 0.92, 0.89),
    "cream": (0.91, 0.86, 0.76),
    "celadon": (0.76, 0.84, 0.76),
    "sky": (0.72, 0.81, 0.88),
    "oat": (0.86, 0.81, 0.72),
    "blush": (0.91, 0.80, 0.77),
}
BISQUE = np.array([0.78, 0.71, 0.61])


# --------------------------------------------------------------------- noise


def _hash(ix, iy, iz, seed):
    u = np.uint64
    h = ix.astype(u) * u(0x9E3779B185EBCA87)
    h ^= iy.astype(u) * u(0xC2B2AE3D27D4EB4F)
    h ^= iz.astype(u) * u(0x165667B19E3779F9)
    h ^= u((seed * 0x27D4EB2F165667C5) & 0xFFFFFFFFFFFFFFFF)
    h ^= h >> u(29)
    h *= u(0xBF58476D1CE4E5B9)
    h ^= h >> u(32)
    return (h >> u(40)).astype(np.float32) / np.float32(1 << 24)


def value_noise(p, freq, seed):
    """Seam-free 3D value noise in [0, 1]; ``freq`` is cycles per metre."""
    q = np.asarray(p, np.float64) * freq
    i = np.floor(q).astype(np.int64)
    f = (q - i).astype(np.float32)
    w = f * f * (3 - 2 * f)
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                c = _hash(i[..., 0] + dx, i[..., 1] + dy, i[..., 2] + dz, seed)
                wx = w[..., 0] if dx else 1 - w[..., 0]
                wy = w[..., 1] if dy else 1 - w[..., 1]
                wz = w[..., 2] if dz else 1 - w[..., 2]
                out = out + c * wx * wy * wz
    return out


def fbm(p, freq, seed, octaves=4):
    total, norm, amp = 0, 0, 1.0
    for k in range(octaves):
        total = total + amp * (value_noise(p, freq * 2**k, seed + 101 * k) - 0.5)
        norm += amp
        amp *= 0.5
    return 2 * total / norm


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ profiles


def arc(cr, cz, radius, a0, a1, n=10):
    a = np.linspace(math.radians(a0), math.radians(a1), n)
    return np.column_stack([cr + radius * np.cos(a), cz + radius * np.sin(a)])


def polyline(*pieces):
    pts = [np.asarray(pieces[0], float)]
    for piece in pieces[1:]:
        piece = np.asarray(piece, float)
        if np.allclose(piece[0], pts[-1][-1]):
            piece = piece[1:]
        pts.append(piece)
    return np.vstack(pts)


def resample(points, step):
    """Subdivide a polyline to at most ``step`` spacing, keeping every corner."""
    points = np.asarray(points, float)
    out = [points[0]]
    for a, b in zip(points[:-1], points[1:]):
        n = max(1, math.ceil(np.linalg.norm(b - a) / step))
        out.extend(a + (b - a) * (np.arange(1, n + 1)[:, None] / n))
    return np.asarray(out)


class Curve:
    """Arc-length parametrised (r, z) profile polyline."""

    def __init__(self, points):
        self.p = np.asarray(points, float)
        self.s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.p, axis=0), axis=1))]
        self.length = float(self.s[-1])

    def at(self, s):
        s = np.clip(s, 0, self.length)
        return np.column_stack(
            [np.interp(s, self.s, self.p[:, 0]), np.interp(s, self.s, self.p[:, 1])]
        )


def offset_inward(points, thickness):
    """Offset an upward-travelling outer wall to the inner wall."""
    p = np.asarray(points, float)
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    outward = np.column_stack([t[:, 1], -t[:, 0]])
    return p - thickness * outward


# ---------------------------------------------------------------- mesh build


def merge_vectors(positions):
    key = np.round(np.asarray(positions, float) / 1e-7).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    canonical = first[inverse.ravel()]
    moved = np.flatnonzero(canonical != np.arange(len(positions)))
    return moved.astype(np.uint32), canonical[moved].astype(np.uint32)


def to_manifold(props, faces):
    props = np.ascontiguousarray(props, np.float32)
    faces = np.asarray(faces, np.int64)
    key = np.round(props[:, :3].astype(float) / 1e-7).astype(np.int64)
    _, inverse = np.unique(key, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    corner = inverse[faces]
    keep = (
        (corner[:, 0] != corner[:, 1])
        & (corner[:, 1] != corner[:, 2])
        & (corner[:, 0] != corner[:, 2])
    )
    faces = faces[keep]
    # Consistent winding on the merged topology, then outward orientation.
    merged = trimesh.Trimesh(
        np.zeros((inverse.max() + 1, 3)), inverse[faces], process=False
    )
    merged.vertices[inverse] = props[:, :3]
    before = merged.faces.copy()
    trimesh.repair.fix_winding(merged)
    flipped = np.any(merged.faces != before, axis=1)
    faces[flipped] = faces[flipped][:, ::-1]
    v = props[:, :3].astype(float)
    a, b, c = v[faces[:, 0]], v[faces[:, 1]], v[faces[:, 2]]
    if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:
        faces = faces[:, ::-1]
    src, dst = merge_vectors(props[:, :3])
    mesh = mf.Mesh(
        vert_properties=props,
        tri_verts=np.ascontiguousarray(faces, np.uint32),
        merge_from_vert=src,
        merge_to_vert=dst,
    )
    result = mf.Manifold(mesh)
    if result.status() != mf.Error.NoError:
        raise RuntimeError(f"Generated geometry is not manifold: {result.status()}")
    return result


def lathe(segments, n_theta, v_range):
    """Revolve (points, part) profile segments that share their end points.

    Each vertex carries [x, y, z, u, v, part]. The seam and part borders are
    duplicated with distinct properties and merged back by position.
    """
    rows, seg_of = [], []
    s, prev = 0.0, None
    for index, (points, part) in enumerate(segments):
        for p in np.asarray(points, float):
            if prev is not None:
                s += float(np.linalg.norm(p - prev))
            rows.append((p[0], p[1], PART[part], s))
            seg_of.append(index)
            prev = p
    rows = np.asarray(rows)
    seg_of = np.asarray(seg_of)
    theta = np.linspace(0, 2 * np.pi, n_theta + 1)
    theta[-1] = 0.0
    r = rows[:, 0][:, None].repeat(n_theta + 1, 1)
    z = rows[:, 1][:, None].repeat(n_theta + 1, 1)
    x, y = r * np.cos(theta), r * np.sin(theta)
    xyz = np.stack([x, y, z], -1)
    u = np.linspace(0, 1, n_theta + 1)[None, :].repeat(len(rows), 0)
    v = v_range[0] + (v_range[1] - v_range[0]) * rows[:, 3] / rows[-1, 3]
    v = v[:, None].repeat(n_theta + 1, 1)
    part = rows[:, 2][:, None].repeat(n_theta + 1, 1)
    props = np.concatenate([xyz, u[..., None], v[..., None], part[..., None]], -1)
    index = np.arange(props.shape[0] * props.shape[1]).reshape(props.shape[:2])
    faces = []
    for i in range(len(rows) - 1):
        if seg_of[i] != seg_of[i + 1]:
            continue
        a, b = index[i, :-1], index[i, 1:]
        c, d = index[i + 1, 1:], index[i + 1, :-1]
        faces.append(np.column_stack([a, b, c]))
        faces.append(np.column_stack([a, c, d]))
    return props.reshape(-1, 6), np.vstack(faces)


def bezier(p0, p1, p2, p3, t):
    t = np.asarray(t)[:, None]
    return (
        (1 - t) ** 3 * p0
        + 3 * (1 - t) ** 2 * t * p1
        + 3 * (1 - t) * t**2 * p2
        + t**3 * p3
    )


def sweep(curve, t0, t1, half_width, half_thick, caps, rng, n_ring=40, step=0.0012):
    """Elliptic tube along a planar (xz) curve; caps: 'hidden' or 'fracture'."""
    dense = np.linspace(0, 1, 800)
    pts = curve(dense)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    total = length[-1]
    n = max(4, math.ceil((t1 - t0) * total / step))
    t = np.linspace(t0, t1, n + 1)
    c = curve(t)
    tangent = np.gradient(c, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    side = np.array([0.0, 1.0, 0.0])
    normal = np.cross(side, tangent)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    phi = np.linspace(0, 2 * np.pi, n_ring + 1)
    phi[-1] = 0
    ring = (
        c[:, None, :]
        + half_thick * np.cos(phi)[None, :, None] * normal[:, None, :]
        + half_width * np.sin(phi)[None, :, None] * side[None, None, :]
    )
    arc_u = np.interp(t, dense, length) / total
    u = arc_u[:, None].repeat(n_ring + 1, 1)
    v = HANDLE_V[0] + (HANDLE_V[1] - HANDLE_V[0]) * np.linspace(0, 1, n_ring + 1)
    v = v[None, :].repeat(len(t), 0)
    props = np.concatenate(
        [ring, u[..., None], v[..., None], np.full(u.shape + (1,), PART["handle"])], -1
    ).reshape(-1, 6)
    index = np.arange(len(t) * (n_ring + 1)).reshape(len(t), n_ring + 1)
    faces = []
    for i in range(len(t) - 1):
        a, b = index[i, :-1], index[i, 1:]
        cc, d = index[i + 1, 1:], index[i + 1, :-1]
        faces += [np.column_stack([a, cc, b]), np.column_stack([a, d, cc])]
    props = list(props)
    faces = list(np.vstack(faces))
    for end, kind in zip((0, -1), caps):
        base = len(props)
        sign = -1 if end == 0 else 1
        axis = tangent[end] * sign
        ring_pts = ring[end, :-1]
        if kind == "fracture":
            # Jagged break: ring and two inner loops pushed along the tangent.
            # Low-order harmonics give a faceted, not spiky, conchoidal break.
            ang = np.linspace(0, 2 * np.pi, n_ring, endpoint=False)
            tilt = rng.normal(0, 1, 2)

            def surface(scale):
                wave = sum(
                    rng.normal(0, 0.0007 / k) * np.cos(k * ang + rng.uniform(0, 6.3))
                    for k in (2, 3, 5)
                )
                return (
                    0.0013 * scale * (tilt[0] * np.cos(ang) + tilt[1] * np.sin(ang))
                    + wave
                )

            loops = [ring_pts]
            for scale in (0.66, 0.3):
                inner = c[end] + (ring_pts - c[end]) * scale
                loops.append(inner + axis * surface(scale)[:, None])
            centre = c[end] + axis * rng.uniform(-0.0008, 0.0008)
            fracture_uv = lambda p: [  # noqa: E731
                0.1 + (8 * (p[0] + p[2])) % 0.8,
                FRACTURE_V[0] + 0.03 * ((p[1] * 40) % 1),
                PART["fracture"],
            ]
            ids = []
            for loop in loops:
                ids.append(len(props))
                props.extend([*q, *fracture_uv(q)] for q in loop)
            props.append([*centre, *fracture_uv(centre)])
            centre_id = len(props) - 1
            m = n_ring
            for k in range(len(loops) - 1):
                for j in range(m):
                    a, b = ids[k] + j, ids[k] + (j + 1) % m
                    cc, d = ids[k + 1] + (j + 1) % m, ids[k + 1] + j
                    faces += [[a, b, cc], [a, cc, d]]
            for j in range(m):
                faces.append([ids[-1] + j, ids[-1] + (j + 1) % m, centre_id])
        else:
            props.extend([*q, 0.5, HANDLE_V[0], PART["handle"]] for q in ring_pts)
            props.append([*c[end], 0.5, HANDLE_V[0], PART["handle"]])
            for j in range(n_ring):
                faces.append([base + j, base + (j + 1) % n_ring, base + n_ring])
        del base
    return np.asarray(props, float), np.asarray(faces)


def manifold_arrays(manifold):
    mesh = manifold.to_mesh()
    props = np.asarray(mesh.vert_properties, float)
    faces = np.asarray(mesh.tri_verts, np.int64)
    return props, faces


# ------------------------------------------------------------ vessel shapes


def mug_profile(R, H, t=0.0045, tb=0.007):
    foot = polyline(
        [(0, 0.0015), (R - 0.008, 0.0015), (R - 0.0065, 0), (R - 0.0035, 0)]
    )
    outer = polyline(arc(R - 0.0035, 0.0035, 0.0035, -90, 0, 8), [(R, H - t / 2)])
    rim = arc(R - t / 2, H - t / 2, t / 2, 0, 180, 13)
    inner = polyline(
        [(R - t, H - t / 2), (R - t, tb + 0.006)],
        arc(R - t - 0.006, tb + 0.006, 0.006, 0, -90, 8),
        [(0, tb)],
    )
    return [(foot, "foot"), (outer, "outer"), (rim, "rim"), (inner, "inner")], {
        "outer": outer,
        "rim": rim,
        "inner": inner,
        "wall": t,
        "rim_z": H,
        "outer_r": R,
    }


def bowl_profile(R, H, Rf, t=0.004):
    foot = polyline([(0, 0.0025), (Rf - 0.004, 0.0025), (Rf - 0.003, 0), (Rf, 0)])
    phi = np.linspace(0, np.pi / 2, 40)
    top = H - t / 2
    wall = np.column_stack(
        [
            Rf + 0.0015 + (R - Rf - 0.0015) * np.sin(phi),
            0.004 + (top - 0.004) * (1 - np.cos(phi)),
        ]
    )
    outer = polyline([(Rf, 0)], wall)
    rim = arc(R - t / 2, top, t / 2, 0, 180, 13)
    inner_wall = offset_inward(wall, t)[::-1]
    inner_wall[0] = rim[-1]
    inner = polyline(inner_wall, [(0, inner_wall[-1, 1])])
    return [(foot, "foot"), (outer, "outer"), (rim, "rim"), (inner, "inner")], {
        "outer": outer,
        "rim": rim,
        "inner": inner,
        "wall": t,
        "rim_z": H,
        "outer_r": R,
    }


def resampled(segments, step):
    return [(resample(p, step), part) for p, part in segments]


# ------------------------------------------------------------ defect geometry


def chip(body, info, rng, azimuth, target_chord):
    """Subtract a noise-warped ellipsoid through the rim; measure the result."""
    t, R, H = info["wall"], info["outer_r"], info["rim_z"]
    depth = rng.uniform(0.008, 0.013)
    a = target_chord / 2 * 1.02
    # The rim curves away from a straight tangent axis; widen radially by that
    # sagitta so the ellipsoid's ends still cut through the whole wall.
    sagitta = R - math.sqrt(max(R**2 - (target_chord / 2) ** 2, 0.0))
    b = t * rng.uniform(1.4, 1.9) + 1.5 * sagitta
    c = depth / 0.78
    seed = int(rng.integers(1 << 30))
    local = mf.Manifold.sphere(1.0, 96)

    def warp(p):
        p = np.asarray(p, float)
        k = 1 + 0.16 * fbm(p * 0.03, 60, seed, 3)[:, None]
        return p * k

    local = local.warp_batch(warp).scale([a, b, c])
    radial = np.array([math.cos(azimuth), math.sin(azimuth), 0])
    tangent = np.array([-math.sin(azimuth), math.cos(azimuth), 0])
    tilt = rng.uniform(-0.25, 0.25)
    frame = np.column_stack([tangent, radial, [0, 0, 1]])
    frame = frame @ np.array(
        [
            [1, 0, 0],
            [0, math.cos(tilt), -math.sin(tilt)],
            [0, math.sin(tilt), math.cos(tilt)],
        ]
    )
    centre = (R - t / 2 + 0.35 * t - sagitta / 2) * radial + [0, 0, H + 0.22 * c]
    affine = np.zeros((3, 4))
    affine[:, :3] = frame
    affine[:, 3] = centre
    cutter = local.transform(affine)

    def mark(p, _old):
        return [
            float(np.clip(0.5 + 12 * (p[0] + p[1]), 0.02, 0.98)),
            float(np.clip(FRACTURE_V[0] + 0.5 * (p[2] - H + 0.02), *FRACTURE_V)),
            PART["fracture"],
        ]

    cutter = cutter.set_properties(3, mark)
    chipped = body - cutter
    removed = body ^ cutter
    # Chord: largest angular gap of the wall cross-section 1 mm below the rim.
    polygons = chipped.slice(H - 0.001).to_polygons()
    pts = np.vstack(polygons)
    ang = np.sort(np.mod(np.arctan2(pts[:, 1], pts[:, 0]), 2 * np.pi))
    gaps = np.diff(np.r_[ang, ang[0] + 2 * np.pi])
    gap = float(gaps.max())
    props, faces = manifold_arrays(chipped)
    frac = props[faces[np.round(props[faces[:, 0], 5]) == PART["fracture"]].ravel()]
    measured = {
        "chord_mm": 2 * R * math.sin(gap / 2) * 1000,
        "depth_below_rim_mm": (H - float(frac[:, 2].min())) * 1000,
        "removed_volume_mm3": removed.volume() * 1e9,
        "azimuth_deg": math.degrees(azimuth) % 360,
    }
    return chipped, removed, measured


def crease_normals(V, F, angle=38.0):
    """Per-corner normals averaged only across faces within ``angle`` degrees."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(b - a, c - a)
    area = np.linalg.norm(fn, axis=1)
    fn = fn / np.maximum(area, 1e-20)[:, None]
    key = np.round(V / 1e-7).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    corner_v = inv[F].ravel()
    corner_f = np.repeat(np.arange(len(F)), 3)
    order = np.argsort(corner_v, kind="stable")
    cv, cf = corner_v[order], corner_f[order]
    starts = np.flatnonzero(np.r_[True, cv[1:] != cv[:-1]])
    counts = np.diff(np.r_[starts, len(cv)])
    valence = np.zeros(inv.max() + 1, int)
    valence[cv[starts]] = counts
    start_of = np.zeros(inv.max() + 1, int)
    start_of[cv[starts]] = starts
    cos_limit = math.cos(math.radians(angle))
    normals = np.zeros((len(F) * 3, 3))
    corner_valence = valence[corner_v]
    for k in np.unique(corner_valence):
        sel = np.flatnonzero(corner_valence == k)
        nb = cf[start_of[corner_v[sel]][:, None] + np.arange(k)[None, :]]
        dots = np.einsum("nkj,nj->nk", fn[nb], fn[corner_f[sel]])
        w = np.where(dots >= cos_limit, area[nb], 0)
        normals[sel] = np.einsum("nk,nkj->nj", w, fn[nb])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
    return normals.reshape(len(F), 3, 3)


def export_arrays(V, UV, F):
    """Per-corner normals, then re-index identical corners."""
    N = crease_normals(V, F)
    corner = np.concatenate(
        [V[F].reshape(-1, 3), N.reshape(-1, 3), UV[F].reshape(-1, 2)], 1
    )
    key = np.round(corner / np.r_[[1e-7] * 3, [1e-4] * 3, [1e-6] * 2]).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    rows = corner[first]
    return rows[:, :3], rows[:, 3:6], rows[:, 6:8], inverse.ravel().reshape(-1, 3)


# ---------------------------------------------------------------- texturing


class Atlas:
    """Texel -> surface position/part map, with padding for mip and seam safety."""

    def __init__(self, V, UV, F, part, size=TEX):
        self.size = size
        tri = np.full((size, size), -1, np.int32)
        pix = np.column_stack([UV[:, 0] * size - 0.5, (1 - UV[:, 1]) * size - 0.5])
        fixed = np.round(pix * 16).astype(np.int32)
        for k in np.flatnonzero(part != PART["fracture"]):
            cv2.fillConvexPoly(tri, fixed[F[k]], int(k), cv2.LINE_8, 4)
        self.valid = tri >= 0
        rows, cols = np.nonzero(self.valid)
        t = tri[rows, cols]
        p0, p1, p2 = pix[F[t, 0]], pix[F[t, 1]], pix[F[t, 2]]
        q = np.column_stack([cols, rows]).astype(float)
        d = (p1[:, 1] - p2[:, 1]) * (p0[:, 0] - p2[:, 0]) + (p2[:, 0] - p1[:, 0]) * (
            p0[:, 1] - p2[:, 1]
        )
        d = np.where(np.abs(d) < 1e-12, 1e-12, d)
        l0 = (
            (p1[:, 1] - p2[:, 1]) * (q[:, 0] - p2[:, 0])
            + (p2[:, 0] - p1[:, 0]) * (q[:, 1] - p2[:, 1])
        ) / d
        l1 = (
            (p2[:, 1] - p0[:, 1]) * (q[:, 0] - p2[:, 0])
            + (p0[:, 0] - p2[:, 0]) * (q[:, 1] - p2[:, 1])
        ) / d
        bary = np.clip(np.column_stack([l0, l1, 1 - l0 - l1]), 0, 1)
        bary /= bary.sum(1, keepdims=True)
        pos = np.einsum("nk,nkj->nj", bary, V[F[t]])
        P = np.zeros((size, size, 3), np.float32)
        P[rows, cols] = pos
        partmap = np.full((size, size), -1, np.int16)
        partmap[rows, cols] = part[t]
        _, (ir, ic) = ndimage.distance_transform_edt(~self.valid, return_indices=True)
        self.P = P[ir, ic]
        self.part = partmap[ir, ic]
        dc = np.linalg.norm(np.gradient(self.P, axis=1), axis=-1)
        dr = np.linalg.norm(np.gradient(self.P, axis=0), axis=-1)
        med = np.median(dc[self.valid]), np.median(dr[self.valid])
        self.dc = np.clip(dc, med[0] * 0.2, med[0] * 3)
        self.dr = np.clip(dr, med[1] * 0.2, med[1] * 3)
        self.texel_area = self.dc * self.dr

    def normal_map(self, height):
        dhdc = np.gradient(height, axis=1) / self.dc
        dhdy = -np.gradient(height, axis=0) / self.dr
        n = np.stack([-dhdc, -dhdy, np.ones_like(height)], -1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        return n


def surface_walk(curve, s0, theta0, length, heading, rng, direction=-1, step=0.0002):
    """Random walk on a surface of revolution in (horizontal arc, profile s)."""
    pts, s_list, s, theta, h = [], [], s0, theta0, heading
    target = heading
    travelled = 0.0
    while travelled < length:
        r, z = curve.at([s])[0]
        pts.append((r * math.cos(theta), r * math.sin(theta), z))
        s_list.append(s)
        h += rng.normal(0, 0.09) + 0.05 * (target - h)
        if rng.random() < 0.004:
            target = heading + rng.uniform(-0.6, 0.6)
        ds = direction * step * math.cos(h)
        s_next = s + ds
        if not 0.002 < s_next < curve.length - 0.0002:
            break
        theta += step * math.sin(h) / max(r, 1e-3)
        s = s_next
        travelled += step
    return np.asarray(pts), travelled, np.asarray(s_list)


def crack_points(info, rng, azimuth):
    """Outer-wall random walk, across the rim, continued down the inside wall.

    Short walls (bowls) reach the length floor only with the inside run, which
    is the same through-crack seen from both faces.
    """
    outer, rim, inner = Curve(info["outer"]), Curve(info["rim"]), Curve(info["inner"])
    length = rng.uniform(44, 58) / 1000
    width = rng.uniform(2.1, 2.7) / 1000
    main, outside, main_s = surface_walk(
        outer, outer.length - 0.0003, azimuth, length, rng.uniform(-0.35, 0.35), rng
    )
    w_main = width * (1 + 0.14 * np.sin(np.linspace(0, rng.uniform(6, 14), len(main))))
    pieces = [(main, w_main)]
    rim_pts = rim.at(np.linspace(0, rim.length, 40))
    rim_xyz = np.column_stack(
        [
            rim_pts[:, 0] * math.cos(azimuth),
            rim_pts[:, 0] * math.sin(azimuth),
            rim_pts[:, 1],
        ]
    )
    pieces.append((rim_xyz, np.full(len(rim_xyz), width)))
    inside_target = max(rng.uniform(8, 14) / 1000, length - outside)
    inside, inside_len, _ = surface_walk(
        inner, 0.0025, azimuth, inside_target, rng.uniform(-0.3, 0.3), rng, 1
    )
    through = inside_target > 0.015
    if len(inside):
        pieces.append((inside, np.full(len(inside), width if through else width * 0.6)))
    for _ in range(int(rng.integers(1, 3))):
        k = int(rng.integers(len(main) // 4, max(len(main) // 4 + 1, len(main) - 10)))
        p = main[k]
        branch, _, _ = surface_walk(
            outer,
            main_s[k],
            math.atan2(p[1], p[0]),
            rng.uniform(5, 12) / 1000,
            rng.choice([-1, 1]) * rng.uniform(0.6, 1.1),
            rng,
        )
        if len(branch):
            pieces.append((branch, np.linspace(0.55, 0.25, len(branch)) * width))
    return pieces, {
        "main_length_mm": (outside + rim.length + (inside_len if through else 0))
        * 1000,
        "outside_length_mm": outside * 1000,
        "inside_length_mm": inside_len * 1000,
        "min_width_mm": float(min(w_main.min(), width if through else width) * 1000),
        "azimuth_deg": math.degrees(azimuth) % 360,
        "through_rim_to_inside": True,
    }


def pca_extent(points):
    centred = points - points.mean(0)
    _, _, vt = np.linalg.svd(
        centred[:: max(1, len(centred) // 20000)], full_matrices=False
    )
    proj = centred @ vt[:2].T
    return np.ptp(proj, axis=0)


def ceramic_textures(atlas, spec, rng, seed):
    P, part, valid = atlas.P, atlas.part, atlas.valid
    outer_c = np.array(GLAZES[spec["glaze"]])
    inner_c = np.array(GLAZES[spec["inner_glaze"]])
    color = np.zeros(P.shape, np.float32)
    outerlike = np.isin(part, [PART["outer"], PART["handle"]])
    color[outerlike] = outer_c
    color[part == PART["inner"]] = inner_c
    color[part == PART["rim"]] = 0.75 * outer_c + 0.25 * BISQUE
    color[part == PART["foot"]] = BISQUE
    low = fbm(P, 45, seed + 1, 3)[..., None]
    color *= 1 + 0.035 * low
    if spec.get("speckle"):
        speck = value_noise(P, 1800, seed + 2) > 0.992
        color[speck] = color[speck] * 0.45 + np.array([0.20, 0.16, 0.12]) * 0.55
    rough = np.where(part == PART["foot"], 0.86, spec["roughness"]).astype(np.float32)
    rough += 0.035 * fbm(P, 90, seed + 3, 2)
    height = 6e-6 * fbm(P, 1400, seed + 4, 2)
    height = np.where(part == PART["foot"], 2.5e-5 * fbm(P, 3000, seed + 5, 2), height)
    measured = {}
    if spec["defect"] == "crack":
        pieces, measured = spec["crack"]
        pts = np.vstack([p for p, _ in pieces])
        widths = np.concatenate([w for _, w in pieces])
        tree = cKDTree(pts)
        lo, hi = pts.min(0) - 0.004, pts.max(0) + 0.004
        near = np.all((P >= lo) & (P <= hi), -1) & np.isin(
            part, [PART["outer"], PART["rim"], PART["inner"]]
        )
        rr, cc = np.nonzero(near)
        dist, idx = tree.query(P[rr, cc], distance_upper_bound=0.004)
        ok = np.isfinite(dist)
        rr, cc, dist, idx = rr[ok], cc[ok], dist[ok], idx[ok]
        half = widths[idx] / 2
        jag = 1 + 0.25 * fbm(P[rr, cc], 2500, seed + 6, 2)
        x = dist / (half * jag)
        core = smoothstep(1.0, 0.55, x)
        halo = 0.18 * smoothstep(1.8, 1.0, x) * (1 - core)
        crack_col = np.array([0.23, 0.19, 0.16])
        color[rr, cc] = (
            color[rr, cc] * (1 - 0.88 * core - halo)[:, None]
            + crack_col * (0.88 * core)[:, None]
        )
        rough[rr, cc] = np.maximum(
            rough[rr, cc], 0.75 * core + rough[rr, cc] * (1 - core)
        )
        height[rr, cc] -= 2.5e-4 * np.clip(1 - x, 0, 1)
        mask = np.zeros(valid.shape, bool)
        mask[rr[core > 0.5], cc[core > 0.5]] = True
        mask &= valid
        measured["mask_area_mm2"] = float(atlas.texel_area[mask].sum() * 1e6)
    if spec["defect"] == "stain":
        centre, radius, drip = spec["stain"]
        rel = P - centre
        aniso = np.sqrt(
            rel[..., 0] ** 2
            + rel[..., 1] ** 2
            + (rel[..., 2] * np.where(rel[..., 2] > 0, 1.0, 1 / drip)) ** 2
        )
        wobble = 0.22 * fbm(P, 160, seed + 7, 4)
        d = aniso / radius + wobble
        m = smoothstep(1.02, 0.9, d) * (part == PART["outer"])
        ring = np.exp(-(((d - 0.95) / 0.035) ** 2)) * (part == PART["outer"])
        tint = np.array([0.60, 0.40, 0.22])
        mottle = 0.72 + 0.28 * fbm(P, 700, seed + 8, 2)
        alpha = (0.78 * m * mottle)[..., None]
        color = (
            color
            * (1 - alpha + alpha * tint)
            * (1 - 0.35 * ring[..., None] * (1 - tint))
        )
        rough = rough + 0.22 * m
        mask = (m > 0.5) & valid
        pts = P[mask]
        ext = pca_extent(pts)
        measured = {
            "area_mm2": float(atlas.texel_area[mask].sum() * 1e6),
            "major_extent_mm": float(max(ext) * 1000),
            "minor_extent_mm": float(min(ext) * 1000),
            "centre_m": np.round(centre, 5).tolist(),
            "drip_elongation": drip,
        }
    fr = (np.arange(atlas.size)[:, None] / atlas.size)[::-1]
    strip = ((fr >= FRACTURE_V[0] - 0.003) & (fr <= FRACTURE_V[1] + 0.003)).repeat(
        atlas.size, 1
    )
    grain = 1 + 0.05 * np.random.default_rng(seed).standard_normal(strip.sum())
    color[strip] = np.array([0.84, 0.79, 0.71])[None, :] * grain[:, None]
    rough[strip] = 0.92
    height[strip] = 0
    normal = atlas.normal_map(height)
    return color, np.clip(rough, 0.04, 1), np.zeros_like(rough), normal, measured


def encode(color, rough, metallic, normal):
    base = Image.fromarray((np.clip(color, 0, 1) * 255 + 0.5).astype(np.uint8))
    mr = np.stack([np.ones_like(rough), rough, metallic], -1)
    mr = Image.fromarray((np.clip(mr, 0, 1) * 255 + 0.5).astype(np.uint8))
    nrm = Image.fromarray(((normal * 0.5 + 0.5) * 255 + 0.5).astype(np.uint8))
    return base, mr, nrm


# ------------------------------------------------------------------ collision


def hull_manifold(points):
    return mf.Manifold.hull_points(np.ascontiguousarray(points, np.float32))


def covered_fraction(region, hulls):
    if region is None or region.volume() <= 0:
        return None
    union = mf.Manifold.batch_boolean([hull_manifold(h) for h in hulls], mf.OpType.Add)
    return float((region ^ union).volume() / region.volume())


# --------------------------------------------------------------------- items


def pick_glaze(rng):
    names = list(GLAZES)
    outer = names[int(rng.integers(len(names)))]
    inner = outer if rng.random() < 0.5 else ("white" if outer != "white" else "cream")
    return outer, inner


def _prism(points, a0, a1, z0, z1):
    """8-corner wall block with flat faces, spanning the sector's inner/outer
    radius at both band heights. Flat faces give stable multi-point contacts;
    raw lathe vertices formed thousands of tiny facets whose contact point hopped
    between facets and spiked the finger force past the protective limit."""
    r = np.linalg.norm(points[:, :2], axis=1)
    corners = []
    for z in (z0, z1):
        near = np.abs(points[:, 2] - z) <= np.abs(points[:, 2] - z).min() + 1e-4
        for radius in (r[near].min(), r[near].max()):
            # Outer corners on the chord would cut inside the round wall; push
            # them out so the flat face is tangent at mid-sector instead.
            scale = 1 / np.cos((a1 - a0) / 2) if radius == r[near].max() else 1.0
            for a in (a0, a1):
                corners.append(
                    [radius * scale * np.cos(a), radius * scale * np.sin(a), z]
                )
    return np.asarray(corners)


def compact_hulls(V, part, sectors, bands, base_top, finger_zones=()):
    """One base hull plus sector x band wall prisms.

    ``finger_zones`` (centre azimuth, half width) become one full-height prism:
    a finger touching two adjacent pieces drew equal and opposite ~25 N
    internal forces (net ~5 N) that the per-point contact sum read as a crash.
    """
    out = []
    base = V[V[:, 2] <= base_top]
    out.append(("body", base))
    theta = np.mod(np.arctan2(V[:, 1], V[:, 0]), 2 * np.pi)
    pieces = []
    zone_mask = np.zeros(len(V), bool)
    for centre, half in finger_zones:
        d = np.abs(np.angle(np.exp(1j * (theta - centre))))
        in_zone = d <= half + 1e-6
        zone_mask |= d < half - 1e-6
        pieces.append(
            (centre - half, centre + half, in_zone, [(bands[0][0], bands[-1][1])])
        )
    width = 2 * np.pi / sectors
    for k in range(sectors):
        a0, a1 = k * width, (k + 1) * width
        d = np.abs(np.angle(np.exp(1j * (theta - (k + 0.5) * width))))
        in_sector = (d <= width / 2 + 1e-6) & ~zone_mask
        mid = (k + 0.5) * width
        if any(abs(np.angle(np.exp(1j * (mid - c)))) < h for c, h in finger_zones):
            continue
        pieces.append((a0, a1, in_sector, bands))
    for a0, a1, mask, piece_bands in pieces:
        for z0, z1 in piece_bands:
            sel = mask & (V[:, 2] >= z0 - 0.0004) & (V[:, 2] <= z1 + 0.0004)
            pts = V[sel]
            if len(pts) < 8:
                continue
            top = pts[:, 2].max()
            # A chip leaves the rim height uneven across the piece's columns:
            # keep the exact hull there so collision keeps the missing piece.
            cols = np.round(np.mod(np.arctan2(pts[:, 1], pts[:, 0]), 2 * np.pi) / 0.01)
            tops = [pts[cols == c][:, 2].max() for c in np.unique(cols)]
            if max(tops) - min(tops) > 0.002:
                out.append(("body", pts))
            else:
                out.append(
                    (
                        "body",
                        _prism(pts, a0, a1, max(z0, pts[:, 2].min()), min(z1, top)),
                    )
                )
    return out


def handle_hulls(pieces, parts_per_piece):
    out = []
    for hv, t in pieces:
        for chunk in np.array_split(np.argsort(t), parts_per_piece):
            out.append(("handle", hv[chunk]))
    return out


def convex_json(named_points, origin):
    result = []
    for name, pts in named_points:
        if len(pts) < 8:
            continue
        hull = trimesh.Trimesh(pts - origin, ConvexHull(pts).simplices, process=False)
        hull = hull.convex_hull
        result.append(
            {
                "shape": "convex",
                "part": name,
                "vertices": np.round(hull.vertices, 6).tolist(),
                "faces": hull.faces.tolist(),
            }
        )
    return result


def build_item(split, index, kind, defect, seed):
    rng = np.random.default_rng([seed, 0 if split == "train" else 1, index])
    tex_seed = int(rng.integers(1 << 30))
    record = {
        "id": f"{split}-{index:02d}-{kind}-{defect}",
        "kind": kind,
        "defect": defect,
    }
    handle = []
    measured = {}
    view = {"azimuth_deg": 55.0 if kind == "mug" else 200.0, "elevation_deg": 28.0}
    step = 0.0008
    glaze, inner = pick_glaze(rng)
    spec = {
        "glaze": glaze,
        "inner_glaze": inner,
        "speckle": bool(rng.random() < 0.4),
        "roughness": float(rng.uniform(0.12, 0.24)),
        "defect": defect,
    }
    # Graspable across the body: the jaw opens to 70 mm and needs <= 60 mm width.
    if kind == "mug":
        R, H = rng.uniform(0.0265, 0.0285), rng.uniform(0.062, 0.072)
        segs, info = mug_profile(R, H, t=0.0035, tb=0.005)
    else:
        # A deep small bowl: a 30-36 mm bowl left the tilted finger tips on the
        # table and its flared wall wedged the jaw; here the wall is within a
        # few degrees of vertical 8 mm under the rim.
        R, H = rng.uniform(0.0270, 0.0290), rng.uniform(0.042, 0.048)
        segs, info = bowl_profile(R, H, R * rng.uniform(0.60, 0.66), t=0.003)
    props, faces = lathe(resampled(segs, step), 192, BODY_V)
    body = to_manifold(props, faces)
    removed = None
    # The handle sits at azimuth 0; body defects stay clear of it. A mug's jaw
    # closes across local y (fingers at +/-90 deg), so a rim chip stays within
    # 180 +/- 45 deg: a finger in the notch wedged between its fracture faces.
    if kind == "mug":
        span = (135, 225) if defect == "chip" else (80, 280)
        az = math.radians(rng.uniform(*span))
    else:
        az = rng.uniform(0, 2 * np.pi)
    if defect == "chip":
        for attempt in range(8):
            chord = rng.uniform(27, 32) / 1000 * (1 + 0.08 * attempt)
            chipped, removed, measured = chip(body, info, rng, az, chord)
            if measured["chord_mm"] >= SPEC["chip_chord_mm"]:
                break
        else:
            raise ValueError(
                f"Could not generate a sufficiently large chip: {record['id']}"
            )
        measured["attempts"] = attempt + 1
        body = chipped
        view = {"azimuth_deg": math.degrees(az), "elevation_deg": 42.0}
    if defect == "crack":
        for attempt in range(8):
            spec["crack"] = crack_points(info, rng, az)
            m = spec["crack"][1]
            if (
                m["main_length_mm"] >= SPEC["crack_length_mm"]
                and m["min_width_mm"] >= SPEC["crack_width_mm"]
            ):
                break
        else:
            raise ValueError(
                f"Could not generate a sufficiently visible crack: {record['id']}"
            )
        view = {"azimuth_deg": math.degrees(az), "elevation_deg": 24.0}
    body_props, faces = manifold_arrays(body)
    if kind == "mug":
        zt, zb = H - rng.uniform(0.011, 0.014), rng.uniform(0.013, 0.017)
        reach = rng.uniform(0.018, 0.022)
        p0 = np.array([R - 0.0028, 0, zt])
        p3 = np.array([R - 0.0028, 0, zb])
        p1 = np.array([R + reach, 0, zt + 0.004])
        p2 = np.array([R + reach + 0.003, 0, zb + 0.0015])
        curve = lambda t: bezier(p0, p1, p2, p3, t)  # noqa: E731
        hw, ht = rng.uniform(0.0042, 0.0048), rng.uniform(0.0026, 0.003)
        if defect == "handle_broken":
            cut = rng.uniform(0.38, 0.58)
            pieces = [
                (0, cut, ("hidden", "fracture")),
                (rng.uniform(0.86, 0.92), 1, ("fracture", "hidden")),
            ]
            view = {"azimuth_deg": 25.0, "elevation_deg": 18.0}
        elif defect == "handle_missing":
            pieces = [
                (0, rng.uniform(0.07, 0.11), ("hidden", "fracture")),
                (rng.uniform(0.89, 0.93), 1, ("fracture", "hidden")),
            ]
            view = {"azimuth_deg": 25.0, "elevation_deg": 18.0}
        else:
            pieces = [(0, 1, ("hidden", "hidden"))]
        full_len = np.linalg.norm(
            np.diff(curve(np.linspace(0, 1, 400)), axis=0), axis=1
        ).sum()
        kept = 0.0
        for t0, t1, caps in pieces:
            hp, hf = sweep(curve, t0, t1, hw, ht, caps, rng, n_ring=32, step=0.001)
            handle.append((to_manifold(hp, hf), t0, t1))
            kept += t1 - t0
        if defect.startswith("handle"):
            measured = {
                "handle_length_mm": full_len * 1000,
                "retained_fraction": kept,
                "missing_length_mm": (1 - kept) * full_len * 1000,
                "pieces": len(pieces),
            }
    combined = [(body_props, faces)] + [manifold_arrays(h) for h, _, _ in handle]
    V, UV, F, part = concat(combined)
    atlas = Atlas(V, UV, F, part)
    for attempt in range(6):
        if defect == "stain":
            outer = Curve(info["outer"])
            s_mid = rng.uniform(0.45, 0.65) * outer.length
            r, z = outer.at([s_mid])[0]
            spec["stain"] = (
                np.array([r * math.cos(az), r * math.sin(az), z]),
                rng.uniform(0.0100, 0.0125) * (1 + 0.08 * attempt),
                float(rng.uniform(1.0, 1.6)),
            )
            view = {"azimuth_deg": math.degrees(az), "elevation_deg": 20.0}
        maps = ceramic_textures(atlas, spec, rng, tex_seed + attempt)
        if defect != "stain" or maps[4]["minor_extent_mm"] >= SPEC["stain_extent_mm"]:
            break
    else:
        raise ValueError(
            f"Could not generate a sufficiently large stain: {record['id']}"
        )
    color, rough, metal, normal, tex_measured = maps
    if defect == "stain":
        measured = {**tex_measured, "attempts": attempt + 1}
    if defect == "crack":
        measured = {**spec["crack"][1], **tex_measured}
    record["appearance"] = {
        k: spec[k] for k in ("glaze", "inner_glaze", "speckle", "roughness")
    }
    # Body origin: axis at the vertical middle of the full mesh (task convention).
    lo, hi = V.min(0), V.max(0)
    origin = np.array([0.0, 0.0, (lo[2] + hi[2]) / 2])
    body_V = body_props[:, :3]
    base_top = float(info["inner"][-1][1])
    if kind == "mug":
        # Fingers always close across local y: one piece per finger zone.
        # 16 sectors (22.5 deg) so each finger zone is exactly two sectors.
        named = compact_hulls(
            body_V,
            None,
            16,
            [(base_top, H + 0.001)],
            base_top + 0.0005,
            finger_zones=[(np.pi / 2, np.pi / 8), (3 * np.pi / 2, np.pi / 8)],
        )
    else:
        # 45 deg sectors (arc wider than a finger pad); D3 closes a bowl only
        # along sector centres, so a pad never straddles two pieces. A 16 mm
        # top band holds the whole pad 8 mm under the rim.
        named = compact_hulls(
            body_V,
            None,
            8,
            [(base_top, H - 0.016), (H - 0.016, H + 0.001)],
            base_top + 0.0005,
        )
    handle_points = []
    for h, t0, t1 in handle:
        hv = np.asarray(h.to_mesh().vert_properties)[:, :3]
        # Parameter along the sweep, from the handle's own arc-length UV.
        tt = np.asarray(h.to_mesh().vert_properties)[:, 3]
        handle_points.append((hv, tt))
    named += handle_hulls(handle_points, 3 if len(handle) == 1 else 1)
    collision = convex_json(named, origin)
    record["collision_check"] = {"hull_count": len(collision)}
    if defect == "chip":
        hulls = [
            np.asarray(c["vertices"]) + origin for c in collision if c["part"] == "body"
        ]
        record["collision_check"]["chip_volume_filled_by_hulls"] = covered_fraction(
            removed, hulls
        )
    width = 2 * R
    record.update(
        dims={
            "diameter_mm": width * 1000,
            "height_mm": float(hi[2] - lo[2]) * 1000,
            "wall_mm": info["wall"] * 1000,
        },
        size_m=np.round(hi - lo, 6).tolist(),
        bounds_m=[np.round(lo - origin, 6).tolist(), np.round(hi - origin, 6).tolist()],
        grasp_width_m=width,
        rim_height_above_origin_m=float(H - origin[2]),
        chip_depth_below_rim_m=measured.get("depth_below_rim_mm", 0) / 1000,
        view=view,
        measured=measured,
    )
    return record, (V - origin, UV, F, part), (color, rough, metal, normal), collision


def concat(pieces):
    Vs, UVs, Fs, parts = [], [], [], []
    offset = 0
    for props, faces in pieces:
        Vs.append(props[:, :3])
        UVs.append(props[:, 3:5])
        Fs.append(faces + offset)
        parts.append(np.round(props[faces[:, 0], 5]).astype(int))
        offset += len(props)
    return np.vstack(Vs), np.vstack(UVs), np.vstack(Fs), np.concatenate(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--only", nargs="*", help="Item ids to (re)build for inspection"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Reuse verified existing generated items"
    )
    args = parser.parse_args()
    if (args.output / "RELEASE").exists() or any(
        (p / "RELEASE").exists() for p in args.output.parents
    ):
        raise SystemExit("Use a development asset tree")
    args.output.mkdir(parents=True, exist_ok=bool(args.only or args.resume))
    previous_path = args.output / "manifest.json"
    previous = (
        {r["id"]: r for r in json.loads(previous_path.read_text())["items"]}
        if args.resume and previous_path.exists()
        else {}
    )
    records = []
    for split in ("train", "test"):
        for index, (kind, defect) in enumerate(POOL):
            identity = f"{split}-{index:02d}-{kind}-{defect}"
            if args.only and identity not in args.only:
                continue
            existing = previous.get(identity)
            if existing and existing["seed"] == args.seed:
                glb = args.output / existing["file"]
                if (
                    glb.is_file()
                    and hashlib.sha256(glb.read_bytes()).hexdigest()
                    == existing["sha256"]
                ):
                    records.append(existing)
                    continue
            started = time.time()
            record, (V, UV, F, part), maps, collision = build_item(
                split, index, kind, defect, args.seed
            )
            folder = args.output / split / record["id"]
            folder.mkdir(parents=True, exist_ok=bool(args.only or args.resume))
            base, mr, nrm = encode(*maps)
            Vo, No, UVo, Fo = export_arrays(V, UV, F)
            material = trimesh.visual.material.PBRMaterial(
                name=record["id"],
                baseColorTexture=base,
                metallicRoughnessTexture=mr,
                normalTexture=nrm,
                metallicFactor=1.0,
                roughnessFactor=1.0,
            )
            mesh = trimesh.Trimesh(Vo, Fo, vertex_normals=No, process=False)
            mesh.visual = trimesh.visual.TextureVisuals(uv=UVo, material=material)
            glb = folder / "visual.glb"
            glb.write_bytes(mesh.export(file_type="glb", include_normals=True))
            record.update(
                generator=VERSION,
                seed=args.seed,
                split=split,
                index=index,
                label="defective" if defect != "none" else "acceptable",
                file=f"{split}/{record['id']}/visual.glb",
                sha256=hashlib.sha256(glb.read_bytes()).hexdigest(),
                triangles=len(Fo),
                texture_px=TEX,
                collision=collision,
                seconds=round(time.time() - started, 1),
            )
            (folder / "defect.json").write_text(
                json.dumps(
                    {k: v for k, v in record.items() if k != "collision"},
                    indent=2,
                    default=float,
                )
                + "\n"
            )
            records.append(record)
            if args.resume:
                previous[identity] = record
                previous_path.write_text(
                    json.dumps(
                        {
                            "schema": "robobench.d3-vessels.v1",
                            "revision": VERSION,
                            "seed": args.seed,
                            "spec_minimums": SPEC,
                            "items": list(previous.values()),
                        },
                        default=float,
                    )
                    + "\n"
                )
            print(
                record["id"],
                json.dumps(record["measured"], default=float),
                record["collision_check"],
                f"{record['seconds']}s",
                flush=True,
            )
    if not args.only:
        manifest = {
            "schema": "robobench.d3-vessels.v1",
            "revision": VERSION,
            "seed": args.seed,
            "spec_minimums": SPEC,
            "source": "Procedural lathe/sweep geometry and baked PBR; no third-party assets",
            "items": records,
        }
        (args.output / "manifest.json").write_text(
            json.dumps(manifest, default=float) + "\n"
        )


if __name__ == "__main__":
    main()
