"""Normalize the user-supplied C3 GLBs into metric Z-up visuals and contact proxies.

Inputs stay untouched in ``tasks/c3/``. Outputs go to
``tasks/c3/v2/``: one GLB per rigid part, a JSON manifest with
sizes, collision parts, joints and provenance, and ATTRIBUTION.md.
"""

import argparse
import hashlib
import importlib.util
import json
import struct
from pathlib import Path

import numpy as np
import scipy.spatial
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
SOURCE = ASSETS / "tasks/c3"
DEST = SOURCE / "v2"
REVISION = "c3-assets-v2"

FILES = {
    "dustpan": "5_1_ae25_vigil.glb",
    "broom": "broom_wood_-_5mb.glb",
    "chips": "chips.glb",
    "coffee_beans": "coffee_beans.glb",
    "peanut": "peanut.glb",
    "wastebasket": "garbage_can__trashcan__bin.glb",
    "dumpster": "garbage_dumpster_portuguese_style.glb",
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def attribution(path):
    raw = path.read_bytes()
    length = struct.unpack_from("<I", raw, 12)[0]
    return json.loads(raw[20 : 20 + length])["asset"].get("extras", {})


def contact_helpers():
    spec = importlib.util.spec_from_file_location(
        "e4_contact_assets", ROOT / "scripts/assets/prepare-e4-contact-assets.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.clip, module.hull_part


clip, _hull_part = contact_helpers()


def hull_part(mesh, limit=48):
    """Convex contact part with at most ``limit`` farthest-point hull vertices."""
    part = _hull_part(mesh)
    if part is None or len(part["vertices"]) <= limit:
        return part
    points = np.asarray(part["vertices"])
    chosen = [int(np.argmax(np.linalg.norm(points - points.mean(axis=0), axis=1)))]
    distance = np.linalg.norm(points - points[chosen[0]], axis=1)
    while len(chosen) < limit:
        chosen.append(int(np.argmax(distance)))
        distance = np.minimum(
            distance, np.linalg.norm(points - points[chosen[-1]], axis=1)
        )
    return _hull_part(trimesh.Trimesh(vertices=points[chosen], process=False))


def parts(name):
    """Every geometry node with its world transform applied, in source axes."""
    scene = trimesh.load(SOURCE / FILES[name], force="scene", process=False)
    result = {}
    for node in scene.graph.nodes_geometry:
        transform, geometry = scene.graph[node]
        mesh = scene.geometry[geometry].copy(include_cache=True)
        mesh.apply_transform(transform)
        result[node] = mesh
    return result


def axes(rows):
    """Rotation matrix mapping source (glTF Y-up) axes to task axes."""
    matrix = np.eye(4)
    matrix[:3, :3] = np.asarray(rows, dtype=float)
    if not np.isclose(np.linalg.det(matrix[:3, :3]), 1):
        raise ValueError("Axis remap must be a proper rotation")
    return matrix


def small_texture(image, limit):
    if image is None or max(image.size) <= limit:
        return image
    scale = limit / max(image.size)
    return image.resize(
        (round(image.size[0] * scale), round(image.size[1] * scale)),
        Image.Resampling.LANCZOS,
    )


def material(mesh, *, limit=1024, metallic=None, roughness=None, color=None):
    """Plain metallic/roughness material with UVs, optionally reduced maps."""
    source = mesh.visual.material
    uv = getattr(mesh.visual, "uv", None)
    if uv is None or len(uv) != len(mesh.vertices):
        uv = np.zeros((len(mesh.vertices), 2))
    factor = color if color is not None else source.baseColorFactor
    result = trimesh.visual.material.PBRMaterial(
        name=source.name,
        baseColorFactor=factor,
        baseColorTexture=small_texture(source.baseColorTexture, limit),
        normalTexture=small_texture(source.normalTexture, limit),
        metallicRoughnessTexture=(
            None
            if metallic is not None
            else small_texture(source.metallicRoughnessTexture, limit)
        ),
        metallicFactor=(
            metallic
            if metallic is not None
            else (source.metallicFactor if source.metallicFactor is not None else 0.0)
        ),
        roughnessFactor=(
            roughness
            if roughness is not None
            else (source.roughnessFactor if source.roughnessFactor is not None else 0.7)
        ),
        doubleSided=True,
    )
    mesh.visual = trimesh.visual.texture.TextureVisuals(uv=uv, material=result)
    return mesh


def export(name, meshes):
    scene = trimesh.Scene()
    for index, mesh in enumerate(meshes):
        scene.add_geometry(mesh, geom_name=f"{name}_{index}")
    path = DEST / f"{name}.glb"
    path.write_bytes(scene.export(file_type="glb"))
    triangles = sum(len(m.faces) for m in meshes)
    return {"file": path.name, "sha256": digest(path), "triangles": triangles}


def box(size, position, quaternion=None):
    part = {"shape": "box", "size": list(size), "position": list(position)}
    if quaternion is not None:
        part["quaternion"] = list(quaternion)
    return part


def convex(vertices):
    return hull_part(trimesh.Trimesh(vertices=np.asarray(vertices), process=False))


def rounded(value):
    return json.loads(json.dumps(value), parse_float=lambda x: round(float(x), 7))


# ---------------------------------------------------------------------------
# Dustpan: 180 mm mouth. Local -X is the mouth, +X the handle, Z=0 the table.
# ---------------------------------------------------------------------------
def pan_outline(body, mouth_x, z, spacing=0.008):
    """Outer wall outline of the (convex) pan at height ``z``, mouth to mouth.

    Runs from the left mouth corner round the back to the right one; the open
    mouth edge is left out.
    """
    section = body.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
    points = section.vertices[:, :2]
    hull = points[scipy.spatial.ConvexHull(points).vertices]
    # Start at the left mouth corner and walk away from the mouth.
    start = int(np.argmin(np.where(hull[:, 1] > 0, hull[:, 0], np.inf)))
    hull = np.roll(hull, -start, axis=0)
    if hull[1, 0] < hull[0, 0]:
        hull = np.roll(hull[::-1], 1, axis=0)
    # Clip the mouth ends to the mouth line; keep vertices >= spacing apart.
    hull = np.vstack([hull, hull[:1]])
    kept = [hull[0]]
    for point in hull[1:]:
        if np.linalg.norm(point - kept[-1]) >= spacing:
            kept.append(point)
    outline = np.array(kept)
    # Drop the closing edge across the mouth (the only long edge near it).
    lengths = np.linalg.norm(np.diff(outline, axis=0), axis=1)
    cut = int(np.argmax(lengths))
    outline = np.vstack([outline[cut + 1 :], outline[: cut + 1]])
    outline[[0, -1], 0] = mouth_x
    return outline


def outline_normals(outline):
    """Outward unit normals at the outline vertices (averaged edge normals)."""
    edges = np.diff(outline, axis=0)
    normals = np.stack([edges[:, 1], -edges[:, 0]], axis=1)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    centre = outline.mean(axis=0)
    if np.dot(normals[len(normals) // 2], outline[len(outline) // 2] - centre) < 0:
        normals = -normals
    vertex = np.vstack([normals[:1], normals[:-1] + normals[1:], normals[-1:]])
    return vertex / np.linalg.norm(vertex, axis=1, keepdims=True)


class Crank:
    """Bend a straight flat handle (along +X) up into a near-vertical stem."""

    LEVEL = 0.015  # stays level from its root inside the back wall
    BEND = 0.022  # arc length of the bend
    STEM = 0.082  # straight stem above the bend; its top GRIP is pinched
    STEM_DEG = 80.0
    GRIP = 0.045
    SAMPLES = 400

    def __init__(self, mesh):
        low, high = mesh.bounds
        self.root = np.array([low[0], (low[2] + high[2]) / 2])
        self.thickness = float(high[2] - low[2])
        self.stretch = self.length / (high[0] - low[0])
        # Arc length of every source vertex; the straight source keeps the
        # handle's real width along it (22.5 mm only at the root flare inside
        # the back wall, 16.9 mm on the stem, less on the rounded tip).
        self.vertex_s = (mesh.vertices[:, 0] - self.root[0]) * self.stretch
        self.source = mesh.copy()
        s = np.linspace(0, self.length, self.SAMPLES)
        up = np.clip((s - self.LEVEL) / self.BEND, 0, 1)
        # Smoothstep keeps the curvature finite at both ends of the bend.
        theta = np.radians(self.STEM_DEG) * up * up * (3 - 2 * up)
        step = np.diff(s, prepend=0)
        self.s = s
        self.theta = theta
        self.path = self.root + np.cumsum(
            np.stack([np.cos(theta), np.sin(theta)], axis=1) * step[:, None], axis=0
        )

    @property
    def length(self):
        return self.LEVEL + self.BEND + self.STEM

    def frame(self, s):
        theta = np.interp(s, self.s, self.theta)
        point = np.stack(
            [np.interp(s, self.s, self.path[:, i]) for i in range(2)], axis=-1
        )
        normal = np.stack([-np.sin(theta), np.cos(theta)], axis=-1)
        return point, normal

    def bend(self, mesh):
        v = mesh.vertices.copy()
        s = (v[:, 0] - self.root[0]) * self.stretch
        point, normal = self.frame(s)
        offset = (v[:, 2] - self.root[1])[:, None]
        xz = point + offset * normal
        v[:, 0], v[:, 2] = xz[:, 0], xz[:, 1]
        mesh.vertices = v

    def width(self, s):
        """Width of the straight source handle's cross-section at ``s``."""
        s = float(np.clip(s, 1e-4, self.length - 1e-4))
        x = self.root[0] + s / self.stretch
        section = self.source.section(plane_origin=[x, 0, 0], plane_normal=[1, 0, 0])
        return float(np.ptp(section.vertices[:, 1]))

    def section(self, s):
        point, normal = self.frame(np.asarray(s, dtype=float))
        half = self.width(s) / 2
        return [
            [p[0], y, p[1]]
            for dn in [-self.thickness / 2, self.thickness / 2]
            for p in [point + dn * normal]
            for y in [-half, half]
        ]

    def collision(self, mesh):
        """Short hulls through the bend, one each along the straight runs.

        Each hull spans the bent visual's own vertices between its cuts, so
        it follows the root flare, the narrower stem and the rounded tip. A
        box of the source bounds (22.5 mm, the root flare) stood 2.8 mm proud
        of each side of the 16.9 mm stem: jaws pinching it across its width
        held the pan in mid-air (astra C3-L3-s1002, 23.2 mm opening).
        """
        cuts = [0, *np.linspace(self.LEVEL, self.LEVEL + self.BEND, 5), self.length]
        return [
            convex(
                self.section(a)
                + self.section(b)
                + mesh.vertices[(self.vertex_s >= a) & (self.vertex_s <= b)].tolist()
            )
            for a, b in zip(cuts, cuts[1:])
        ]

    def grip(self):
        """Centre of the pinched stem top and the unit normal of its flat."""
        point, normal = self.frame(self.length - self.GRIP / 2)
        return (
            [float(point[0]), 0.0, float(point[1])],
            [float(normal[0]), 0.0, float(normal[1])],
        )


def dustpan():
    scale = 0.09
    meshes = parts("dustpan")
    # Source mouth is +Z, handle -Z, up +Y.
    remap = axes([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
    out = []
    for node, mesh in meshes.items():
        mesh.apply_transform(remap)
        mesh.apply_scale(scale)
        out.append((node, mesh))
    floor_bottom = min(m.bounds[0, 2] for _, m in out)
    pan_body = next(m for n, m in out if n == "Object_2")
    center_x = pan_body.bounds[:, 0].mean()
    for _, mesh in out:
        mesh.apply_translation([-center_x, 0, -floor_bottom])
    # The source floor is 3.2 mm thick up to a rounded rubber edge. Feather the
    # front 25 mm to a 0.6 mm edge so the visual matches the contact wedge.
    front = min(m.bounds[0, 0] for _, m in out)
    for node, mesh in out:
        if node not in {"Object_2", "Object_4"}:
            continue
        v = mesh.vertices.copy()
        t = np.clip((v[:, 0] - front) / 0.025, 0, 1)
        low = v[:, 2] < 0.0045
        v[low, 2] = v[low, 2] * (0.19 + 0.81 * t[low])
        mesh.vertices = v
    # Crank the flat source handle (level with the 36 mm back wall) up into a
    # stem standing 80 deg. Level at wall height, a top-down pinch across its
    # width had to carry the loaded pan's pitch by torsional friction alone and
    # the lifted pan pivoted in the jaws (L2 pour). A top-down pinch across the
    # stem's 8.7 mm flat takes that pitch as a couple along the pad height; a
    # side pinch of a raised level grip is outside the Piper's reach (user
    # review).
    handle_mesh = next(m for n, m in out if n == "Object_3")
    crank = Crank(handle_mesh)
    crank.bend(handle_mesh)
    meshes = []
    for node, mesh in out:
        meshes.append(material(mesh, limit=1024))
    visual = export("dustpan", meshes)
    bounds = np.array(
        [
            np.min([m.bounds[0] for m in meshes], axis=0),
            np.max([m.bounds[1] for m in meshes], axis=0),
        ]
    )
    x0, x1 = bounds[0, 0], pan_body.bounds[1, 0]
    half = pan_body.bounds[1, 1]
    floor = 0.0032
    # The visual side walls are ~6 mm thick (inner face at |y| = 84 mm). A
    # 2.5 mm contact wall starting 4 mm behind the lip let crisps pushed by the
    # rigid broom sink into the front corner (user review, run16).
    side_wall = 0.006

    def wall_height(x):
        # Side walls fall linearly from the 36 mm back wall to 9.7 mm at the mouth.
        return 0.0097 + (0.036 - 0.0097) * (x - x0) / (x1 - x0)

    # The back corners are rounded (~30 mm radius). Square contact walls left
    # the corners' solid space inside the visual pan, so crisps resting there
    # looked sunk into the curved wall (user review): build the walls and the
    # floor on the measured outline instead.
    outline = pan_outline(pan_body, x0, 0.015)
    inner = outline - side_wall * outline_normals(outline)
    collision = [
        convex(
            [
                [x, y, z]
                for x, zs in [(x0, [0.0, 0.0006]), (x0 + 0.025, [0.0, floor])]
                for y in [-half, half]
                for z in zs
            ]
        ),
        convex(
            [[x, y, z] for x, y in outline if x >= x0 + 0.025 for z in [0.0, floor]]
            + [[x0 + 0.025, y, z] for y in [-half, half] for z in [0.0, floor]]
        ),
    ]
    for i in range(len(outline) - 1):
        collision.append(
            convex(
                [
                    [x, y, z]
                    for j in (i, i + 1)
                    for x, y in (outline[j], inner[j])
                    for z in [0.0, wall_height(min(outline[j][0], x1))]
                ]
            )
        )
    collision.extend(crank.collision(handle_mesh))
    grip, grip_normal = crank.grip()
    return {
        "visual": visual,
        "size_m": (bounds[1] - bounds[0]).tolist(),
        "bounds_m": bounds.tolist(),
        "collision": collision,
        "mouth_x_m": float(x0),
        "back_x_m": float(x1),
        "half_width_m": float(half),
        "inner_half_width_m": float(half - side_wall),
        "floor_m": floor,
        "handle": {
            "grip_position": grip,
            "grip_normal": grip_normal,
            # Pinched stem top: length along the stem, width along Y, flat
            # thickness along grip_normal.
            "size_m": [
                Crank.GRIP,
                crank.width(crank.length - Crank.GRIP / 2),
                crank.thickness,
            ],
            "stem_deg": Crank.STEM_DEG,
        },
        "normalization": {
            "uniform_scale": scale,
            "axes": "source +Z mouth -> local -X; source +Y up -> local +Z",
            "origin": "floor bottom centre on the tabletop",
            "edit": "front 25 mm of floor and rubber edge feathered to 0.6 mm; "
            "flat handle cranked up into an 80 deg stem",
        },
    }


# ---------------------------------------------------------------------------
# Broom: 140 mm head, 140 mm total. Local +Z up, head width along local X.
# ---------------------------------------------------------------------------
# Rigid broom: the source mesh bristles reach the table and are one rigid
# contact block with the stock. (A soft FEM tip dragged and folded behind the
# head and diverged at the dustpan lip, 2026-09-24.)
BRISTLE_TOP = 0.030
STOCK_TOP = 0.040
NECK_TOP = 0.046
BROOM_TOP = 0.140
# Flat rubber grip sleeve: a two-finger pinch on the round 16 mm handle let the
# broom spin about its own axis under bristle drag (run13, 58 degrees of yaw).
# It caps the handle top, where the hand pinches it from above: a turn of the
# broom is then mostly the last wrist joint (a side pinch of the handle middle
# could turn it one way, and only ~60 deg; user review). The Piper reaches a
# near-vertical tool over the spill only up to ~0.13 m (vert_scan), hence the
# short hand-brush handle. The cap is 45 mm long so the tilted pads bear on
# it over their full length (a 30 mm cap let the brush twist out, l1-brush).
# Thicker than the 16 mm handle, which ends at the cap: the handle cylinder
# used to run through a 13 mm sleeve, so the pads only ever met the round
# handle and the brush rolled out of them (l1-brush3).
GRIP_SIZE = [0.028, 0.018, 0.045]
GRIP_CENTER_Z = BROOM_TOP - GRIP_SIZE[2] / 2
GRIP_BOTTOM = BROOM_TOP - GRIP_SIZE[2]


def broom_bristles(size):
    """Separated, round, gently curved fibres within the rigid contact envelope."""
    size = np.asarray(size)
    counts = np.ceil(size[:2] / 0.0022).astype(int)
    widths = np.array([0.00028, 0.00028])
    tuft_centers = np.stack(
        np.meshgrid(
            *[
                np.linspace(-length / 2 + 0.0009, length / 2 - 0.0009, count)
                for length, count in zip(size, counts)
            ]
        ),
        axis=-1,
    ).reshape(-1, 2)
    rng = np.random.default_rng(3647)
    # Nineteen fine strands per tuft: packed at the root, gently fanned at the
    # tips. Visible lanes between tufts avoid an optically solid outer wall.
    offsets = [np.zeros((1, 2))]
    for count, radius_m in [(6, 0.00023), (12, 0.00046)]:
        angle = np.arange(count) * 2 * np.pi / count
        offsets.append(radius_m * np.c_[np.cos(angle), np.sin(angle)])
    offsets = np.concatenate(offsets)
    relative = np.tile(offsets, (len(tuft_centers), 1))
    centers = np.repeat(tuft_centers, len(offsets), axis=0) + relative
    bow = np.repeat(
        rng.normal(0, 0.00008, (len(tuft_centers), 2)), len(offsets), axis=0
    )
    bow += rng.normal(0, 0.00006, centers.shape)
    splay = relative * 0.6 + rng.normal(0, 0.00006, centers.shape)
    tips = rng.uniform(0.0, 0.00045, len(centers))
    tips[:: len(offsets)] = 0
    radius = rng.uniform(0.85, 1.0, len(centers))
    angle = np.arange(8) * np.pi / 4
    ring = np.c_[np.cos(angle), np.sin(angle)] / 2
    # Source ribbons are removed through z = size[2] + 0.5 mm. Extend another
    # 0.2 mm inside the stock. Short end variation resembles trimmed bristles.
    root_z = size[2] + 0.0007
    levels = np.linspace(0, 1, 4)
    curve = (
        centers[:, None, :]
        + bow[:, None, :] * np.sin(np.pi * levels)[None, :, None]
        + splay[:, None, :] * (1 - levels)[None, :, None] ** 1.5
    )
    taper = np.tile(0.78 + 0.22 * levels, (len(centers), 1))
    scale = radius[:, None] * taper
    sides = np.empty((len(centers), len(levels), 8, 3))
    sides[:, :, :, :2] = (
        curve[:, :, None, :] + ring[None, None] * widths * scale[:, :, None, None]
    )
    sides[:, :, :, 2] = (tips[:, None] + levels * (root_z - tips[:, None]))[:, :, None]
    vertices = np.concatenate(
        [sides.reshape(len(centers), -1, 3), sides[:, 0], sides[:, -1]], axis=1
    )
    # Calibrate the real tip envelope to the unchanged contact footprint.
    # The interior remains a porous tuft field, rather than enlarged cards.
    tip_points = sides[:, 0, :, :2].reshape(-1, 2)
    low, high = tip_points.min(axis=0), tip_points.max(axis=0)
    xy_scale = size[:2] / (high - low)
    vertices[:, :, :2] = (vertices[:, :, :2] - (low + high) / 2) * xy_scale
    stride, bottom_cap, top_cap = (
        vertices.shape[1],
        len(levels) * 8,
        (len(levels) + 1) * 8,
    )
    faces = []
    for layer in range(len(levels) - 1):
        for j in range(8):
            k = (j + 1) % 8
            a, b = layer * 8 + j, layer * 8 + k
            faces.extend([[a, b, b + 8], [a, b + 8, a + 8]])
    for j in range(1, 7):
        faces.extend(
            [
                [bottom_cap, bottom_cap + j + 1, bottom_cap + j],
                [top_cap, top_cap + j, top_cap + j + 1],
            ]
        )
    faces = (
        np.asarray(faces)[None] + np.arange(len(centers))[:, None, None] * stride
    ).reshape(-1, 3)
    derivative = np.gradient(curve, levels, axis=1)
    derivative /= (root_z - tips)[:, None, None]
    radial = ring * 2
    side_normals = np.empty_like(sides)
    side_normals[:, :, :, :2] = radial
    side_normals[:, :, :, 2] = -np.einsum("nla,va->nlv", derivative, radial)
    side_normals /= np.linalg.norm(side_normals, axis=-1, keepdims=True)
    normals = np.concatenate(
        [
            side_normals.reshape(len(centers), -1, 3),
            np.tile([0, 0, -1], (len(centers), 8, 1)),
            np.tile([0, 0, 1], (len(centers), 8, 1)),
        ],
        axis=1,
    )
    normals[:, :, :2] /= xy_scale
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    mesh = trimesh.Trimesh(
        vertices=vertices.reshape(-1, 3),
        faces=faces,
        vertex_normals=normals.reshape(-1, 3),
        process=False,
    )
    # Dark grey nylon-like colour, gentle tip variation and individual
    # dielectric roughness replace the broad wood-like colour bands.
    shades = np.clip(rng.normal(1.0, 0.055, 64), 0.88, 1.12)
    colors = shades[None, :, None] * np.array([73, 77, 80])
    texture = Image.fromarray(
        np.rint(colors * np.linspace(1.04, 0.96, 8)[:, None, None]).astype(np.uint8)
    )
    surface = np.zeros((8, 64, 3), dtype=np.uint8)
    surface[:, :, 0] = 255
    surface[:, :, 1] = np.rint(rng.uniform(0.42, 0.64, 64) * 255)
    uv = np.empty((len(centers) * stride, 2))
    uv[:, 0] = np.repeat((rng.integers(0, 64, len(centers)) + 0.5) / 64, stride)
    uv[:, 1] = np.tile(
        np.r_[np.repeat(levels, 8), np.zeros(8), np.ones(8)], len(centers)
    )
    mesh.visual = trimesh.visual.texture.TextureVisuals(
        uv=uv,
        material=trimesh.visual.material.PBRMaterial(
            name="C3 nylon broom bristles",
            baseColorFactor=[1.0] * 4,
            baseColorTexture=texture,
            metallicFactor=0.0,
            metallicRoughnessTexture=Image.fromarray(surface),
            roughnessFactor=1.0,
            alphaMode="OPAQUE",
        ),
    )
    return mesh, {
        "filaments": len(centers),
        "tufts": len(tuft_centers),
        "tuft_spacing_m": (size[:2] / counts).tolist(),
        "model": "round tapered fibres in splayed tufts; dark grey nylon PBR approximation",
    }


def broom():
    (mesh,) = parts("broom").values()
    # Source up +Y, head width +Z, head depth +X.
    mesh.apply_transform(axes([[0, 0, 1], [1, 0, 0], [0, 1, 0]]))
    v = mesh.vertices.copy()
    source_z = v[:, 2].copy()
    bottom = source_z.min()
    # Piecewise height map (source units -> metres): bristles from the table,
    # then stock, neck and a shortened handle.
    knots_src = [bottom, 18.0, 23.0, 26.0, source_z.max()]
    knots_out = [0.0, BRISTLE_TOP, STOCK_TOP, NECK_TOP, BROOM_TOP]
    v[:, 2] = np.interp(source_z, knots_src, knots_out)
    head = np.clip((26.0 - source_z) / 3.0, 0, 1)  # 1 at head, 0 on handle
    width_scale = 0.140 / 71.4
    depth_scale = 3.2e-3
    handle_scale = 2.83e-3
    v[:, 0] *= head * width_scale + (1 - head) * handle_scale
    v[:, 1] *= head * depth_scale + (1 - head) * handle_scale
    # Keep the existing contact proxies: visual edits must not change the
    # support footprint, grasp geometry or mass of this rigid hand brush.
    stock = v[(v[:, 2] > BRISTLE_TOP) & (v[:, 2] < STOCK_TOP)]
    bristles = v[v[:, 2] < BRISTLE_TOP]
    bristle_size = [np.ptp(bristles[:, 0]), np.ptp(bristles[:, 1]), BRISTLE_TOP]
    mesh.vertices = v
    # Replace all sparse source ribbons, including their upper caps. Merely
    # widening their bounds still leaves large holes inside the contact box.
    mesh = trimesh.intersections.slice_mesh_plane(
        mesh, plane_normal=[0, 0, 1], plane_origin=[0, 0, BRISTLE_TOP + 0.0005]
    )
    filaments, bristle_info = broom_bristles(bristle_size)
    # The shortened source handle still ended at the grip's top face. Those
    # coplanar caps alternated between wood and rubber in wrist views. Remove
    # the hidden handle portion; its open cut is inside the opaque grip.
    mesh = trimesh.intersections.slice_mesh_plane(
        mesh, plane_normal=[0, 0, -1], plane_origin=[0, 0, GRIP_BOTTOM + 0.001]
    )
    mesh = material(mesh, limit=1024, metallic=0.0, roughness=0.75)
    grip = trimesh.creation.box(extents=GRIP_SIZE)
    grip.apply_translation([0, 0, GRIP_CENTER_Z])
    # A box needs a separate normal per face, rather than rounded corner
    # normals that make this short sleeve appear concave or black.
    grip.unmerge_vertices()
    grip.visual = trimesh.visual.texture.TextureVisuals(
        uv=np.zeros((len(grip.vertices), 2)),
        material=trimesh.visual.material.PBRMaterial(
            name="C3 broom rubber grip",
            baseColorFactor=[0.09, 0.10, 0.11, 1.0],
            metallicFactor=0.0,
            roughnessFactor=0.9,
        ),
    )
    visual = export("broom", [mesh, grip, filaments])
    handle_radius = 2.83 * handle_scale
    collision = [
        # The bristle tuft is one rigid block from the tabletop up to the stock.
        box(
            bristle_size,
            [0, 0, BRISTLE_TOP / 2],
        ),
        box(
            [np.ptp(stock[:, 0]), np.ptp(stock[:, 1]), STOCK_TOP - BRISTLE_TOP],
            [0, 0, (STOCK_TOP + BRISTLE_TOP) / 2],
        ),
        {
            "shape": "cylinder",
            "size": [2 * handle_radius, 2 * handle_radius, GRIP_BOTTOM - STOCK_TOP],
            "position": [0, 0, (GRIP_BOTTOM + STOCK_TOP) / 2],
        },
        box(GRIP_SIZE, [0, 0, GRIP_CENTER_Z]),
    ]
    bounds = np.array(
        [
            np.minimum(mesh.bounds[0], grip.bounds[0]),
            np.maximum(mesh.bounds[1], grip.bounds[1]),
        ]
    )
    bounds[0, 2] = 0.0
    return {
        "visual": visual,
        "size_m": (bounds[1] - bounds[0]).tolist(),
        "bounds_m": bounds.tolist(),
        "collision": collision,
        "handle_radius_m": handle_radius,
        "grip": {"size_m": GRIP_SIZE, "center_z_m": GRIP_CENTER_Z},
        "bristle_visual": bristle_info,
        "normalization": {
            "height_map_source_to_m": [knots_src, knots_out],
            "head_width_m": 0.140,
            "handle_diameter_m": 2 * handle_radius,
            "edit": "handle shortened from 0.46 m equivalent to 0.14 m total; source bristle ribbons replaced by separated round, tapered fibres within the unchanged rigid contact envelope; hidden wooden handle trimmed inside the opaque, flat-shaded rubber grip",
        },
    }


# ---------------------------------------------------------------------------
# Broom rack: wooden post with a C-clip opening toward local -Y.
# ---------------------------------------------------------------------------
def rack(handle_radius, head_depth):
    wood = ASSETS / "station/appearance"
    back = head_depth / 2 + 0.006
    # Low clip on the neck, below the grip cap the hand takes from above.
    clip_z = 0.07
    parts_ = [
        box([0.110, 0.050, 0.010], [0, back + 0.025, 0.005]),
        box([0.022, 0.022, clip_z + 0.012], [0, back + 0.030, (clip_z + 0.012) / 2]),
        box(
            [0.036, back + 0.019 - handle_radius, 0.014],
            [0, (back + 0.019 + handle_radius) / 2 + 0.0005, clip_z + 0.005],
        ),
    ]
    for sign in [-1, 1]:
        parts_.append(
            box(
                [0.007, 2 * handle_radius + 0.004, 0.014],
                [sign * (handle_radius + 0.0045), 0.0, clip_z + 0.005],
            )
        )
    meshes = []
    for part in parts_:
        mesh = trimesh.creation.box(extents=part["size"])
        mesh.apply_translation(part["position"])
        meshes.append(mesh)
    joined = trimesh.util.concatenate(meshes)
    vertices = joined.triangles.reshape(-1, 3)
    uv = np.empty((len(vertices), 2))
    for i, (tri, normal) in enumerate(zip(joined.triangles, joined.face_normals)):
        keep = [j for j in range(3) if j != np.argmax(np.abs(normal))]
        uv[i * 3 : i * 3 + 3] = tri[:, keep] / 0.16 + [0.3, 0.1]
    mesh = trimesh.Trimesh(
        vertices=vertices, faces=np.arange(len(vertices)).reshape(-1, 3), process=False
    )
    mesh.visual = trimesh.visual.texture.TextureVisuals(
        uv=uv,
        material=trimesh.visual.material.PBRMaterial(
            name="C3 broom rack wood",
            baseColorFactor=[1.0] * 4,
            metallicFactor=0.0,
            roughnessFactor=1.0,
            **{
                key: small_texture(
                    Image.open(wood / f"piece-tray-wood-v1-{key}.png").copy(), 512
                )
                for key in [
                    "baseColorTexture",
                    "normalTexture",
                    "metallicRoughnessTexture",
                ]
            },
        ),
    )
    visual = export("broom-rack", [mesh])
    return {
        "visual": visual,
        "size_m": joined.extents.tolist(),
        "bounds_m": joined.bounds.tolist(),
        "collision": parts_,
        "clip_height_m": clip_z,
        "wood_source": json.loads((wood / "piece-tray-wood-v1.json").read_text()),
        "note": "Procedural wooden stand; origin under the stored broom axis; clip opens toward local -Y",
    }


# ---------------------------------------------------------------------------
# Debris: coffee beans, peanut in shell and potato chips; local Z is thin.
# ---------------------------------------------------------------------------
def debris_piece(name, mesh, up_axis, scale, *, grid=1, mass):
    remap = {
        "y": axes([[1, 0, 0], [0, 0, -1], [0, 1, 0]]),
        "z": np.eye(4),
    }[up_axis]
    mesh.apply_transform(remap)
    mesh.apply_scale(scale)
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    # Lay the longest horizontal extent along local X.
    if mesh.extents[1] > mesh.extents[0]:
        mesh.apply_transform(
            trimesh.transformations.rotation_matrix(np.pi / 2, [0, 0, 1])
        )
    mesh = material(mesh, limit=256, metallic=0.0, roughness=0.55)
    visual = export(name, [mesh])
    if grid == 1:
        collision = [hull_part(mesh)]
    else:
        collision = []
        lo, hi = mesh.bounds[0], mesh.bounds[1]
        xs = np.linspace(lo[0], hi[0], grid + 1)
        ys = np.linspace(lo[1], hi[1], grid + 1)
        for i in range(grid):
            for j in range(grid):
                piece = mesh
                for origin, normal in [
                    ([xs[i], 0, 0], [1, 0, 0]),
                    ([xs[i + 1], 0, 0], [-1, 0, 0]),
                    ([0, ys[j], 0], [0, 1, 0]),
                    ([0, ys[j + 1], 0], [0, -1, 0]),
                ]:
                    piece = clip(piece, origin, normal)
                    if not len(piece.faces):
                        break
                if len(piece.faces):
                    part = hull_part(piece)
                    if part is not None:
                        collision.append(part)
    return {
        "visual": visual,
        "size_m": mesh.extents.tolist(),
        "bounds_m": mesh.bounds.tolist(),
        "collision": [c for c in collision if c is not None],
        "mass_kg": mass,
    }


def debris():
    result = {}
    beans = parts("coffee_beans")
    for index, node in enumerate(sorted(beans)):
        result[f"bean-{index}"] = debris_piece(
            f"bean-{index}", beans[node], "y", 1.0, mass=0.00018
        )
    (peanut,) = parts("peanut").values()  # already lying: 40 mm along +Y
    result["peanut"] = debris_piece("peanut", peanut, "z", 0.85, mass=0.0012)
    (chip,) = parts("chips").values()
    chip_scale = 0.045 / chip.extents.max()
    result["chip"] = debris_piece("chip", chip, "z", chip_scale, grid=3, mass=0.0015)
    return result


# ---------------------------------------------------------------------------
# Open wastebasket (L2): 160 mm rim, tapered wire-mesh wall.
# ---------------------------------------------------------------------------
# L2 wastebasket at the source model's own proportions (0.362 wide x 0.416
# tall), scaled uniformly to a 150 mm mouth (narrower than the 180 mm dustpan
# mouth): ~172 mm tall, so a dustpan held by its stem clears and pours over
# that rim.
BASKET_MOUTH_M = 0.150


def wastebasket():
    meshes = parts("wastebasket")
    out = []
    for node, mesh in meshes.items():
        mesh.apply_transform(axes([[1, 0, 0], [0, 0, -1], [0, 1, 0]]))
        out.append(mesh)
    # Source mouth 0.362 units across.
    scale = BASKET_MOUTH_M / 0.362
    for mesh in out:
        mesh.apply_scale(scale)
    bottom = min(m.bounds[0, 2] for m in out)
    for mesh in out:
        mesh.apply_translation([0, 0, -bottom])
    out = [material(m, limit=1024) for m in out]
    visual = export("wastebasket", out)
    height = max(m.bounds[1, 2] for m in out)
    top_radius = BASKET_MOUTH_M / 2
    wall_mesh = max(out, key=lambda m: len(m.faces))
    low = wall_mesh.vertices[wall_mesh.vertices[:, 2] < 0.01]
    bottom_radius = float(np.max(np.linalg.norm(low[:, :2], axis=1)))
    wall = 0.003
    # The visual inner floor is 6.6 mm up; a 3 mm floor let items sink into
    # it. The thicker disc also keeps beans from being pushed through it.
    shell = trimesh.util.concatenate(out)
    level = np.abs(shell.face_normals[:, 2]) > 0.9
    floor_top = float(
        np.max(
            shell.triangles_center[level, 2][shell.triangles_center[level, 2] < 0.01]
        )
    )
    # The visual wall is one thin tapered surface. Fit its radius over height
    # and centre the contact staves on it; 32 staves keep the flat chords
    # within 0.4 mm of the curve (16 staves at the mean radius bulged 1.3 mm
    # into the bin between their centres, and sat 3 mm outside it; user
    # review).
    sections = [
        (z, shell.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1]))
        for z in np.linspace(0.01, height - 0.01, 12)
    ]
    heights = [z for z, s in sections if s is not None]
    radii = [
        float(np.mean(np.linalg.norm(s.vertices[:, :2], axis=1)))
        for _, s in sections
        if s is not None
    ]
    rate, base = np.polyfit(heights, radii, 1)
    slope = np.arctan(rate)
    collision = [
        {
            "shape": "cylinder",
            "size": [2 * (base + rate * floor_top)] * 2 + [floor_top],
            "position": [0, 0, floor_top / 2],
        }
    ]
    staves = 32
    mid = base + rate * height / 2
    # Beans sliding off the floor were pushed through the base of the 3 mm
    # staves (their contact normal flips past half the slab) and escaped to
    # the table (u22, 5 of 33). A 10 mm skirt outside the base keeps the
    # inner face on the visual wall.
    skirt, skirt_height = 0.010, 0.029
    for i in range(staves):
        angle = i * 2 * np.pi / staves
        # Chord width at the rim plus a little overlap between staves.
        tangent = 2 * (base + rate * height + wall) * np.tan(np.pi / staves) + 0.002
        rotation = Rotation.from_euler("zy", [angle, slope], degrees=False)
        collision.append(
            box(
                [wall, tangent, height / np.cos(slope)],
                [mid * np.cos(angle), mid * np.sin(angle), height / 2],
                rotation.as_quat().tolist(),
            )
        )
        centre_z = 0.001 + skirt_height / 2
        radius = base + rate * centre_z
        centre = np.array(
            [radius * np.cos(angle), radius * np.sin(angle), centre_z]
        ) + rotation.apply([(wall + skirt) / 2, 0, 0])
        collision.append(
            box(
                [
                    skirt,
                    2 * (radius + wall / 2 + skirt) * np.tan(np.pi / staves) + 0.002,
                    skirt_height / np.cos(slope),
                ],
                centre.tolist(),
                rotation.as_quat().tolist(),
            )
        )
    return {
        "visual": visual,
        "size_m": [2 * top_radius, 2 * top_radius, height],
        "bounds_m": [[-top_radius, -top_radius, 0], [top_radius, top_radius, height]],
        "collision": collision,
        "top_radius_m": top_radius,
        "bottom_radius_m": bottom_radius,
        "height_m": float(height),
        "normalization": {"uniform_scale": scale, "origin": "base centre"},
        "note": "The source wire-mesh texture is blended; renderer shows it as a printed grid, contact walls are solid.",
    }


# ---------------------------------------------------------------------------
# Dumpster (L3): body fixed, lid revolute about its rear hinge.
# ---------------------------------------------------------------------------
LID_NODES = {"Cube.013_0", "Cube.003_0", "Cube.003_1", "Cube.003_2", "Cube.001_0"}


def dumpster():
    scale = 0.17
    meshes = parts("dumpster")
    # Source front is -Z, up +Y. Task front is -X.
    remap = axes([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    for mesh in meshes.values():
        mesh.apply_transform(remap)
        mesh.apply_scale(scale)
    body_box = meshes["Cube.008_0"].bounds
    offset = np.array(
        [
            -body_box[:, 0].mean(),
            -body_box[:, 1].mean(),
            -min(m.bounds[0, 2] for m in meshes.values()),
        ]
    )
    for mesh in meshes.values():
        mesh.apply_translation(offset)
    body_box = meshes["Cube.008_0"].bounds
    rim = body_box[1, 2]
    # Hinge knuckles on the lid (source Cube.003_2) define the pin.
    knuckle = meshes["Cube.003_2"].bounds.mean(axis=0)
    hinge = np.array([knuckle[0], 0.0, knuckle[2]])
    # The source lid is modelled partly open. Rotate it about the pin until
    # its shell underside rests on the rim.
    shell = meshes["Cube.013_0"]
    rel = shell.vertices - hinge
    front = rel[:, 0] < -0.02

    def lowest(angle):
        rotated = Rotation.from_euler("y", -angle).apply(rel[front])
        return rotated[:, 2].min() + hinge[2] - rim

    lo, hi = 0.0, np.pi / 3
    for _ in range(60):
        mid = (lo + hi) / 2
        if lowest(mid) > 0:
            lo = mid
        else:
            hi = mid
    closing = lo
    lid_meshes, body_meshes = [], []
    close = np.eye(4)
    close[:3, :3] = Rotation.from_euler("y", -closing).as_matrix()
    for node, mesh in meshes.items():
        if node == "Plane_0":
            continue  # blank sticker quad in front of the body
        if node in LID_NODES:
            mesh.apply_translation(-hinge)
            mesh.apply_transform(close)
            lid_meshes.append(material(mesh))
        else:
            body_meshes.append(material(mesh))
    body_visual = export("dumpster-body", body_meshes)
    lid_visual = export("dumpster-lid", lid_meshes)
    wall = 0.004
    (x0, y0, z0), (x1, y1, z1) = body_box
    floor_z = 0.065 * scale + offset[2] + 0.003
    body_collision = [
        box([x1 - x0, y1 - y0, floor_z], [(x0 + x1) / 2, 0, floor_z / 2]),
        box([wall, y1 - y0, rim - floor_z], [x0 + wall / 2, 0, (rim + floor_z) / 2]),
        box([wall, y1 - y0, rim - floor_z], [x1 - wall / 2, 0, (rim + floor_z) / 2]),
        box(
            [x1 - x0, wall, rim - floor_z],
            [(x0 + x1) / 2, y0 + wall / 2, (rim + floor_z) / 2],
        ),
        box(
            [x1 - x0, wall, rim - floor_z],
            [(x0 + x1) / 2, y1 - wall / 2, (rim + floor_z) / 2],
        ),
    ]
    shell_closed = next(
        m
        for m, n in zip(lid_meshes, [n for n in meshes if n in LID_NODES])
        if n == "Cube.013_0"
    )
    lid_collision = [hull_part(shell_closed)]
    handle = next(
        m
        for m, n in zip(lid_meshes, [n for n in meshes if n in LID_NODES])
        if n == "Cube.001_0"
    )
    lid_collision.append(hull_part(handle))
    lid_bounds = np.array(
        [
            np.min([m.bounds[0] for m in lid_meshes], axis=0),
            np.max([m.bounds[1] for m in lid_meshes], axis=0),
        ]
    )
    body_bounds = np.array(
        [
            np.min([m.bounds[0] for m in body_meshes], axis=0),
            np.max([m.bounds[1] for m in body_meshes], axis=0),
        ]
    )
    return {
        "body": {
            "visual": body_visual,
            "size_m": (body_bounds[1] - body_bounds[0]).tolist(),
            "bounds_m": body_bounds.tolist(),
            "collision": body_collision,
        },
        "lid": {
            "visual": lid_visual,
            "size_m": (lid_bounds[1] - lid_bounds[0]).tolist(),
            "bounds_m": lid_bounds.tolist(),
            "collision": lid_collision,
            "handle_center_m": handle.bounds.mean(axis=0).tolist(),
            # Uniform-density lid shell centroid in the hinge frame. Without it
            # the lid's mass sits on the pin and gravity cannot hold it on its
            # stop or shut it (L3 lid probe, 2026-09-25).
            "center_of_mass_m": trimesh.Trimesh(
                vertices=lid_collision[0]["vertices"],
                faces=lid_collision[0]["faces"],
            ).center_mass.tolist(),
        },
        "hinge_m": hinge.tolist(),
        "rim_height_m": float(rim),
        "opening_m": [[x0 + wall, y0 + wall], [x1 - wall, y1 - wall]],
        "floor_m": float(floor_z),
        "source_lid_open_deg": float(np.degrees(closing)),
        "normalization": {
            "uniform_scale": scale,
            "axes": "source front -Z -> task -X; source +Y up -> +Z",
            "origin": "body footprint centre on the tabletop (wheel bottoms)",
            "edit": "lid parts rotated about the rear pin to rest closed; blank front sticker quad removed",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--broom-only",
        action="store_true",
        help="Rebuild only the broom visual and manifest entry",
    )
    parser.add_argument(
        "--dustpan-only",
        action="store_true",
        help="Rebuild only the dustpan contact proxies and manifest entry",
    )
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    if args.dustpan_only:
        path = DEST / "manifest.json"
        manifest = json.loads(path.read_text())
        dustpan_info = rounded(dustpan())
        if dustpan_info["visual"] != manifest["dustpan"]["visual"]:
            raise ValueError("A dustpan contact rebuild must preserve the visual")
        manifest["dustpan"] = dustpan_info
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(manifest["dustpan"]["handle"]))
        return
    broom_info = broom()
    if args.broom_only:
        path = DEST / "manifest.json"
        manifest = json.loads(path.read_text())
        if rounded(broom_info["collision"]) != manifest["broom"]["collision"]:
            raise ValueError("A broom visual rebuild must preserve the contact proxies")
        manifest["broom"] = rounded(broom_info)
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(manifest["broom"]))
        return
    manifest = {
        "revision": REVISION,
        "script": "scripts/assets/prepare-c3-assets.py",
        "sources": {
            name: {
                "file": f"tasks/c3/{file}",
                "sha256": digest(SOURCE / file),
                "attribution": attribution(SOURCE / file),
            }
            for name, file in FILES.items()
        },
        "dustpan": dustpan(),
        "broom": broom_info,
        "rack": rack(broom_info["handle_radius_m"], broom_info["size_m"][1]),
        "debris": debris(),
        "wastebasket": wastebasket(),
        "dumpster": dumpster(),
    }
    manifest = rounded(manifest)
    (DEST / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    lines = ["# C3 assets v2\n"]
    for name, info in manifest["sources"].items():
        a = info["attribution"]
        lines.append(
            f"- **{name}** — {a.get('title', name)} by {a.get('author', 'unknown')}, "
            f"{a.get('license', 'license not stated')}, {a.get('source', 'user supplied')}\n"
        )
    lines.append(
        "\nChanges: re-oriented to Z-up metres, scaled, split into rigid parts, "
        "reduced texture sizes and converted spec/gloss materials to metallic/roughness. "
        "The broom handle is shortened, the dustpan front edge feathered and the dumpster "
        "lid rotated to its closed pose. Contact proxies are separate simplified geometry. "
        "Original files are kept unchanged next to this folder.\n"
    )
    (DEST / "ATTRIBUTION.md").write_text("".join(lines))
    print(
        json.dumps(
            {
                k: manifest[k].get("size_m")
                for k in ["dustpan", "broom", "rack", "wastebasket"]
            }
        )
    )
    print(json.dumps({k: v["size_m"] for k, v in manifest["debris"].items()}))
    print(
        json.dumps(
            {
                k: manifest["dumpster"][k]
                for k in ["hinge_m", "rim_height_m", "opening_m", "source_lid_open_deg"]
            }
        )
    )
    print(json.dumps(manifest["broom"]["collision"][0]))


if __name__ == "__main__":
    main()
