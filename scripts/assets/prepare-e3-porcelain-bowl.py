"""Lathe E3's serving bowl as smooth glazed porcelain over its fitted collision.

The collision patches (``tasks/e3/bowl-collision.json``) were clipped from the
Tripo ``e3_ceramic_bowl`` mesh, whose 3 900 faces and matte texture read as a
faceted bowl. This generator keeps that physics: it takes the outer wall,
inner wall, inner floor and underside of the same mesh (vertex normals tell
the surfaces apart), fits one smooth profile through their medians and turns
it into a lathe with analytic normals and a glazed porcelain material. Writes
``tasks/e3/porcelain-bowl/{visual.glb,manifest.json}`` into the asset root
(use ``assets dev`` and ``SIM_EXAM_ASSETS``).
"""

import hashlib
import io
import json

import numpy as np
import trimesh
from PIL import Image
from scipy.interpolate import CubicSpline

from sim_exam.paths import asset_root

VERSION = "e3-porcelain-bowl-v1"
SIZE = np.array([0.1, 0.1, 0.04])
SOURCE = "common/generated/e3_ceramic_bowl/visual.glb"
COLLISION = "tasks/e3/bowl-collision.json"
OUTPUT = "tasks/e3/porcelain-bowl"
SECTIONS = 128
STEP_M = 0.0008
FOOT_R = 0.0185
RIM_RADIUS = 0.0014
# Linear base colour and roughness: white glaze, unglazed biscuit foot.
GLAZE = (0.86, 0.865, 0.85)
FOOT = (0.62, 0.57, 0.50)
GLAZE_ROUGHNESS = 0.08
FOOT_ROUGHNESS = 0.75
TEXTURE = (512, 256)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def surfaces(mesh):
    """Median (r, z) of the source's outer and inner walls, floor and base."""
    v = mesh.vertices * SIZE
    n = mesh.vertex_normals / SIZE
    n /= np.linalg.norm(n, axis=1)[:, None]
    r, z = np.hypot(v[:, 0], v[:, 1]), v[:, 2]
    radial = (n[:, 0] * v[:, 0] + n[:, 1] * v[:, 1]) / np.maximum(r, 1e-9)

    def by_height(selected, heights):
        points = []
        for h in heights:
            s = selected & (abs(z - h) < 0.001)
            if s.sum() >= 3:
                points.append((float(np.median(r[s])), float(h)))
        return points

    heights = np.arange(-0.018, 0.0181, 0.002)
    outer = by_height((radial > 0.3) & (z > -0.0185), heights)
    inner = by_height((radial < -0.3) & (z > -0.015), heights)
    floor = (n[:, 2] > 0.8) & (r < 0.02)
    base = (n[:, 2] < -0.8) & (r < FOOT_R)
    return (
        outer,
        inner[::-1],
        float(np.median(z[floor])),
        float(np.median(z[base])),
    )


def smooth(points, step):
    """Arc-length cubic spline through ``points``, resampled every ``step``."""
    points = np.asarray(points, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    spline = CubicSpline(s, points, bc_type="natural")
    return spline(np.linspace(0, s[-1], max(2, int(np.ceil(s[-1] / step)) + 1)))


def profile():
    """Profile segments (points, part) from the base centre to the floor centre."""
    mesh = trimesh.load(asset_root() / SOURCE, force="mesh")
    outer, inner, floor_z, base_z = surfaces(mesh)
    rim_z = 0.02 - RIM_RADIUS
    outer_r = outer[-1][0]
    inner_r = inner[0][0]
    centre = (outer_r + inner_r) / 2
    # The rim is a half round across the wall at its top.
    half = (outer_r - inner_r) / 2
    angles = np.linspace(0, np.pi, 24)
    rim = np.column_stack(
        [centre + half * np.cos(angles), rim_z + RIM_RADIUS * np.sin(angles)]
    )
    base = np.column_stack([np.linspace(0, FOOT_R, 40), np.full(40, base_z)])
    wall = smooth([(FOOT_R, base_z), *outer[:-1], (outer_r, rim_z)], STEP_M)
    lining = smooth([(inner_r, rim_z), *inner[1:], (0.022, floor_z)], STEP_M)
    floor = np.column_stack([np.linspace(0.022, 0, 50), np.full(50, floor_z)])
    return [
        (base, "foot"),
        (wall, "glaze"),
        (rim[1:-1], "glaze"),
        (lining, "glaze"),
        (floor[1:], "glaze"),
    ], dict(outer=outer, inner=inner, floor_z=floor_z, base_z=base_z)


def lathe(segments):
    """Revolve the profile; the base keeps a crease, the glaze is one smooth sheet."""
    sheets = [segments[0][0], np.vstack([p for p, _ in segments[1:]])]
    parts = ["foot", "glaze"]
    vertices, normals, uvs, faces, materials = [], [], [], [], []
    theta = np.linspace(0, 2 * np.pi, SECTIONS + 1)
    total = sum(np.linalg.norm(np.diff(s, axis=0), axis=1).sum() for s in sheets)
    travelled = 0.0
    for sheet, part in zip(sheets, parts):
        tangent = np.gradient(sheet, axis=0)
        # Walking outward along the base and then up and over the rim, the
        # surface normal is the tangent turned clockwise in (r, z).
        normal = np.column_stack([tangent[:, 1], -tangent[:, 0]])
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(sheet, axis=0), axis=1))]
        offset = len(np.concatenate(vertices)) if vertices else 0
        c, s = np.cos(theta), np.sin(theta)
        vertices.append(
            np.stack(
                [
                    sheet[:, :1] * c,
                    sheet[:, :1] * s,
                    sheet[:, 1:].repeat(len(theta), 1),
                ],
                -1,
            ).reshape(-1, 3)
        )
        normals.append(
            np.stack(
                [
                    normal[:, :1] * c,
                    normal[:, :1] * s,
                    normal[:, 1:].repeat(len(theta), 1),
                ],
                -1,
            ).reshape(-1, 3)
        )
        v = (travelled + length) / total
        uvs.append(
            np.stack(
                np.meshgrid(theta / (2 * np.pi), 1 - v, indexing="xy"), -1
            ).reshape(-1, 2)
        )
        travelled += length[-1]
        index = offset + np.arange(len(sheet) * len(theta)).reshape(len(sheet), -1)
        a, b = index[:-1, :-1], index[:-1, 1:]
        d, e = index[1:, :-1], index[1:, 1:]
        quads = np.concatenate(
            [np.stack([a, e, b], -1), np.stack([a, d, e], -1)]
        ).reshape(-1, 3)
        faces.append(quads)
        materials.append((part, v.min(), v.max()))
    vertices, normals = np.concatenate(vertices), np.concatenate(normals)
    faces = np.concatenate(faces)
    # Wind every triangle with its vertex normals (outward).
    cross = np.cross(
        vertices[faces[:, 1]] - vertices[faces[:, 0]],
        vertices[faces[:, 2]] - vertices[faces[:, 0]],
    )
    flip = np.einsum("ij,ij->i", cross, normals[faces].sum(1)) < 0
    faces[flip] = faces[flip][:, ::-1]
    return vertices, normals, np.concatenate(uvs), faces, materials


def textures(materials):
    """Base colour and metallic-roughness maps along the profile (v)."""
    width, height = TEXTURE
    rng = np.random.default_rng(31)
    # Image row i holds uv.y = 1 - (i + 0.5) / height, and uv.y = 1 - v.
    v = (np.arange(height) + 0.5) / height
    foot = np.zeros(height, bool)
    for part, low, high in materials:
        if part == "foot":
            foot |= (v >= low) & (v <= high)
    colour = np.where(foot[:, None], FOOT, GLAZE)[:, None, :].repeat(width, 1)
    # A faint speckle keeps the glaze from reading as plastic.
    colour = colour * (1 + rng.normal(0, 0.006, (height, width, 1)))
    srgb = np.where(
        colour <= 0.0031308, colour * 12.92, 1.055 * colour ** (1 / 2.4) - 0.055
    )
    base = Image.fromarray(np.uint8(np.clip(srgb, 0, 1) * 255 + 0.5))
    rough = np.where(foot, FOOT_ROUGHNESS, GLAZE_ROUGHNESS)[:, None].repeat(width, 1)
    mr = np.zeros((height, width, 3), np.uint8)
    mr[..., 1] = np.uint8(rough * 255 + 0.5)
    return base, Image.fromarray(mr)


def main():
    collision = json.loads((asset_root() / COLLISION).read_text())
    source = (asset_root() / SOURCE).read_bytes()
    if digest(source) != collision["source_sha256"]:
        raise SystemExit("The bowl collision was not fitted to this source mesh")
    segments, measured = profile()
    vertices, normals, uv, faces, materials = lathe(segments)
    base, mr = textures(materials)
    material = trimesh.visual.material.PBRMaterial(
        name="porcelain",
        baseColorTexture=base,
        metallicRoughnessTexture=mr,
        metallicFactor=1.0,
        roughnessFactor=1.0,
    )
    mesh = trimesh.Trimesh(vertices, faces, vertex_normals=normals, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    data = mesh.export(file_type="glb", include_normals=True)
    folder = asset_root() / OUTPUT
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "visual.glb").write_bytes(data)
    extent = vertices.max(0) - vertices.min(0)
    if np.any(extent > SIZE + 1e-6):
        raise SystemExit(f"Lathe {extent} exceeds the asset size {SIZE}")
    buffer = io.BytesIO()
    base.save(buffer, format="PNG")
    manifest = dict(
        schema="sim_exam.e3-porcelain-bowl.v1",
        generator=VERSION,
        units="metres, asset frame (bounding-box centre)",
        source=SOURCE,
        source_sha256=digest(source),
        collision=COLLISION,
        method=(
            "Lathe through the medians of the source mesh's outer wall, inner wall, "
            "inner floor and base (split by vertex normals); half-round rim; analytic "
            "normals; the collision is unchanged."
        ),
        material=dict(
            glaze_linear_rgb=GLAZE,
            glaze_roughness=GLAZE_ROUGHNESS,
            foot_linear_rgb=FOOT,
            foot_roughness=FOOT_ROUGHNESS,
            note="Qualitative glazed-porcelain appearance, not a measured BRDF.",
        ),
        sections=SECTIONS,
        triangles=len(faces),
        extent_m=extent.round(6).tolist(),
        measured_profile_m=measured,
        sha256=digest(data),
    )
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(folder / "visual.glb", len(faces), "triangles", extent.round(4).tolist())


if __name__ == "__main__":
    main()
