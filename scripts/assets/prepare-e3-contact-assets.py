"""Fit hollow collision parts to the Tripo bowl; author a woven serving mat."""

import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
OUT = ASSETS / "tasks/e3"


def prepare_bowl():
    source = ASSETS / "common/generated/e3_ceramic_bowl/visual.glb"
    mesh = trimesh.load(source, force="mesh")
    mesh.vertices *= [0.1, 0.1, 0.04]
    parts = []

    def add(piece):
        hull = piece.convex_hull
        parts.append(
            dict(
                shape="convex",
                vertices=hull.vertices.tolist(),
                faces=hull.faces.tolist(),
            )
        )

    # A floor plus small wall patches: never convexify the entire open bowl.
    add(mesh.slice_plane([0, 0, -0.0155], [0, 0, -1]))
    for lo, hi in zip([-0.0155, -0.008, 0.004], [-0.008, 0.004, 0.021]):
        band = mesh.slice_plane([0, 0, lo], [0, 0, 1]).slice_plane(
            [0, 0, hi], [0, 0, -1]
        )
        for a in np.arange(24) * 2 * np.pi / 24:
            b = a + 2 * np.pi / 24
            piece = band.slice_plane([0, 0, 0], [-np.sin(a), np.cos(a), 0])
            piece = piece.slice_plane([0, 0, 0], [np.sin(b), -np.cos(b), 0])
            add(piece)
    # Highest ceramic surface below a footprint corner, conservatively over
    # all azimuths. Food boxes must clear the tapered inner wall, not only floor.
    profile = []
    hulls = [ConvexHull(part["vertices"]).equations for part in parts]
    angles = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    for radius in np.linspace(0, 0.04, 41):
        points = radius * np.stack([np.cos(angles), np.sin(angles)], axis=-1)
        support = -0.02
        for planes in hulls:
            nz = planes[:, 2]
            rhs = -planes[:, 3, None] - planes[:, :2] @ points.T
            upper = nz > 1e-8
            lower = nz < -1e-8
            flat = ~(upper | lower)
            hi = np.min(rhs[upper] / nz[upper, None], axis=0)
            lo = np.max(rhs[lower] / nz[lower, None], axis=0)
            valid = (hi >= lo - 1e-9) & np.all(rhs[flat] >= -1e-9, axis=0)
            if valid.any():
                support = max(support, float(np.max(hi[valid])))
        profile.append([float(radius), support])
    (OUT / "bowl-collision.json").write_text(
        json.dumps(
            dict(
                source=str(source.relative_to(ASSETS)),
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                units="metres",
                method="floor + 24 angular sectors x 3 height bands, convex hull of clipped visual surface",
                parts=parts,
                interior_support_profile_m=profile,
            ),
            indent=2,
        )
        + "\n"
    )


def prepare_mat():
    # Rounded perimeter with a small bevel catches light at the stitched edge.
    vertices = []
    for z, inset in [(-0.003, 0.0006), (-0.0024, 0), (0.0024, 0), (0.003, 0.0006)]:
        r = 0.008 - inset
        for cx, cy, start in [
            (0.082, 0.132, 0),
            (-0.082, 0.132, 90),
            (-0.082, -0.132, 180),
            (0.082, -0.132, 270),
        ]:
            for a in np.deg2rad(np.linspace(start, start + 90, 13)):
                vertices.append([cx + r * np.cos(a), cy + r * np.sin(a), z])
    n = 52
    faces = []
    for j in range(3):
        for i in range(n):
            k = (i + 1) % n
            faces.extend(
                [
                    [j * n + i, j * n + k, (j + 1) * n + k],
                    [j * n + i, (j + 1) * n + k, (j + 1) * n + i],
                ]
            )
    vertices.extend([[0, 0, -0.003], [0, 0, 0.003]])
    for i in range(n):
        k = (i + 1) % n
        faces.extend([[4 * n, k, i], [4 * n + 1, 3 * n + i, 3 * n + k]])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    h, w = 2048, 1536
    y, x = np.mgrid[:h, :w]
    xm, ym = x / (w - 1) * 0.18, y / (h - 1) * 0.28
    source = OUT / "linen-source"

    def sample(name):
        pixels = np.asarray(Image.open(source / name).convert("RGB")) / 255.0
        iy = ((ym / 0.27 + 0.13) % 1 * (pixels.shape[0] - 1)).astype(int)
        ix = ((xm / 0.27 + 0.17) % 1 * (pixels.shape[1] - 1)).astype(int)
        return pixels[iy, ix]

    diffuse = sample("Diffuse.jpg")
    luminance = diffuse.mean(axis=-1)
    detail = np.clip(luminance / np.median(luminance), 0.5, 1.5) ** 1.5
    color = detail[..., None] * np.array([183, 169, 142])
    # Rounded signed distance follows the actual 8 mm corner, including stitches.
    qx, qy = abs(xm - 0.09) - 0.082, abs(ym - 0.14) - 0.132
    edge = 0.008 - (
        np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
        + np.minimum(np.maximum(qx, qy), 0)
    )
    binding = edge < 0.004
    color[binding] = detail[binding, None] * np.array([88, 96, 75])
    stitch = (abs(edge - 0.0025) < 0.00018) & (np.mod(xm + ym, 0.0028) < 0.0018)
    color[stitch] = [196, 187, 157]
    base = Image.fromarray(np.uint8(np.clip(color, 0, 255)))
    normals = sample("nor_gl.jpg") * 2 - 1
    normals[..., :2] *= 0.65
    # A shallow seam at the binding edge, not a painted shadow.
    seam = -0.00013 * np.exp(-(((edge - 0.0042) / 0.00045) ** 2))
    dy, dx = np.gradient(seam, 0.28 / h, 0.18 / w)
    normals[..., 0] -= dx
    normals[..., 1] += dy
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    normal = Image.fromarray(np.uint8(np.clip((normals * 0.5 + 0.5) * 255, 0, 255)))
    mr = np.zeros((h, w, 3), dtype=np.uint8)
    mr[..., 0] = 255
    roughness = np.clip(0.62 + 0.3 * sample("Rough.jpg")[..., 0], 0.62, 0.95)
    roughness[binding] = 0.83
    mr[..., 1] = np.uint8(roughness * 255)
    rough = Image.fromarray(mr)
    mesh.visual = trimesh.visual.texture.TextureVisuals(
        uv=np.asarray(mesh.vertices)[:, :2] / [0.18, 0.28] + 0.5,
        material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=base,
            normalTexture=normal,
            metallicRoughnessTexture=rough,
            metallicFactor=0,
            roughnessFactor=1,
            alphaMode="OPAQUE",
        ),
    )
    mesh.export(OUT / "serving-mat.glb")
    hull = mesh.convex_hull
    (OUT / "serving-mat-collision.json").write_text(
        json.dumps(
            dict(
                shape="convex",
                vertices=hull.vertices.tolist(),
                faces=hull.faces.tolist(),
            ),
            indent=2,
        )
        + "\n"
    )
    base.save(OUT / "serving-mat-basecolor.png")
    normal.save(OUT / "serving-mat-normal.png")
    rough.save(OUT / "serving-mat-metallic-roughness.png")
    (OUT / "serving-mat-provenance.json").write_text(
        json.dumps(
            dict(
                source="Poly Haven rough_linen CC0 photographed fabric; recolored oatmeal with olive binding",
                source_record="linen-source/provenance.json",
                size_m=[0.18, 0.28, 0.006],
                corner_radius_m=0.008,
                texture_scale_m=0.27,
                materials="photographed linen albedo, OpenGL normals, roughness; inset stitched binding",
                sha256=hashlib.sha256(
                    (OUT / "serving-mat.glb").read_bytes()
                ).hexdigest(),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    prepare_bowl()
    prepare_mat()
