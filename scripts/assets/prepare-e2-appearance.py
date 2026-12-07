"""Bake the E2 labyrinth tray and steel ball visuals as PBR GLBs.

The tray geometry is rebuilt exactly (smooth arcs, no voxel walls) from the
authored layout in ``sim_exam/tasks/d3/geometry.py``; physics keeps the
analytic convex parts. Wood maps derive from the verified CC0 Poly Haven
``wood_table_001`` source used by the other wooden task assets.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import shapely
import trimesh
from PIL import Image
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
sys.path.insert(0, str(ROOT))

from sim_exam.tasks.d3 import APPEARANCE_FOLDER, APPEARANCE_REVISION  # noqa: E402
from sim_exam.tasks.d3 import geometry as G  # noqa: E402

SOURCE = ASSETS / "render/offline-materials/source/wood_table_001"
TILE_M = 0.42


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sector(inner, outer, start_deg, end_deg, step_deg=1.0):
    """Annulus sector polygon between two angles (degrees, CCW)."""
    count = max(2, int(np.ceil((end_deg - start_deg) / step_deg)) + 1)
    angles = np.radians(np.linspace(start_deg, end_deg, count))
    outer_arc = np.column_stack((outer * np.cos(angles), outer * np.sin(angles)))
    inner_arc = np.column_stack((inner * np.cos(angles), inner * np.sin(angles)))[::-1]
    return Polygon(np.vstack((outer_arc, inner_arc)))


def rectangle(inner, outer, deg, thickness):
    angle = np.radians(deg)
    u = np.array([np.cos(angle), np.sin(angle)])
    v = np.array([-u[1], u[0]]) * thickness / 2
    return Polygon([inner * u - v, outer * u - v, outer * u + v, inner * u + v])


def wall_polygon(layout):
    pieces = [Point(0, 0).buffer(layout.hub_radius, resolution=64)]
    for wall, radius in enumerate(layout.walls):
        for start, end in G.closed_arcs(G.wall_openings(layout, wall)):
            pieces.append(
                sector(
                    radius - G.WALL_THICKNESS / 2,
                    radius + G.WALL_THICKNESS / 2,
                    start,
                    end,
                )
            )
    for corridor, deg in layout.stops:
        inner, outer = layout.corridor_bounds(corridor)
        pieces.append(
            rectangle(
                inner - G.WALL_THICKNESS / 2,
                outer + G.WALL_THICKNESS / 2,
                deg,
                G.WALL_THICKNESS,
            )
        )
    return unary_union(pieces)


def rim_polygon(layout):
    arcs = G.closed_arcs(G.wall_openings(layout, len(layout.walls)))
    return unary_union([sector(G.RIM_INNER, G.RIM_OUTER, s, e) for s, e in arcs])


def extrude(shape, bottom, top):
    """Extrude polygons (with holes) using constrained Delaunay caps."""
    polygons = list(shape.geoms) if hasattr(shape, "geoms") else [shape]
    vertices, faces, index = [], [], {}

    def vertex(x, y, z):
        key = (round(x, 7), round(y, 7), round(z, 7))
        if key not in index:
            index[key] = len(vertices)
            vertices.append([x, y, z])
        return index[key]

    for polygon in polygons:
        polygon = orient(polygon, 1.0)
        for tri in shapely.constrained_delaunay_triangles(polygon).geoms:
            (ax, ay), (bx, by), (cx, cy) = tri.exterior.coords[:3]
            if (bx - ax) * (cy - ay) - (by - ay) * (cx - ax) < 0:
                (bx, by), (cx, cy) = (cx, cy), (bx, by)
            faces.append(
                [vertex(ax, ay, top), vertex(bx, by, top), vertex(cx, cy, top)]
            )
            faces.append(
                [vertex(ax, ay, bottom), vertex(cx, cy, bottom), vertex(bx, by, bottom)]
            )
        for ring in [polygon.exterior, *polygon.interiors]:
            coords = list(ring.coords)
            for (x0, y0), (x1, y1) in zip(coords[:-1], coords[1:]):
                b0, b1 = vertex(x0, y0, bottom), vertex(x1, y1, bottom)
                t0, t1 = vertex(x0, y0, top), vertex(x1, y1, top)
                faces.append([b0, b1, t1])
                faces.append([b0, t1, t0])
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def tray_meshes(layout):
    """Return {material name: mesh} for one level's tray."""
    floor = extrude(
        Point(0, 0).buffer(G.FLOOR_RADIUS, resolution=96), -G.FLOOR_THICKNESS, 0
    )
    walls = [
        extrude(wall_polygon(layout), 0, G.WALL_HEIGHT),
        extrude(rim_polygon(layout), 0, G.RIM_HEIGHT),
    ]
    for deg in G.LUG_ANGLES_DEG:
        walls.append(
            extrude(
                rectangle(G.RIM_INNER + 0.002, G.HANDLE_RADIUS, deg, 0.016),
                G.RIM_HEIGHT,
                G.HANDLE_Z,
            )
        )
    torus = trimesh.creation.torus(
        major_radius=G.HANDLE_RADIUS,
        minor_radius=G.HANDLE_TUBE / 2,
        major_sections=128,
        minor_sections=32,
    )
    torus.apply_translation([0, 0, G.HANDLE_Z])
    walls.append(torus)
    cover = trimesh.creation.annulus(
        r_min=G.RIM_INNER,
        r_max=G.COVER_RADIUS,
        height=G.COVER_THICKNESS,
        sections=128,
    )
    cover.apply_translation([0, 0, G.COVER_Z])
    return {
        "Oiled birch floor": floor,
        "Walnut walls": trimesh.util.concatenate(walls),
        "Acrylic cover edge": cover,
    }


def planar_uv(mesh, tile, offset):
    """Metric planar UVs per dominant face axis; grain follows local +x."""
    uv = []
    for tri, n in zip(mesh.triangles, mesh.face_normals):
        dominant = int(np.argmax(abs(n)))
        axes = [1, 0] if dominant == 2 else [1, 2] if dominant == 0 else [0, 2]
        uv.extend(tri[:, axes] / tile + offset)
    return np.asarray(uv)


def unweld(mesh):
    mesh = trimesh.graph.smooth_shade(mesh)
    return trimesh.Trimesh(
        mesh.triangles.reshape(-1, 3),
        np.arange(len(mesh.faces) * 3).reshape(-1, 3),
        vertex_normals=mesh.vertex_normals[mesh.faces].reshape(-1, 3),
        process=False,
    )


def image(array):
    return Image.fromarray(np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8))


def wood_maps(size):
    provenance = json.loads((SOURCE / "provenance.json").read_text())
    maps = {}
    for entry in provenance["maps"]:
        path = SOURCE / entry["file"]
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Source checksum mismatch: {path}")
        with Image.open(path) as source:
            maps[entry["role"]] = (
                np.asarray(
                    source.convert("RGB").resize((size, size), Image.LANCZOS)
                ).astype(np.float32)
                / 255
            )
    return provenance, maps


def wood_material(name, maps, tone, spread, roughness, normal_scale):
    luma = maps["diff"].mean(axis=2)
    grain = luma - np.median(luma)
    base = np.array(tone) + grain[..., None] * np.array(spread)
    rough = roughness + maps["rough"].mean(axis=2) * 0.12
    normal = maps["nor_gl"] * 2 - 1
    normal[..., :2] *= normal_scale
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    return trimesh.visual.material.PBRMaterial(
        name=name,
        baseColorFactor=[1.0, 1.0, 1.0, 1.0],
        baseColorTexture=image(base),
        normalTexture=image(normal * 0.5 + 0.5),
        metallicRoughnessTexture=image(
            np.stack([np.ones_like(rough), rough, np.zeros_like(rough)], axis=-1)
        ),
        metallicFactor=0.0,
        roughnessFactor=1.0,
        alphaMode="OPAQUE",
    )


def export_tray(layout, path, materials):
    scene = trimesh.Scene()
    offsets = {
        "Oiled birch floor": np.array([0.13, 0.31]),
        "Walnut walls": np.array([0.71, 0.08]),
        "Acrylic cover edge": np.array([0.0, 0.0]),
    }
    for index, (name, mesh) in enumerate(tray_meshes(layout).items()):
        mesh = unweld(mesh)
        mesh.visual = trimesh.visual.texture.TextureVisuals(
            uv=planar_uv(mesh, TILE_M, offsets[name]), material=materials[name]
        )
        scene.add_geometry(mesh, node_name=f"part_{index}", geom_name=name)
    path.write_bytes(scene.export(file_type="glb"))


def export_ball(path):
    mesh = trimesh.creation.icosphere(subdivisions=4, radius=G.BALL_DIAMETER / 2)
    uv = mesh.vertices[:, :2] / G.BALL_DIAMETER + 0.5
    mesh.visual = trimesh.visual.texture.TextureVisuals(
        uv=uv,
        material=trimesh.visual.material.PBRMaterial(
            name="Polished chrome steel",
            baseColorFactor=[0.83, 0.84, 0.86, 1.0],
            metallicFactor=1.0,
            roughnessFactor=0.18,
            alphaMode="OPAQUE",
        ),
    )
    path.write_bytes(mesh.export(file_type="glb"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--texture-size", type=int, default=512)
    args = parser.parse_args()
    dest = ASSETS / APPEARANCE_FOLDER
    dest.mkdir(parents=True, exist_ok=True)
    provenance, maps = wood_maps(args.texture_size)
    materials = {
        "Oiled birch floor": wood_material(
            "Oiled birch floor",
            maps,
            tone=[0.78, 0.63, 0.42],
            spread=[0.55, 0.48, 0.38],
            roughness=0.38,
            normal_scale=0.22,
        ),
        "Walnut walls": wood_material(
            "Walnut walls",
            maps,
            tone=[0.33, 0.20, 0.12],
            spread=[0.42, 0.30, 0.20],
            roughness=0.46,
            normal_scale=0.18,
        ),
        "Acrylic cover edge": trimesh.visual.material.PBRMaterial(
            name="Acrylic cover edge",
            baseColorFactor=[0.88, 0.92, 0.95, 1.0],
            metallicFactor=0.0,
            roughnessFactor=0.08,
            alphaMode="OPAQUE",
        ),
    }
    records = {}
    for level in [1, 2, 3]:
        path = dest / f"maze-l{level}.glb"
        export_tray(G.layout(level), path, materials)
        records[path.name] = {"sha256": digest(path), "level": level}
    ball = dest / "steel-ball.glb"
    export_ball(ball)
    records[ball.name] = {"sha256": digest(ball)}
    manifest = {
        "revision": APPEARANCE_REVISION,
        "recipe_sha256": digest(Path(__file__)),
        "generator": "scripts/assets/prepare-e2-appearance.py",
        "source": provenance,
        "derivation": {
            "floor": "Oiled birch tone over photographed grain; satin roughness",
            "walls": "Walnut tone over the same grain; hub, ring walls, stop walls, rim, lugs and torus handle",
            "cover": "Only the acrylic plate edge is drawn; the renderer has no refraction",
            "ball": "Untextured chrome steel PBR (metallic 1.0, roughness 0.18)",
            "texture_tile_m": TILE_M,
            "uv": "Metric planar projection per dominant face axis",
        },
        "physics": "No collision, mass, pose, layout or scoring change; collision parts remain the authored convex solids",
        "assets": records,
    }
    (dest / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    print(f"Prepared {len(records)} E2 GLBs: {dest}")


if __name__ == "__main__":
    main()
