"""Author a low tabletop tray cart, with matched open-tray contact geometry.

Run with .venv-sim/bin/python scripts/assets/prepare-e1-cart.py.
Geometry is authored here; the supplied Sketchfab page is a design reference.
"""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
DEST = ASSETS / "tasks/e1/low-tray-cart-v2"
REFERENCE = "https://sketchfab.com/3d-models/utility-rolling-cart-with-tray-1edd9febfc124f3eba8de26b25483fbe"
CENTER_Z = 0.05
SUPPORT_Z = 0.09


def rounded_rectangle(width, depth, radius, z):
    points = []
    for x, y, start in [(1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)]:
        angle = np.deg2rad(np.linspace(start, start + 90, 13))
        points.extend(
            np.column_stack(
                [
                    x * (width / 2 - radius) + radius * np.cos(angle),
                    y * (depth / 2 - radius) + radius * np.sin(angle),
                    np.full(len(angle), z),
                ]
            )
        )
    return np.asarray(points)


def pan_mesh():
    rings = np.asarray(
        [
            rounded_rectangle(0.207, 0.147, 0.016, 0.088),
            rounded_rectangle(0.218, 0.158, 0.020, 0.098),
            rounded_rectangle(0.220, 0.160, 0.021, 0.099),
            rounded_rectangle(0.217, 0.157, 0.0195, 0.099),
            rounded_rectangle(0.201, 0.141, 0.013, SUPPORT_Z),
        ]
    )
    count = rings.shape[1]
    vertices = np.vstack([rings.reshape(-1, 3), [0, 0, 0.088], [0, 0, SUPPORT_Z]])
    faces = []
    for row in range(len(rings) - 1):
        for i in range(count):
            j = (i + 1) % count
            a, b, c, d = (
                row * count + i,
                row * count + j,
                (row + 1) * count + i,
                (row + 1) * count + j,
            )
            faces.extend([[a, b, c], [b, d, c]])
    for i in range(count):
        j = (i + 1) % count
        faces.extend(
            [
                [len(vertices) - 2, j, i],
                [len(vertices) - 1, 4 * count + i, 4 * count + j],
            ]
        )
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    mesh.fix_normals()
    # The bottom is one thin convex plate. Each side strip is a separate hull,
    # leaving the tray's entire open cavity available for physical placement.
    floor = trimesh.convex.convex_hull(np.vstack([rings[0], rings[-1]]))
    walls = [
        trimesh.convex.convex_hull(rings[:, [i, (i + 1) % count]].reshape(-1, 3))
        for i in range(count)
    ]
    return mesh, [floor, *walls]


def rounded_box(size, position, radius=0.0015):
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=radius)
    half = np.asarray(size) / 2 - radius
    points = [
        sphere.vertices + half * (2 * np.array(sign) - 1)
        for sign in np.ndindex(2, 2, 2)
    ]
    mesh = trimesh.convex.convex_hull(np.vstack(points))
    mesh.apply_translation(position)
    return mesh


def cylinder(radius, height, position, rotation=None):
    mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=48)
    if rotation is not None:
        mesh.apply_transform(rotation)
    mesh.apply_translation(position)
    return mesh


def segment(start, end, radius):
    mesh = trimesh.creation.cylinder(radius=radius, segment=[start, end], sections=32)
    return mesh


def hull_record(mesh, *, friction=0.08):
    mesh = mesh.convex_hull
    vertices = mesh.vertices - [0, 0, CENTER_Z]
    return {
        "shape": "convex",
        "vertices": vertices.tolist(),
        "faces": mesh.faces.tolist(),
        "friction": friction,
    }


def main():
    spec = importlib.util.spec_from_file_location(
        "palette", ROOT / "scripts/assets/palette.py"
    )
    palette = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(palette)
    meshes, colors, metals, roughs, colliders = [], [], [], [], []
    groups = {}

    def add(mesh, color, metal, rough, *, collision=False, friction=0.08, group="base"):
        # Preserve the flat tray floor and round only the shallow bends.
        smooth = trimesh.graph.smooth_shade(
            mesh, angle=np.deg2rad(35), facet_minarea=20
        )
        meshes.append(smooth)
        colors.extend([color] * len(smooth.faces))
        metals.extend([metal] * len(smooth.faces))
        roughs.extend([rough] * len(smooth.faces))
        groups.setdefault(group, []).append((smooth, color, metal, rough))
        if collision:
            colliders.append(hull_record(mesh, friction=friction))

    gold, black, rubber, steel = (
        [188, 164, 128],
        [33, 36, 38],
        [25, 27, 29],
        [142, 149, 152],
    )
    tray, tray_contacts = pan_mesh()
    add(tray, gold, 0.82, 0.31)
    colliders.extend(hull_record(m, friction=0.55) for m in tray_contacts)

    # A rolled metal lip, separate from the pressed tray shell.
    line = rounded_rectangle(0.2176, 0.1576, 0.0198, 0.0988)
    tangent = np.roll(line, -1, axis=0) - np.roll(line, 1, axis=0)
    normal = np.column_stack([tangent[:, 1], -tangent[:, 0], np.zeros(len(line))])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    angle = np.arange(12) * 2 * np.pi / 12
    vertices = line[:, None] + 0.0012 * (
        normal[:, None] * np.cos(angle)[None, :, None]
        + np.array([0, 0, 1]) * np.sin(angle)[None, :, None]
    )
    faces = []
    for i in range(len(line)):
        for j in range(12):
            a, b = i * 12 + j, i * 12 + (j + 1) % 12
            c, d = (
                ((i + 1) % len(line)) * 12 + j,
                ((i + 1) % len(line)) * 12 + (j + 1) % 12,
            )
            faces.extend([[a, b, c], [b, d, c]])
    rim = trimesh.Trimesh(vertices=vertices.reshape(-1, 3), faces=faces, process=True)
    rim.fix_normals()
    add(rim, [205, 183, 145], 0.88, 0.24)

    add(
        rounded_box([0.055, 0.040, 0.004], [0, 0, 0.086], 0.001),
        black,
        0.12,
        0.36,
        collision=True,
    )
    add(cylinder(0.009, 0.046, [0, 0, 0.051]), black, 0.08, 0.32, collision=True)
    add(cylinder(0.007, 0.011, [0, 0, 0.0795]), black, 0.12, 0.30, collision=True)
    add(cylinder(0.0102, 0.005, [0, 0, 0.0725]), black, 0.12, 0.36, collision=True)
    add(cylinder(0.015, 0.010, [0, 0, 0.027]), black, 0.08, 0.38, collision=True)
    # Height-adjustment knob and collar remain readable on the shortened stem.
    tilt = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    add(cylinder(0.0025, 0.008, [0, -0.012, 0.07], tilt), steel, 0.8, 0.28)
    add(
        rounded_box([0.012, 0.005, 0.007], [0, -0.017, 0.07], 0.0015),
        black,
        0.05,
        0.38,
        collision=True,
    )

    caster_positions = []
    for index, (sx, sy) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
        pivot = np.array([sx * 0.075, sy * 0.051, 0.0])
        caster_positions.append(pivot.tolist())
        start, end = [sx * 0.006, sy * 0.004, 0.027], [pivot[0], pivot[1], 0.027]
        add(segment(start, end, 0.0065), black, 0.06, 0.34, collision=True)
        cap = trimesh.creation.icosphere(subdivisions=2, radius=0.0065)
        cap.apply_translation(end)
        add(cap, black, 0.06, 0.34)
        add(
            cylinder(0.0045, 0.008, pivot + [0, 0, 0.021]),
            steel,
            0.75,
            0.30,
            collision=True,
        )
        # Twin-wheel swivel caster, aligned with the L1 initial travel direction.
        yaw = Rotation.from_euler("z", np.pi / 2).as_matrix()

        def caster(mesh):
            mesh.vertices = mesh.vertices @ yaw.T + pivot
            return mesh

        for side in [-1, 1]:
            add(
                caster(
                    rounded_box(
                        [0.013, 0.0028, 0.014], [-0.002, side * 0.0092, 0.016], 0.0009
                    )
                ),
                black,
                0.15,
                0.35,
                collision=True,
                group=f"fork_{index}",
            )
            profile = np.array(
                [
                    [0.0045, -0.0025],
                    [0.0088, -0.0025],
                    [0.0104, -0.0019],
                    [0.011, -0.0009],
                    [0.011, 0.0009],
                    [0.0104, 0.0019],
                    [0.0088, 0.0025],
                    [0.0045, 0.0025],
                ]
            )
            tire = trimesh.creation.revolve(profile, sections=48)
            tire.apply_transform(tilt)
            tire.apply_translation([-0.0035, side * 0.0052, 0.011])
            add(
                caster(tire),
                rubber,
                0.0,
                0.63,
                collision=True,
                friction=0.025,
                group=f"wheel_{index}",
            )
            hub = cylinder(0.0045, 0.0052, [-0.0035, side * 0.0052, 0.011], tilt)
            add(caster(hub), steel, 0.72, 0.30, group=f"wheel_{index}")
            # Molded radial hub details make the small wheels' roll readable.
            for phase in np.arange(5) * 2 * np.pi / 5:
                spoke = rounded_box([0.0048, 0.0005, 0.0008], [0, 0, 0], 0.00015)
                spoke.apply_transform(
                    trimesh.transformations.rotation_matrix(phase, [0, 1, 0])
                )
                spoke.apply_translation([-0.0035, side * 0.00795, 0.011])
                add(caster(spoke), [48, 51, 53], 0.15, 0.48, group=f"wheel_{index}")
            bolt = cylinder(0.0018, 0.001, [-0.0035, side * 0.0109, 0.011], tilt)
            add(caster(bolt), steel, 0.85, 0.24, group=f"fork_{index}")

    whole = trimesh.util.concatenate(meshes)
    whole.apply_translation([0, 0, -CENTER_Z])
    textured = palette.palette_mesh(whole, np.asarray(colors), metals, roughs)
    DEST.mkdir(parents=True, exist_ok=True)
    path = DEST / "visual.glb"
    textured.export(path)

    def export_group(name, origin, yaw=0.0):
        entries = groups[name]
        mesh = trimesh.util.concatenate([entry[0] for entry in entries])
        # Apply a rigid inverse frame change; retain the authored crease normals.
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler("z", -yaw).as_matrix()
        transform[:3, 3] = -transform[:3, :3] @ origin
        mesh.apply_transform(transform)
        rgb, metallic, roughness = [], [], []
        for part, c, m, r in entries:
            rgb.extend([c] * len(part.faces))
            metallic.extend([m] * len(part.faces))
            roughness.extend([r] * len(part.faces))
        destination = DEST / f"{name}.glb"
        palette.palette_mesh(mesh, np.asarray(rgb), metallic, roughness).export(
            destination
        )
        return {
            "shape": "mesh",
            "path": str(destination.relative_to(ASSETS)),
            "mesh_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            "preserve_material": True,
            "preserve_vertex_normals": True,
        }

    rig = {
        "type": "rolling_casters_v1",
        "base_visual": export_group("base", np.array([0, 0, CENTER_Z])),
        "wheel_radius_m": 0.011,
        "trail_m": 0.0035,
        "alignment_distance_m": 0.012,
        "initial_heading_rad": np.pi / 2,
        "casters": [],
    }
    for index, pivot in enumerate(caster_positions):
        pivot = np.asarray(pivot)
        rig["casters"].append(
            {
                "pivot_m": (pivot - [0, 0, CENTER_Z]).tolist(),
                "fork_visual": export_group(f"fork_{index}", pivot, np.pi / 2),
                "wheel_visual": export_group(
                    f"wheel_{index}", pivot + [0, -0.0035, 0.011], np.pi / 2
                ),
            }
        )
    collision_path = DEST / "collision.json"
    collision_path.write_text(json.dumps({"parts": colliders}, indent=2) + "\n")
    manifest = {
        "revision": "e1-low-tray-cart-v2",
        "generator": "scripts/assets/prepare-e1-cart.py",
        "provenance": {
            "reference_url": REFERENCE,
            "reference_title": "Utility Rolling Cart with Tray — HQ3DMOD",
            "source": "Original procedural geometry and PBR palette authored for RoboBench from the user-provided visual reference; no third-party model or texture files imported.",
        },
        "visual": {
            "file": "visual.glb",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "preserve_vertex_normals": True,
        },
        "collision": {
            "file": "collision.json",
            "sha256": hashlib.sha256(collision_path.read_bytes()).hexdigest(),
            "part_count": len(colliders),
            "method": "Thin convex floor and separate tray wall strips; component hulls for the post, feet and caster assemblies; no hull across the tray cavity.",
        },
        "size_m": whole.extents.tolist(),
        "bounds_m": whole.bounds.tolist(),
        "body_origin_above_table_m": CENTER_Z,
        "tray_support_above_table_m": SUPPORT_Z,
        "caster_pivots_above_table_m": caster_positions,
        "caster_count": 4,
        "wheel_diameter_m": 0.022,
        "wheel_physics": "Caster assemblies are rigid contact proxies on the force-driven planar carrier. Independent swivel/rolling joints are not simulated.",
        "visual_rig": rig,
        "wheel_animation": "Derived from measured carrier displacement: distance/radius roll and distance-smoothed caster heading; visual kinematics, not simulated wheel joints.",
        "materials": {
            "tray": "Champagne metal, metallic=0.82, roughness=0.31",
            "frame": "Black coated metal",
            "tires": "Dark rubber, roughness=0.63",
            "parameters_are_estimated": True,
        },
        "triangles": len(textured.faces),
    }
    (DEST / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                "output": str(DEST),
                "size_m": manifest["size_m"],
                "triangles": len(textured.faces),
                "collision_parts": len(colliders),
            }
        )
    )


if __name__ == "__main__":
    main()
