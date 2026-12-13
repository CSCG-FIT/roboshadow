"""Fit physical convex contact surfaces to every installed D2 product mesh."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
sys.path.insert(0, str(ROOT))
OUTPUT = ASSETS / "tasks/d2/contacts-v8"


def convex(points, maximum=64):
    # Weld submicrometre clipping duplicates before triangulating the hull.
    # Otherwise near-zero-area faces can leave a non-watertight exported shell.
    points = np.unique(np.round(np.asarray(points), 7), axis=0)
    points = points[ConvexHull(points).vertices]
    if len(points) > maximum:
        selected = list(
            dict.fromkeys(
                [int(f(points[:, i])) for i in range(3) for f in [np.argmin, np.argmax]]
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
    polytope = ConvexHull(points)
    faces = polytope.simplices.copy()
    cross = np.cross(
        points[faces[:, 1]] - points[faces[:, 0]],
        points[faces[:, 2]] - points[faces[:, 0]],
    )
    flip = np.einsum("ij,ij->i", cross, polytope.equations[:, :3]) < 0
    faces[flip] = faces[flip][:, ::-1]
    mesh = trimesh.Trimesh(vertices=points, faces=faces, process=False)
    mesh.remove_unreferenced_vertices()
    assert mesh.is_watertight and mesh.is_winding_consistent
    return mesh


def support_patch(solid):
    """Use an inset analytic support face within a 0.4 mm base strip.

    A dense convex mesh's almost coplanar bottom facets can switch contact
    normals in single precision. The inscribed box supplies a flat support
    patch; the visible footprint is approximated only inside this thin strip.
    """
    bottom = solid.bounds[0, 2]
    height = 0.0004
    section = solid.section(
        plane_origin=[0, 0, bottom + height / 2], plane_normal=[0, 0, 1]
    )
    points = section.vertices[:, :2]
    equations = ConvexHull(points).equations
    center, extent = points.mean(0), np.ptp(points, axis=0)
    for fraction in np.linspace(0.9, 0.1, 17):
        corners = center + np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) * (
            extent * fraction / 2
        )
        if np.max(corners @ equations[:, :2].T + equations[:, 2]) <= 0:
            break
    else:
        raise ValueError("No inscribed D2 support patch")
    clipped = convex(solid.slice_plane([0, 0, bottom + height], [0, 0, 1]).vertices)
    part = {
        "shape": "box",
        "size": [*(extent * fraction), height],
        "position": [*center, bottom + height / 2],
    }
    patch = trimesh.creation.box(extents=part["size"])
    patch.apply_translation(part["position"])
    return clipped, patch, part


def main():
    from sim_exam.core.assets import geometry_mesh
    from sim_exam.tasks import generate_scene

    scene = generate_scene("S4", 3, 0, variant=0)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    catalog = {}
    for body in scene.bodies:
        asset = scene.assets[body["asset_id"]]
        if "sku" not in asset or asset["sku"] in catalog:
            continue
        mesh = geometry_mesh(asset["visual"][0])
        mesh.merge_vertices(merge_tex=True, merge_norm=True)
        bottom, top = mesh.bounds[:, 2]
        visual_bounds = mesh.bounds.copy()
        support_trim = 0.0
        if "sku" in asset:
            # Remove only submillimetre generated base noise. A fitted flat
            # support patch avoids balancing a rigid bottle on one noisy vertex.
            center = visual_bounds.mean(0)[:2]
            for tolerance in [0.0001, 0.0002, 0.0003, 0.0005]:
                section = mesh.section(
                    plane_origin=[0, 0, bottom + tolerance], plane_normal=[0, 0, 1]
                )
                if section is None or len(section.vertices) < 3:
                    continue
                hull2 = ConvexHull(section.vertices[:, :2])
                if (
                    np.max(hull2.equations[:, :2] @ center + hull2.equations[:, 2])
                    < -0.002
                ):
                    support_trim = tolerance
                    mesh = mesh.slice_plane([0, 0, bottom + tolerance], [0, 0, 1])
                    bottom += tolerance
                    break
        # Keep shoulders, narrow necks and caps distinct. These are clipped
        # surface bands, not cylinders sized to a visual bounding box.
        fractions = (
            np.linspace(0, 1, 25).tolist()
            if asset["sku"] in {"orange juice", "apple juice", "milk", "water"}
            else [0, 0.12, 0.88, 1]
        )
        edges = bottom + (top - bottom) * np.asarray(fractions)
        parts, solids = [], []
        for low, high in zip(edges[:-1], edges[1:]):
            clipped = mesh.slice_plane([0, 0, low - 1e-8], [0, 0, 1])
            clipped = clipped.slice_plane([0, 0, high + 1e-8], [0, 0, -1])
            solid = convex(clipped.vertices)
            solids.append(solid)
            parts.append(
                {
                    "shape": "convex",
                    "vertices": solid.vertices.tolist(),
                    "faces": solid.faces.tolist(),
                }
            )
        solids[0], foot, foot_part = support_patch(solids[0])
        parts[0] = {
            "shape": "convex",
            "vertices": solids[0].vertices.tolist(),
            "faces": solids[0].faces.tolist(),
        }
        solids.append(foot)
        parts.append(foot_part)
        volumes = np.array([s.volume for s in solids])
        centers = np.array([s.center_mass for s in solids])
        com = np.average(centers, axis=0, weights=volumes)
        inertia = np.zeros((3, 3))
        for solid, volume, center in zip(solids, volumes, centers):
            delta = center - com
            inertia += solid.moment_inertia + volume * (
                np.dot(delta, delta) * np.eye(3) - np.outer(delta, delta)
            )
        vertices = np.concatenate([s.vertices for s in solids])
        bounds = np.array([vertices.min(0), vertices.max(0)])
        result = {
            "sku": asset["sku"],
            "source_visual": asset["visual"][0],
            "nominal_fit_size": asset.get("visual_fit_size", asset["size"]),
            "size": (visual_bounds[1] - visual_bounds[0]).tolist(),
            "bounds": visual_bounds.tolist(),
            "contact_bounds": bounds.tolist(),
            "support_plane_tolerance_m": support_trim,
            "support_patch_height_m": foot_part["size"][2],
            "center_of_mass": com.tolist(),
            "inertia_per_unit_mass": (inertia / volumes.sum()).tolist(),
            "collision": parts,
            "method": "Convex visual height bands, at most 64 vertices each; inset analytic support patch in bottom 0.4 mm strip",
        }
        path = OUTPUT / (asset["sku"].replace(" ", "-") + ".json")
        path.write_text(json.dumps(result, indent=2) + "\n")
        catalog[asset["sku"]] = {
            "file": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "hulls": len(parts),
        }
        print(
            asset["sku"],
            len(parts),
            np.round(np.ptp(vertices, axis=0) * 1000, 3),
            flush=True,
        )
    (OUTPUT / "manifest.json").write_text(
        json.dumps({"revision": "d2-product-contacts-v8", "assets": catalog}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
