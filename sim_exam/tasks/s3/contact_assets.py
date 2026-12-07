"""Mesh-derived convex contacts, support heights and grasp sites for S3."""

import copy
import hashlib
import json
from functools import lru_cache

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from sim_exam.core.scene import scene_bounds
from sim_exam.core.station import TABLE_TOP_Z
from sim_exam.paths import asset_root

from .visuals import manifest as visual_manifest
from .visuals import pool_manifest

DIRECTORY = "tasks/d1/mesh-collision-v1"


def contact_bounds(body, asset):
    """World extrema of fitted geometry, without phantom rotated-box corners."""
    if "collision_part_count" not in asset.get("functional_parts", {}):
        return scene_bounds(body, asset)
    vertices = np.concatenate([part["vertices"] for part in asset["collision"]])
    points = Rotation.from_quat(body["quaternion"]).apply(vertices) + body["position"]
    return points.min(axis=0), points.max(axis=0)


@lru_cache(maxsize=64)
def contact_manifest(relative):
    path = asset_root() / relative
    info = json.loads(path.read_text())
    info["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return info


def vertical_interval(vertices, xy):
    """Vertical ray through a convex part; return its lower/upper surfaces."""
    planes = ConvexHull(vertices).equations
    nz = planes[:, 2]
    rhs = -planes[:, 3] - planes[:, :2] @ np.asarray(xy)
    flat = np.abs(nz) < 1e-10
    if np.any(rhs[flat] < -1e-8):
        return None
    hi = np.min(rhs[nz > 1e-10] / nz[nz > 1e-10])
    lo = np.max(rhs[nz < -1e-10] / nz[nz < -1e-10])
    return (float(lo), float(hi)) if hi >= lo - 1e-8 else None


def shelf_surface(scene, row, xy, *, underside=False):
    body = next(b for b in scene.bodies if b["id"] == f"shelf_floor_{row}")
    asset = scene.assets[body["asset_id"]]
    local = np.asarray(xy) - body["position"][:2]
    intervals = [
        vertical_interval(part["vertices"], local) for part in asset["collision"]
    ]
    values = [
        interval[0 if underside else 1]
        for interval in intervals
        if interval is not None
    ]
    if not values:
        raise ValueError(f"No shelf support at {xy}")
    return body["position"][2] + (min(values) if underside else max(values))


def support_height(scene, asset, region, xy, quaternion=(0, 0, 0, 1)):
    """Seat the real convex footprint; a rotated box corner is not material."""
    row = int(region.split("_")[1])
    vertices = np.concatenate([part["vertices"] for part in asset["collision"]])
    projected = Rotation.from_quat(quaternion).apply(vertices)[:, :2]
    outline = projected[ConvexHull(projected).vertices]
    points = np.vstack([outline, outline.mean(axis=0)]) + np.asarray(xy)
    floor = next(b for b in scene.bodies if b["id"] == f"shelf_floor_{row}")
    local = points - floor["position"][:2]
    heights = np.full(len(points), -np.inf)
    for part in scene.assets[floor["asset_id"]]["collision"]:
        planes = ConvexHull(part["vertices"]).equations
        nz = planes[:, 2]
        rhs = -planes[:, 3, None] - planes[:, :2] @ local.T
        flat = np.abs(nz) < 1e-10
        hi = np.min(rhs[nz > 1e-10] / nz[nz > 1e-10, None], axis=0)
        lo = np.max(rhs[nz < -1e-10] / nz[nz < -1e-10, None], axis=0)
        valid = np.all(rhs[flat] >= -1e-8, axis=0) & (hi >= lo - 1e-8)
        heights = np.maximum(heights, np.where(valid, hi, -np.inf))
    if not np.isfinite(heights).all():
        raise ValueError(
            f"Real object footprint has no shelf support at {points[~np.isfinite(heights)]}"
        )
    return float(floor["position"][2] + heights.max())


def handle_facing_arm(scene, xy):
    robot = min(
        scene.robots, key=lambda r: np.linalg.norm(np.asarray(xy) - r["position"][:2])
    )
    delta = np.asarray(xy) - robot["position"][:2]
    return Rotation.from_euler("z", np.arctan2(delta[1], delta[0])).as_quat().tolist()


def apply_mesh_contacts(scene):
    """Replace primitive proxies, then seat objects on the fitted shelf surfaces."""
    boards = visual_manifest()["assets"]
    models = pool_manifest()["models"]
    for body in scene.bodies:
        asset = scene.assets[body["asset_id"]]
        name = body["id"] if body["id"].startswith("shelf_") else asset.get("model")
        if name in boards:
            relative, digest = f"{DIRECTORY}/{name}.json", boards[name]["sha256"]
            mesh_bounds = boards[name]["bounds"]
        elif name in models:
            relative = models[name]["collision"]
            digest = models[name]["visual_sha256"]
            mesh_bounds = models[name]["visual_bounds"]
        else:
            continue
        source = contact_manifest(relative)
        if source["source_sha256"] != digest:
            raise ValueError(f"Stale mesh collision for {name}")
        visual = asset["visual"][0]
        scale = np.asarray(visual.get("scale", [1, 1, 1]))
        is_item = not name.startswith("shelf_")
        # Pool cups are authored with the handle on +x; turn it toward the
        # robot rather than the cabinet back.
        cup = asset.get("category") == "tableware"
        axes = np.array([-1, -1, 1]) if cup else np.ones(3)
        if cup:
            visual["quaternion"] = [0, 0, 1, 0]
        if is_item:
            # Recenter the rigid body while preserving the mesh world position.
            body["position"] = (
                np.asarray(body["position"]) + visual.get("position", [0, 0, 0])
            ).tolist()
            visual["position"] = [0, 0, 0]
        asset["collision"] = copy.deepcopy(source["parts"])
        for part in asset["collision"]:
            part["vertices"] = (np.asarray(part["vertices"]) * scale * axes).tolist()
        collision_bounds = np.sort(np.asarray(source["bounds"]) * scale * axes, axis=0)
        visual_bounds = np.sort(np.asarray(mesh_bounds) * scale * axes, axis=0)
        bounds = np.stack(
            [
                np.minimum(collision_bounds[0], visual_bounds[0]),
                np.maximum(collision_bounds[1], visual_bounds[1]),
            ]
        )
        asset["bounds"] = bounds.tolist()
        asset["size"] = (bounds[1] - bounds[0]).tolist()
        asset["provenance"]["collision"] = {
            "manifest": relative,
            "sha256": source["sha256"],
            "method": source["method"],
        }
        asset["visual_collision_alignment"] = (
            "Convex parts fitted to P2 mesh; explicit empty-space checks for cups and tape rings. Approximate surface, not exact triangle contact."
        )
        if not is_item:
            continue
        assert np.allclose(scale, scale[0])
        com = (np.asarray(source["center_of_mass"]) * scale * axes).tolist()
        asset["center_of_mass"] = com
        body["center_of_mass"] = com
        if "inertia_per_unit_mass" in source:
            asset["inertia"] = (
                np.asarray(source["inertia_per_unit_mass"])
                * scale[0] ** 2
                * asset["mass"]
                * axes[:, None]
                * axes[None, :]
            ).tolist()
        asset["grasp_from_top_m"] = (
            asset["size"][2] * 0.50
            if asset["category"] == "fruit"
            else min(0.012, asset["size"][2] * 0.10)
        )
        asset["grasp_tilts_deg"] = [35, 50, 65, 75, 85, 90]
        sites = []
        for site in source.get("grasp_sites", []):
            width = site["width"] * scale[0]
            sites.append(
                dict(
                    name=site["name"],
                    position=(np.asarray(site["position"]) * scale * axes).tolist(),
                    closing_axis=(np.asarray(site["closing_axis"]) * axes).tolist(),
                    width_m=float(width),
                    opening_m=min(0.07, max(0.020, float(width) + 0.012)),
                    tilts_deg=site["tilts_deg"],
                )
            )
        if sites:
            if scene.level > 1 and asset["category"] == "tableware":
                sites.append(
                    dict(
                        name="body",
                        position=[com[0], com[1], float(bounds[1, 2] - 0.018)],
                        closing_axis=[0, 1, 0],
                        width_m=asset["size"][1],
                        opening_m=0.07,
                        tilts_deg=[0, 10, 20, 35, 50, 65, 75, 85, 90],
                    )
                )
            asset["grasp_sites"] = sites
            # The enlarged handle allows a 4 N preload to resist the hanging
            # cup torque; retain the fine closure increment for its thin wall.
            asset["grasp_preload_n"] = 4.0
            asset["grasp_opening_step_m"] = 0.00005
            asset["grasp_close_steps"] = 150
        asset["functional_parts"] = {
            "empty_space_probes": [
                {**p, "point": (np.asarray(p["point"]) * scale * axes).tolist()}
                for p in source["empty_space_probes"]
            ],
            "collision_part_count": len(asset["collision"]),
        }
    for name, region in scene.regions.items():
        row = int(name.split("_")[1])
        floor = shelf_surface(scene, row, region["center"][:2])
        roof = shelf_surface(scene, row + 1, region["center"][:2], underside=True)
        region["floor_z"] = floor
        region["center"][2] = (floor + roof) / 2
        region["half_size"][2] = (roof - floor) / 2
    for body in scene.bodies:
        asset = scene.assets[body["asset_id"]]
        if asset.get("model") not in models:
            continue
        if asset["category"] == "tableware":
            body["quaternion"] = handle_facing_arm(scene, body["position"][:2])
        if body["id"].startswith("example_"):
            k = int(body["id"].split("_")[1])
            region = f"cell_{k // 2}_{k % 2}"
            floor_body = next(
                b for b in scene.bodies if b["id"] == f"shelf_floor_{k // 2}"
            )
            floor_asset = scene.assets[floor_body["asset_id"]]
            floor_vertices = np.concatenate(
                [p["vertices"] for p in floor_asset["collision"]]
            )
            back = floor_body["position"][0] + float(floor_vertices[:, 0].max())
            vertices = np.concatenate([p["vertices"] for p in asset["collision"]])
            reach = float(
                Rotation.from_quat(body["quaternion"]).apply(vertices)[:, 0].max()
            )
            body["position"][0] = min(
                body["position"][0],
                back - reach - scene.config["params"]["example_edge_margin_m"],
            )
            floor = support_height(
                scene, asset, region, body["position"][:2], body["quaternion"]
            )
        else:
            floor = TABLE_TOP_Z
        body["position"][2] = floor - asset["bounds"][0][2] + 0.0005
    for goal in scene.goals:
        for item in [*goal["targets"], *goal["reference_objects"]]:
            asset = scene.assets[item["asset_id"]]
            if asset.get("category") == "tableware":
                item["quaternion"] = handle_facing_arm(scene, item["position"][:2])
            floor = support_height(
                scene, asset, item["region"], item["position"][:2], item["quaternion"]
            )
            item["position"][2] = floor - asset["bounds"][0][2] + 0.0005
    scene.metadata["task_revision"] = "S3-v4-shallow-glass"
    scene.metadata["collision_revision"] = "d1-object-pool-v1"
    scene.metadata["containment_revision"] = "mesh-hull-extrema-v1"
    scene.metadata["asset_status"] = (
        "P2.0 object pool with fitted convex contacts and authored functional grasp sites"
    )
