"""Bounded placement sampling using the bricks' actual collision footprints."""

import json
from functools import lru_cache

import numpy as np
from scipy.spatial import ConvexHull
from shapely.geometry import Polygon, box

from sim_exam.core.assets import geometry_mesh
from sim_exam.paths import asset_path


def footprint(asset, rotation):
    vertices = np.concatenate(
        [geometry_mesh(part).vertices for part in asset["collision"]]
    )
    xy = rotation.apply(vertices)[:, :2]
    return xy[ConvexHull(xy).vertices]


def sample_position(scene, asset, rotation, center, rng, layout, occupied):
    table = next(body for body in scene.bodies if body["id"] == "table")
    size = scene.assets[table["asset_id"]]["size"]
    lo = np.asarray(table["position"][:2]) - np.asarray(size[:2]) / 2
    hi = np.asarray(table["position"][:2]) + np.asarray(size[:2]) / 2
    boundary = box(*lo, *hi)
    points = footprint(asset, rotation)
    for _ in range(layout["staging_attempts"]):
        xy = np.asarray(center) + rng.uniform(
            -layout["staging_jitter_m"], layout["staging_jitter_m"], 2
        )
        polygon = Polygon(points + xy)
        if boundary.covers(polygon) and all(
            polygon.distance(other) >= layout["staging_clearance_m"]
            for other in occupied
        ):
            occupied.append(polygon)
            return xy
    raise ValueError(
        f"P1 cannot place {asset['id']} in candidate lane {center} without overlap"
    )


CATALOG = "tasks/a1/staging-catalog.json"


@lru_cache(maxsize=1)
def pose_catalog():
    catalog = json.loads(asset_path(CATALOG).read_text())
    if catalog["schema"] != "a1-staging-v1":
        raise ValueError("Unknown P1 staging catalog schema")
    for names in catalog["levels"].values():
        for name, poses in names.items():
            if len({tuple(p["xy_m"]) for p in poses}) < 2:
                raise ValueError(
                    f"P1 staging catalog lacks two source positions for {name}"
                )
    return catalog["levels"]
