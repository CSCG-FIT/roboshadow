"""Functional voids and support poses must survive S3 mesh collision fitting."""

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from sim_exam.core.scene import scene_bounds
from sim_exam.tasks.s3.contact_assets import support_height
from tests.scene_cache import generate_scene


def inside(parts, point):
    return any(
        np.max(ConvexHull(p["vertices"]).equations @ np.r_[point, 1]) <= 1e-8
        for p in parts
    )


@pytest.mark.parametrize("level", [1, 2, 3])
def test_fitted_parts_preserve_functional_voids_and_dimensions(level):
    scene = generate_scene("S3", level, 0)
    for body in scene.bodies:
        asset = scene.assets[body["asset_id"]]
        if "functional_parts" not in asset:
            continue
        for probe in asset["functional_parts"]["empty_space_probes"]:
            assert not inside(asset["collision"], probe["point"]), probe["name"]
        vertices = np.concatenate([p["vertices"] for p in asset["collision"]])
        bounds = np.asarray(asset["bounds"])
        assert np.all(vertices.min(0) >= bounds[0] - 1e-8)
        assert np.all(vertices.max(0) <= bounds[1] + 1e-8)
        assert np.isfinite(asset["inertia"]).all()
        assert np.linalg.eigvalsh(asset["inertia"]).min() > 0
        if asset["category"] == "tableware":
            site = asset["grasp_sites"][0]
            assert site["name"] == "handle"
            assert site["width_m"] < 0.01
            assert inside(asset["collision"], site["position"])
        if body["id"].startswith("example_"):
            index = int(body["id"].split("_")[1])
            region = f"cell_{index // 2}_{index % 2}"
            support = support_height(
                scene, asset, region, body["position"][:2], body["quaternion"]
            )
            lower, _ = scene_bounds(body, asset)
            assert lower[2] - support == pytest.approx(0.0005)
    for goal in scene.goals:
        for target in goal["targets"]:
            asset = scene.assets[target["asset_id"]]
            support = support_height(
                scene,
                asset,
                target["region"],
                target["position"][:2],
                target["quaternion"],
            )
            lower, _ = scene_bounds(target, asset)
            assert lower[2] - support == pytest.approx(0.0005)


@pytest.mark.parametrize("level", [1, 2, 3])
@pytest.mark.parametrize("variant", [0, 1])
def test_larger_items_do_not_overlap_examples_or_each_other(level, variant):
    import copy
    from itertools import combinations

    from tests.geometry import overlap, solids, transform

    scene = generate_scene("S3", level, 0, variant=variant)
    for target_layout in [False, True]:
        bodies = {
            b["id"]: copy.deepcopy(b) for b in scene.bodies if "item" in b["tags"]
        }
        if target_layout:
            for target in scene.goal["targets"]:
                bodies[target["body"]].update(
                    position=target["position"], quaternion=target["quaternion"]
                )
        bounds = {
            name: scene_bounds(body, scene.assets[body["asset_id"]])
            for name, body in bodies.items()
        }
        hulls = {}
        for a, b in combinations(bodies, 2):
            if np.any(
                np.minimum(bounds[a][1], bounds[b][1])
                - np.maximum(bounds[a][0], bounds[b][0])
                <= 0.0002
            ):
                continue
            for name in [a, b]:
                if name not in hulls:
                    body = bodies[name]
                    pose = transform(body["position"], body["quaternion"])
                    hulls[name] = solids(scene.assets[body["asset_id"]], pose)
            assert not any(overlap(x, y) for x in hulls[a] for y in hulls[b]), (
                a,
                b,
                target_layout,
            )
