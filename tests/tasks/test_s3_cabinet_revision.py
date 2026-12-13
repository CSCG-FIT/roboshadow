"""Door material export and rejected rotational contact commands."""

import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim_exam.core.assets import visual_mesh
from sim_exam.core.vulkan import shaded_glb
from sim_exam.tasks.config import level_layout
from sim_exam.tasks.s3 import CONFIG
from sim_exam.tasks.s3.cabinet import ASSET_FRONT_X
from tests.scene_cache import generate_scene


@pytest.mark.parametrize("level", [1, 2, 3])
def test_cabinet_layout_moves_hinges_examples_and_targets_together(level):
    scene = generate_scene("S3", level, 0, variant=0)
    layout = level_layout(CONFIG, level)
    front = layout["cabinet_front_x_m"]
    dx = front - ASSET_FRONT_X
    assert np.isclose(dx, 0.02)
    for region in scene.regions.values():
        assert np.isclose(region["center"][0] - region["half_size"][0], front)
    for body in scene.bodies:
        if body["id"].startswith("example_"):
            assert body["position"][0] <= front + layout["examples"]["depth_m"] + 1e-9
            asset = scene.assets[body["asset_id"]]
            from sim_exam.tasks.s3.contact_assets import contact_bounds

            row = int(body["id"].split("_")[1]) // 2
            cell = scene.regions[f"cell_{row}_0"]
            lo, hi = contact_bounds(body, asset)
            assert hi[0] <= cell["center"][0] + cell["half_size"][0] + 1e-9
        elif body["id"].startswith("item_"):
            spots = layout["staging_spots_m"][
                : layout["items"] + layout["unmatched_items"]
            ]
            # Each staged item stands on its own spot, up to the jitter.
            assert (
                min(
                    np.max(np.abs(np.asarray(body["position"][:2]) - spot))
                    for spot in spots
                )
                <= layout["staging_jitter_m"] + 1e-9
            )
        elif "door" in body.get("tags", ()):
            asset = scene.assets[body["asset_id"]]
            np.testing.assert_allclose(
                body["position"],
                np.asarray(asset["provenance"]["hinge_position"]) + [dx, 0, 0],
            )
    for goal in scene.goals:
        for i, target in enumerate(goal["targets"]):
            assert np.isclose(
                target["position"][0], front + layout["target_spots"][i // 4]["depth_m"]
            )
        assert [t["position"] for t in goal["reference_objects"]] == [
            t["position"] for t in goal["targets"]
        ]


def test_fitted_doors_clear_cabinet_through_full_swing():
    from tests.geometry import overlap, solids, transform

    for level in [2, 3]:
        scene = generate_scene("S3", level, 0, variant=0)
        fixtures = [
            fixture
            for b in scene.bodies
            if b["id"].startswith("shelf_")
            for fixture in solids(
                scene.assets[b["asset_id"]], transform(b["position"], b["quaternion"])
            )
        ]
        for body in scene.bodies:
            if "door" not in body["tags"]:
                continue
            asset = scene.assets[body["asset_id"]]
            fit = asset["provenance"]
            bottom = body["position"][2] - fit["panel_size"][2] / 2
            top = body["position"][2] + fit["panel_size"][2] / 2
            assert abs(bottom - fit["opening"]["bottom"] - 0.002) < 1e-8
            assert abs(fit["opening"]["top"] - top - 0.002) < 1e-8
            sign = next(d["sign"] for d in scene.mechanisms if d["body"] == body["id"])
            for angle in np.linspace(0, 110, 23):
                pose = transform(
                    body["position"],
                    Rotation.from_euler("z", sign * angle, degrees=True).as_quat(),
                )
                assert not any(
                    overlap(door, f) for door in solids(asset, pose) for f in fixtures
                ), (body["id"], angle)


def test_tilted_round_item_uses_actual_contact_extrema():
    from sim_exam.core.scene import scene_bounds
    from sim_exam.tasks.s3.contact_assets import contact_bounds
    from sim_exam.tasks.s3.geometry import contained

    scene = generate_scene("S3", 1, 0, variant=0)
    body = next(
        b.copy()
        for b in scene.bodies
        if b["id"].startswith("item_")
        and scene.assets[b["asset_id"]].get("category") == "fruit"
    )
    asset = scene.assets[body["asset_id"]]
    body.update(
        position=[scene.metadata["cabinet_front_x_m"] + 0.05, 0.104, 0],
        quaternion=Rotation.from_euler("x", 7, degrees=True).as_quat().tolist(),
    )
    floor = scene.regions["cell_1_0"]["floor_z"]
    body["position"][2] = floor - contact_bounds(body, asset)[0][2] + 0.0001
    assert scene_bounds(body, asset)[0][2] < floor - 0.002
    ev = SimpleNamespace(scene=scene, stable=lambda *args, **kwargs: True)
    state = dict(bodies={body["id"]: body})
    assert contained(ev, state, body["id"], "cell_1_0")
    body["position"][0] = scene.metadata["cabinet_front_x_m"] - 0.03
    assert not contained(ev, state, body["id"], "cell_1_0")


def test_authored_convex_vertices_survive_runtime_hull_build():
    import newton
    from scipy.spatial import cKDTree

    from sim_exam.core.physics import _add_shapes
    from simphysica.runtime import register_physics_attributes

    # A single-hull fruit carries more than 64 authored vertices.
    scene, body = next(
        (scene, b)
        for scene in (generate_scene("S3", 1, seed, variant=0) for seed in range(8))
        for b in scene.bodies
        if "item" in b["tags"]
        and len(scene.assets[b["asset_id"]]["collision"][0]["vertices"]) > 64
    )
    asset = scene.assets[body["asset_id"]]
    builder = newton.ModelBuilder()
    register_physics_attributes(builder)
    cache = {}
    _add_shapes(builder, -1, body, asset, builder.default_shape_cfg, cache)
    source = np.asarray(asset["collision"][0]["vertices"])
    assert len(source) > 64
    runtime = next(iter(cache.values())).compute_convex_hull()
    assert cKDTree(runtime.vertices).query(source)[0].max() < 1e-7


def test_glass_extension_does_not_make_frame_transparent():
    scene = generate_scene("S3", 2, 0, variant=0)
    door = next(b for b in scene.bodies if "door" in b["tags"])
    data = shaded_glb(visual_mesh(scene.assets[door["asset_id"]]))
    length = struct.unpack_from("<I", data, 12)[0]
    materials = json.loads(data[20 : 20 + length])["materials"]
    assert any(m.get("name") == "glass" for m in materials)
    for material in materials:
        assert ("KHR_materials_transmission" in material.get("extensions", {})) == (
            material.get("name") == "glass"
        )
