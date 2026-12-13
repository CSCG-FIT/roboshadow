"""P3 snap-fit assembly: templates, scoring and the simulated clutch."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim_exam.core.assets import texture_images
from sim_exam.core.image_recipe import recipe_image
from sim_exam.core.scene import Scene, scene_bounds
from sim_exam.core.station import TABLE_TOP_Z
from sim_exam.tasks import generate_scene
from sim_exam.tasks.p3 import LEVEL_SETUP
from sim_exam.tasks.p3.objects import SYSTEMS


def test_brick_dimensions_match_the_solver_snap_fit_model():
    from simphysica.runtime.snap_fit import DUPLO, LEGO

    for name, system in (("lego", LEGO), ("duplo", DUPLO)):
        assert SYSTEMS[name] == pytest.approx(
            (
                system.unit_length,
                system.plate_height,
                system.stud_diameter,
                system.stud_height,
            )
        )


@pytest.mark.parametrize("level", [1, 2, 3])
def test_templates_are_supported_on_the_grid_for_many_seeds(level):
    for seed in range(20):
        for variant in (0, 1):
            scene = generate_scene("P3", level, seed, variant=variant)
            goal = scene.goal
            studs = LEVEL_SETUP[level][1]
            by_body = {t["body"]: t for t in goal["targets"]}
            occupied = {}
            for target in goal["targets"]:
                cells = {tuple(c) for c in target["cells"]}
                if target["layer"] == 0:
                    assert all(0 <= c < studs for cell in cells for c in cell)
                else:
                    below = set().union(
                        *[
                            {tuple(c) for c in by_body[s]["cells"]}
                            for s in target["supports"]
                        ]
                    )
                    # Every support actually carries this brick.
                    assert cells & below
                    for support in target["supports"]:
                        assert by_body[support]["layer"] == target["layer"] - 1
                layer = occupied.setdefault(target["layer"], set())
                assert not layer & cells, "bricks of one layer overlap"
                layer.update(cells)
                assert target["grip_faces"], "no finger clearance for a brick"
            assert sum(c["weight"] for c in goal["checkpoints"]) == pytest.approx(1)


@pytest.mark.parametrize("level", [1, 2, 3])
@pytest.mark.parametrize("split", ["train", "test"])
def test_selected_reference_card_matches_episode_targets_and_faces_the_robot(
    level, split
):
    for seed in (0, 11, 29):
        for variant in (0, 1):
            scene = generate_scene("P3", level, seed, split=split, variant=variant)
            cards = [b for b in scene.bodies if "goal_card" in b["tags"]]
            assert len(cards) == 1
            body = cards[0]
            assert body["static"] and body["id"] == scene.goal["card_body"]
            asset = scene.assets[body["asset_id"]]
            assert body["position"][2] - asset["size"][2] / 2 == TABLE_TOP_Z
            # Card image top (local +y) points toward the far edge (+x), so
            # someone at the robot bases reads the image upright.
            np.testing.assert_allclose(
                Rotation.from_quat(body["quaternion"]).apply([0, 1, 0]),
                [1, 0, 0],
                atol=1e-15,
            )
            recipe = asset["texture"]["image"]
            assert recipe == scene.goal["views"][0]["image"]
            assert recipe["physics_executed"] is False
            photo = next(
                layer for layer in recipe["layers"] if layer["kind"] == "reference"
            )
            # The photo is taken from the side the card is read from: its
            # image right and up (horizontal parts) follow the card's image
            # right and up on the table, never mirrored. Up to 50 degrees:
            # the reference view must stay > 30 degrees off the top camera.
            camera = np.asarray(photo["view"]["camera_to_world"])[:3, :3]
            card_rotation = Rotation.from_quat(body["quaternion"])
            for image_axis, card_axis in (
                (camera[:, 0], [1, 0, 0]),
                (-camera[:, 1], [0, 1, 0]),
            ):
                horizontal = image_axis[:2] / np.linalg.norm(image_axis[:2])
                assert horizontal @ card_rotation.apply(card_axis)[:2] > np.cos(
                    np.deg2rad(50)
                )
            assert [o["body"] for o in photo["objects"]] == [
                "baseplate",
                *scene.goal["build_order"],
            ]
            for actual, expected in zip(
                photo["objects"], scene.goal["reference_objects"]
            ):
                for field in ("body", "asset_id", "position", "quaternion"):
                    assert actual[field] == expected[field]
                source = scene.assets[actual["asset_id"]]
                assert photo["assets"][actual["asset_id"]]["color"] == source["color"]
                assert photo["assets"][actual["asset_id"]]["visual"] == source["visual"]
                assert photo["assets"][actual["asset_id"]].get("texture") == source.get(
                    "texture"
                )
                # Include the full stud grid even for shifted, mirrored or
                # tall structures; counting the target cells needs its edges.
                low, high = scene_bounds(actual, source)
                corners = np.asarray(
                    [
                        [x, y, z]
                        for x in (low[0], high[0])
                        for y in (low[1], high[1])
                        for z in (low[2], high[2])
                    ]
                )
                camera = np.asarray(photo["view"]["camera_to_world"])
                projected = (corners - camera[:3, 3]) @ camera[:3, :3]
                half_width = photo["view"]["orthographic_width"] / 2
                half_height = half_width * photo["size"][1] / photo["size"][0]
                assert np.max(np.abs(projected[:, 0])) < half_width
                assert np.max(np.abs(projected[:, 1])) < half_height


@pytest.mark.parametrize("level", [1, 2, 3])
def test_instruction_names_the_printed_card_and_the_bricks(level):
    for variant in (0, 1):
        scene = generate_scene("P3", level, 4, variant=variant)
        body = next(b for b in scene.bodies if "goal_card" in b["tags"])
        recipe = scene.assets[body["asset_id"]]["texture"]["image"]
        title = next(layer for layer in recipe["layers"] if layer["kind"] == "text")
        structure = title["text"].split(" / ", 1)[1]
        prompt = scene.goal["instruction"]
        assert f"Build the {structure} shown on the printed card" in prompt
        bricks = [b for b in scene.bodies if "b3_brick" in b["tags"]]
        colors = {scene.assets[b["asset_id"]]["id"].rsplit("-", 1)[1] for b in bricks}
        assert all(color in prompt for color in colors)


def test_saved_assembly_card_rebuilds_the_workspace_and_reference_image(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("SIM_EXAM_DATA", str(tmp_path))
    scene = generate_scene("P3", 3, 11, variant=1)
    restored = Scene.from_dict(scene.to_dict())
    body = next(b for b in restored.bodies if "goal_card" in b["tags"])
    card_image, _ = texture_images(restored.assets[body["asset_id"]])
    reference = recipe_image(restored.goal["views"][0]["image"])
    np.testing.assert_array_equal(np.asarray(card_image), np.asarray(reference))
    assert card_image.size == (1600, 1200)
    assert np.asarray(card_image).std() > 20


def _state(anchored):
    return {"mechanisms": {"snap_fit": {"anchored": anchored, "events": []}}}


def test_predicates_count_only_clutched_bricks_at_their_cells():
    from sim_exam.core.reward import RewardEvaluator
    from sim_exam.tasks.p3.scoring import complete, quality, snapped

    scene = generate_scene("P3", 2, 3, variant=0)
    evaluator = RewardEvaluator(scene)
    exact = {
        t["body"]: {"cells": t["cells"], "layer": t["layer"]}
        for t in scene.goal["targets"]
    }
    assert complete(evaluator, _state(exact))
    assert quality(evaluator, _state(exact))[0] == pytest.approx(1)

    shifted = dict(exact)
    first = scene.goal["targets"][0]
    shifted[first["body"]] = {
        "cells": [[i + 1, j] for i, j in first["cells"]],
        "layer": first["layer"],
    }
    assert not snapped(evaluator, _state(shifted), 0)
    assert not complete(evaluator, _state(shifted))
    # One pitch (8 mm) is far beyond tau = 2 mm: that brick scores zero.
    score, extras = quality(evaluator, _state(shifted))
    assert score == pytest.approx(0.75)
    assert extras["grid_errors_m"][first["body"]] == pytest.approx(0.008)

    missing = {k: v for k, v in exact.items() if k != first["body"]}
    assert not snapped(evaluator, _state(missing), 0)


@pytest.mark.gpu
def test_clutched_brick_is_reported_at_its_grid_cells_and_holds():
    from sim_exam.core.physics import PhysicsEnvironment
    from sim_exam.core.reward import RewardEvaluator
    from sim_exam.tasks.p3.scoring import snapped
    from simphysica.runtime.snap_fit import ConnectionSegment

    scene = generate_scene("P3", 1, 0, variant=1)
    target = scene.goal["targets"][0]
    # Start the brick seated. Rigid free bodies integrate generalized
    # coordinates, so a later body-pose teleport would not stick.
    body = next(b for b in scene.bodies if b["id"] == target["body"])
    body["position"] = list(target["position"])
    body["quaternion"] = list(target["quaternion"])
    with PhysicsEnvironment(scene, device="cuda:0") as env:
        mechanism = next(m for m in env.mechanisms if m.name == "snap_fit")
        base = mechanism.part_of["baseplate"]
        brick = mechanism.part_of[target["body"]]
        # Brick grid: the footprint's min cell, with yaw from the long axis.
        along_y = target["cells"][-1][1] - target["cells"][0][1] > 1
        cell = tuple(target["cells"][0])
        spec = mechanism.layout.parts[brick].spec
        offset = (cell[0] + (spec.width if along_y else 0), cell[1])
        segment = ConnectionSegment(offset, 1 if along_y else 0)
        pose = mechanism.layout.parts[base].fixed_pose @ segment.part_transform(
            mechanism.layout.parts[base].spec, spec
        )
        assert pose[:3, 3] == pytest.approx(target["position"], abs=1e-9)
        mechanism.system.connect(base, brick, segment)
        state = env.step(1.0)
        evaluator = RewardEvaluator(scene)
        assert snapped(evaluator, state, 0)
        position = np.asarray(state["bodies"][target["body"]]["position"])
        assert position == pytest.approx(pose[:3, 3], abs=2e-4)
        assert state["contact_incidents"]["count"] == 0
