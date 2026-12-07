"""Printed instructions must fit the calibrated view and leave the puzzle clear."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim_exam.core.assets import visual_mesh
from sim_exam.core.image_recipe import recipe_image
from sim_exam.core.station import TABLE_TOP_Z
from tests.scene_cache import generate_scene


@pytest.mark.parametrize("level", [1, 2, 3])
def test_cards_fit_top_view_and_do_not_cover_work_surfaces(level):
    scene = generate_scene("P4", level, 0, variant=0)
    camera = next(c for c in scene.cameras if c["id"] == "top")
    matrix = np.asarray(camera["camera_to_world"])
    intr = camera["intrinsics"]
    obstacles = []
    cards = []
    for body in scene.bodies:
        asset = scene.assets[body["asset_id"]]
        if not set(body["tags"]) & {
            "instruction_card",
            "mat",
            "puzzle_fixture",
            "puzzle_piece",
            "puzzle_part",
        }:
            continue
        vertices = (
            Rotation.from_quat(body["quaternion"]).apply(visual_mesh(asset).vertices)
            + body["position"]
        )
        bounds = np.array([vertices.min(axis=0), vertices.max(axis=0)])
        if "instruction_card" not in body["tags"]:
            obstacles.append(bounds)
            continue
        cards.append(bounds)
        assert body["static"]
        assert bounds[0, 2] == pytest.approx(TABLE_TOP_Z, abs=1e-8)
        local = (vertices - matrix[:3, 3]) @ matrix[:3, :3]
        pixels = local[:, :2] / local[:, 2, None] * [intr["fx"], intr["fy"]] + [
            intr["cx"],
            intr["cy"],
        ]
        assert np.all(local[:, 2] > 0)
        assert np.all(pixels >= 10)
        assert np.all(pixels <= [camera["width"] - 10, camera["height"] - 10])
        assert np.all(np.ptp(pixels, axis=0) > [170, 130])
        with recipe_image(asset["texture"]["image"]) as image:
            assert image.size[0] == image.size[1] and image.width >= 2048
    assert len(cards) == (2 if level == 3 else 1)
    for index, bounds in enumerate(cards):
        for other in [*obstacles, *cards[index + 1 :]]:
            assert np.any(bounds[1, :2] <= other[0, :2]) or np.any(
                other[1, :2] <= bounds[0, :2]
            ), "instruction card overlaps a work surface"
    assert [v["image"] for v in scene.goal["views"]] == [
        scene.assets[b["asset_id"]]["texture"]["image"]
        for b in scene.bodies
        if "instruction_card" in b["tags"]
    ]


def test_l3_demonstration_matches_each_catalog_design():
    examples = set()
    for seed in range(8):
        scene = generate_scene("P4", 3, seed, variant=0)
        recipe = scene.goal["views"][0]["image"]
        actual = recipe["demonstration"]
        expected = scene.goal["demonstration"]["sequence"]
        assert [(row[1], row[2]) for row in actual] == [
            (f"burr_{name}", direction) for name, direction, _, _ in expected
        ]
        assert recipe["physics_executed"] is False
        examples.add(tuple(row[0] + str(row[2]) for row in actual))
    assert len(examples) == 2


def signature(scene):
    """Everything a card key must determine: family, template and signs."""
    meta = scene.metadata
    name = scene.config["randomization"]["structure"]["name"]
    puzzle = meta["puzzle"]
    if puzzle == "bayonet_peg":
        turn = (meta["slot_yaw_rad"] - meta["peg_yaw_rad"] + np.pi / 2) % np.pi
        return (puzzle, name, meta["slot_yaw_rad"], float(np.sign(turn - np.pi / 2)))
    if puzzle == "keyhole_pin":
        return (puzzle, name, meta["slide_yaw_rad"])
    if puzzle == "gated_keyhole":
        return (puzzle, name, meta["slide_yaw_rad"], meta["gate_sign"])
    if puzzle == "drawer_bar":
        return (puzzle, name, meta["rail_yaw_rad"])
    if puzzle == "catch_drawer":
        return (puzzle, name, meta["catch_side"])
    return (
        puzzle,
        name,
        meta["slider_direction"][0],
        meta["exit_direction"][1],
        meta["latch_swing_sign"],
    )


def assert_arc(panel, turn):
    arc = panel["guides"][0]
    radial = np.asarray(arc["points"]) - arc["axis_origin"]
    np.testing.assert_allclose(radial[:, 2], 0, atol=1e-12)
    winding = np.cross(radial[0], radial[-1])[2]
    assert np.sign(winding) == np.sign(turn)


def assert_moves(panel, direction):
    displacement = np.asarray(panel["guides"][0]["displacement"])
    np.testing.assert_allclose(
        displacement / np.linalg.norm(displacement), direction, atol=1e-10
    )


def assert_vertical(panel, sign):
    step = np.diff(panel["guides"][0]["points"], axis=0)[0]
    np.testing.assert_allclose(step[:2], 0, atol=1e-12)
    assert np.sign(step[2]) == sign


@pytest.mark.parametrize("level", [1, 2])
def test_instruction_artwork_matches_every_signed_mechanism(level):
    """A mirrored mechanism must never borrow an opposite-direction arrow."""
    import json

    from sim_exam.paths import asset_path
    from sim_exam.tasks.p4.instructions import STEPS, expected_keys, reference_key

    expected = expected_keys(level)
    seen = {}
    for seed in range(2048):
        scene = generate_scene("P4", level, seed, split="test", variant=0)
        metadata = scene.metadata
        key = reference_key(scene)
        assert key in expected
        if key in seen:
            assert seen[key] == signature(scene)
            continue
        seen[key] = signature(scene)
        recipe = scene.goal["views"][0]["image"]
        assert [tuple(row[:2]) for row in recipe["demonstration"]] == STEPS[
            metadata["puzzle"]
        ]
        manifest = json.loads(asset_path(recipe["source_manifest"]).read_text())
        panels = manifest["reference_guides"]
        assert [panel["title"] for panel in panels] == [
            f"{index}. {title}"
            for index, (title, _) in enumerate(STEPS[metadata["puzzle"]], 1)
        ]
        puzzle = metadata["puzzle"]
        if puzzle == "bayonet_peg":
            turn = (
                metadata["slot_yaw_rad"] - metadata["peg_yaw_rad"] + np.pi / 2
            ) % np.pi - np.pi / 2
            assert_arc(panels[0], turn)
            edges = panels[1]["guides"]
            along = np.array(
                [np.cos(metadata["slot_yaw_rad"]), np.sin(metadata["slot_yaw_rad"]), 0]
            )
            for edge in edges:
                vector = np.diff(edge["points"], axis=0)[0]
                np.testing.assert_allclose(
                    vector / np.linalg.norm(vector), along, atol=1e-10
                )
                assert np.linalg.norm(vector) == pytest.approx(
                    metadata["head_size_m"][0] + metadata["gap_m"]
                )
            assert_vertical(panels[2], 1)
        elif puzzle == "trick_lock":
            assert_arc(panels[0], metadata["latch_swing_sign"])
            assert_moves(panels[1], metadata["slider_direction"])
            assert_moves(panels[2], metadata["exit_direction"])
        elif puzzle == "keyhole_pin":
            assert_moves(panels[0], metadata["slide_direction"])
            directions = np.diff(metadata["pin_route_xy"], axis=0)
            np.testing.assert_allclose(
                [guide["displacement"][:2] for guide in panels[0]["guides"]],
                directions,
                atol=1e-12,
            )
            window = metadata["head_diameter_m"] + metadata["gap_m"]
            lengths = [
                np.linalg.norm(np.diff(edge["points"], axis=0)[0])
                for edge in panels[1]["guides"]
            ]
            np.testing.assert_allclose(lengths, [window] * 4)
            assert_vertical(panels[2], 1)
        elif puzzle == "gated_keyhole":
            assert_moves(panels[0], metadata["slider_direction"])
            assert_moves(panels[1], metadata["slide_direction"])
            assert_vertical(panels[2], 1)
        elif puzzle == "drawer_bar":
            assert_vertical(panels[0], -1)
            assert_moves(panels[1], metadata["exit_direction"])
            assert_vertical(panels[2], 1)
        else:
            assert puzzle == "catch_drawer"
            assert_arc(panels[0], metadata["latch_swing_sign"])
            assert_moves(panels[1], metadata["exit_direction"])
            assert_vertical(panels[2], 1)
        assert_vertical(panels[3], -1)
        if len(seen) == len(expected):
            break
    assert set(seen) == expected
