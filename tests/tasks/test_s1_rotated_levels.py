"""Rotated coordinate reconstruction, tactical semantics and rule-goal privacy."""

import copy
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim_exam.core.image_recipe import recipe_image
from sim_exam.tasks import validate_scene
from sim_exam.tasks.s1 import is_mate, quality, undisturbed
from sim_exam.tasks.s1.cards import ARTWORK, FRAME_PX, artwork
from sim_exam.tasks.s1.geometry import (
    board_rotation,
    nearest_square,
    point,
    tray_position,
)
from sim_exam.tasks.s1.layouts import tactical_puzzle
from sim_exam.tasks.s1.rules import Piece, apply_move, in_check, legal_moves, mate_moves
from tests.scene_cache import generate_scene


def mate_targets(scene):
    """Target poses that play the authored L3 position's mate in one.

    A captured piece goes to the tray first (marked ``captured``), then the
    mating piece to its point.
    """
    board = tuple(
        Piece(p["id"], p["side"], p["kind"], tuple(p["square"]))
        for p in scene.metadata["position"]
    )
    mover, destination = mate_moves(board)[0]
    victim = next((p.id for p in board if p.square == destination), None)
    quaternion = board_rotation(scene.config).as_quat().tolist()
    targets = []
    if victim is not None:
        targets.append(
            {
                "body": victim,
                "position": tray_position(scene.config),
                "quaternion": quaternion,
                "captured": True,
            }
        )
    targets.append(
        {
            "body": mover,
            "position": point(scene.config, destination),
            "quaternion": quaternion,
        }
    )
    return targets


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("split", ["train", "test"])
def test_tactical_puzzle_has_unique_mate_and_real_checking_distractors(seed, split):
    board, mates, analysis = tactical_puzzle(seed, split)
    assert len(mates) == 1
    assert not in_check(board, "red") and not in_check(board, "black")
    assert len(analysis["checking_nonmates"]) >= 2
    for identity, destination in analysis["checking_nonmates"]:
        after = apply_move(board, identity, destination)
        assert in_check(after, "black") and list(legal_moves(after, "black"))
    after = apply_move(board, *mates[0])
    assert in_check(after, "black") and not list(legal_moves(after, "black"))


def test_all_grid_points_round_trip_after_quarter_turn():
    scene = generate_scene("S1", 3, 0)
    p = scene.config["params"]
    for file in range(9):
        for rank in range(10):
            world = point(scene.config, (file, rank))
            assert world[0] == pytest.approx(
                p["board_center_x"] - p["board_file_positions_m"][file]
            )
            assert world[1] == pytest.approx(
                p["board_rank_positions_m"][rank] - p["board_center_x"]
            )
            assert nearest_square(scene.config, world) == ((file, rank), 0)


def test_l2_moves_six_accessible_bank_pieces_and_protects_preset_kings():
    scene = generate_scene("S1", 2, 0)
    for goal in scene.goals:
        assert len(goal["targets"]) == 6
        for target in goal["targets"]:
            assert target["square"][1] >= 5
            assert target["position"][0] <= 0.371
    state = {"bodies": {b["id"]: copy.deepcopy(b) for b in scene.bodies}}
    ev = SimpleNamespace(
        scene=scene, goal=scene.goal, tolerance=scene.config["tolerance"]
    )
    assert undisturbed(ev, state)
    state["mechanisms"] = {
        "chess": {"dislodged_after_placement": [scene.goal["targets"][0]["body"]]}
    }
    assert not undisturbed(ev, state)


@pytest.mark.parametrize("split", ["train", "test"])
def test_l2_printed_diagram_matches_selected_goal_and_clears_the_board(split):
    images = []
    for variant in (0, 1):
        scene = generate_scene("S1", 2, 7, split=split, variant=variant)
        cards = [b for b in scene.bodies if "goal_card" in b["tags"]]
        assert len(cards) == 1 and cards[0]["id"] == scene.goal["card_body"]
        card = cards[0]
        size = scene.assets[card["asset_id"]]["size"]
        assert card["static"]
        assert card["position"][1] + size[0] / 2 < -0.25
        recipe = scene.goal["card_image"]
        images_in_recipe = [
            x
            for x in recipe["layers"]
            if x["kind"] == "image" and not x["image"].endswith("/board.png")
        ]
        targets = {t["body"]: t["square"] for t in scene.goal["targets"]}
        artwork_data = artwork()
        board = next(b for b in scene.bodies if b["id"] == "board")
        board_rotation = Rotation.from_quat(board["quaternion"])
        camera = artwork_data["camera"]
        distance = camera["eye"][2] - camera["center"][2]
        pixels_per_m = artwork_data["size_px"] / (
            2 * distance * np.tan(np.deg2rad(camera["fov"]) / 2)
        )
        for piece, layer in zip(scene.metadata["position"], images_in_recipe):
            file, rank = targets.get(piece["id"], piece["square"])
            local = board_rotation.inv().apply(
                np.subtract(point(scene.config, (file, rank)), board["position"])
            )
            expected_center = (
                FRAME_PX
                + artwork_data["size_px"] / 2
                + np.array([local[1], local[0]]) * pixels_per_m
            )
            np.testing.assert_allclose(
                np.asarray(layer["xy"]) + np.asarray(layer["size"]) / 2,
                expected_center,
                atol=0.5,
            )
            assert layer["image"].endswith(f"{piece['side']}-{piece['kind']}.png")
        assert scene.goal["views"][0]["image"] == scene.goal["card_image"]
        digest = hashlib.sha256(recipe_image(recipe).tobytes()).hexdigest()
        images.append(digest)
    assert images[0] != images[1]


@pytest.mark.parametrize("seed", range(3))
def test_l2_printed_diagram_lies_turned_like_the_board(seed):
    # Map every piece icon through the card's texture coordinates onto the
    # table: the offsets from the card centre must point the same way as the
    # pieces' offsets from the board centre (no quarter turn between them).
    scene = generate_scene("S1", 2, seed, variant=seed % 2)
    card = next(b for b in scene.bodies if b["id"] == scene.goal["card_body"])
    asset = scene.assets[card["asset_id"]]
    recipe = asset["texture"]["image"]
    rotation = Rotation.from_quat(card["quaternion"])
    board = next(b for b in scene.bodies if b["id"] == "board")
    targets = {t["body"]: t["square"] for t in scene.goal["targets"]}
    icons = [
        x
        for x in recipe["layers"]
        if x["kind"] == "image" and not x["image"].endswith("/board.png")
    ]
    on_card, on_board = [], []
    for piece, layer in zip(scene.metadata["position"], icons):
        pixel = np.asarray(layer["xy"]) + np.asarray(layer["size"]) / 2
        local = (pixel / recipe["size"] - asset["uv_offset"]) / asset["uv_scale"]
        on_card.append(rotation.apply([*local, 0])[:2])
        square = targets.get(piece["id"], piece["square"])
        on_board.append(np.subtract(point(scene.config, square), board["position"])[:2])
    on_card, on_board = np.asarray(on_card), np.asarray(on_board)
    cosine = (
        np.sum(on_card * on_board) / np.linalg.norm(on_card) / np.linalg.norm(on_board)
    )
    assert cosine > 0.99


@pytest.mark.parametrize("level", [1, 2, 3])
def test_chess_diagram_keeps_the_physical_board_and_english_margin_labels(level):
    scene = generate_scene("S1", level, 0, variant=0)
    recipe = scene.goal["views"][0]["image"]
    data = artwork()
    board = next(b for b in scene.bodies if b["id"] == "board")
    assert (
        data["source_meshes"]["board-full"]
        == scene.assets[board["asset_id"]]["visual"][0]["mesh_sha256"]
    )
    assert recipe["layers"][0]["image"] == f"{ARTWORK}/board.png"
    assert not any(layer["kind"] == "line" for layer in recipe["layers"])
    labels = [layer for layer in recipe["layers"] if layer["kind"] == "text"]
    assert {"BLACK SIDE", "RED SIDE"} <= {layer["text"] for layer in labels}
    low = FRAME_PX + data["size_px"] * (
        0.5 - data["board_size_m"] / (2 * data["extent_m"])
    )
    high = FRAME_PX + data["size_px"] * (
        0.5 + data["board_size_m"] / (2 * data["extent_m"])
    )
    for layer in labels:
        assert layer["text"].isascii()
        x, y = layer["xy"]
        assert not (low <= x <= high and low <= y <= high)


def test_actual_mate_reconstruction_and_capture_rejection():
    for seed in range(4):
        scene = generate_scene("S1", 3, seed)
        assert len(scene.goals) == 1 and scene.goal["targets"] == []
        state = {"bodies": {b["id"]: copy.deepcopy(b) for b in scene.bodies}}
        ev = SimpleNamespace(
            scene=scene,
            goal=scene.goal,
            tolerance=scene.config["tolerance"],
            stable=lambda *a, **k: True,
        )
        assert quality(ev, state) == (
            0.0,
            {"verified_mate": False, "brushed_pieces": []},
        )
        targets = mate_targets(scene)
        for target in targets:
            state["bodies"][target["body"]]["position"] = target["position"]
        assert is_mate(ev, state)
        captured = next((t for t in targets if t.get("captured")), None)
        if captured is not None:
            victim = state["bodies"][captured["body"]]
            victim["position"] = np.add(
                tray_position(scene.config), [0, 0, 0.1]
            ).tolist()
            assert not is_mate(ev, state)
        else:
            state["bodies"][targets[-1]["body"]]["position"] = point(
                scene.config, (4, 4)
            )
            assert not is_mate(ev, state)  # Wrong point, even if it looks close.


def test_rule_goal_requires_no_answer_pose_and_other_tasks_keep_two_goals():
    scene = generate_scene("S1", 3, 0)
    scene.goal["targets"] = mate_targets(scene)[-1:]
    with pytest.raises(ValueError, match="no target poses"):
        validate_scene(scene)
    scene = generate_scene("S1", 2, 0)
    scene.goals = scene.goals[:1]
    with pytest.raises(ValueError, match="two goal"):
        validate_scene(scene)


def test_rule_goal_detail_camera_uses_measured_reference_objects():
    from sim_exam.review.episode_render import review_camera

    scene = generate_scene("S1", 3, 1)
    frame = {
        "bodies": {b["id"]: [*b["position"], *b["quaternion"]] for b in scene.bodies}
    }
    before = review_camera(scene, frame, "detail")
    for item in scene.goal["reference_objects"]:
        frame["bodies"][item["body"]][0] += 0.1
    after = review_camera(scene, frame, "detail")
    np.testing.assert_allclose(
        np.subtract(after["center"], before["center"]), [0.1, 0, 0]
    )
    assert np.isfinite(after["eye"]).all()
