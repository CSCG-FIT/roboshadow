"""S1 and S2 rules, registration and anti-shortcut checks (CPU-safe)."""

from dataclasses import replace

import numpy as np
import pytest

from sim_exam.tasks.s1.rules import (
    Piece,
    in_check,
    validate_position,
)
from sim_exam.tasks.s2.brush import raster, tolerant_f
from tests.scene_cache import generate_scene


def test_flying_generals_and_horse_leg():
    board = (Piece("rk", "red", "king", (4, 9)), Piece("bk", "black", "king", (4, 0)))
    assert in_check(board, "red")
    blocked = (*board, Piece("pawn", "red", "pawn", (4, 5)))
    assert not in_check(blocked, "red")
    horse = Piece("horse", "red", "horse", (2, 7))
    from sim_exam.tasks.s1.rules import pseudo_moves

    assert (3, 5) in set(pseudo_moves((*blocked, horse), horse))
    leg = replace(horse, id="leg", kind="pawn", square=(2, 6))
    assert (3, 5) not in set(pseudo_moves((*blocked, horse, leg), horse))


@pytest.mark.parametrize(
    "side,kind,square",
    [
        ("black", "pawn", (5, 0)),
        ("black", "pawn", (4, 2)),
        ("black", "pawn", (3, 4)),
        ("red", "pawn", (4, 7)),
        ("red", "pawn", (3, 5)),
        ("black", "advisor", (4, 2)),
        ("red", "elephant", (2, 4)),
    ],
)
def test_tactical_initial_positions_reject_unreachable_piece_squares(
    side, kind, square
):
    board = (Piece("rk", "red", "king", (4, 9)), Piece("bk", "black", "king", (4, 0)))
    with pytest.raises(ValueError):
        validate_position((*board, Piece("invalid", side, kind, square)))


def test_tactical_inventory_and_crossed_pawns():
    board = (
        Piece("rk", "red", "king", (4, 9)),
        Piece("bk", "black", "king", (4, 0)),
        Piece("rp", "red", "pawn", (3, 4)),
        Piece("bp", "black", "pawn", (3, 5)),
        Piece("be", "black", "elephant", (4, 2)),
        Piece("ba", "black", "advisor", (3, 2)),
    )
    validate_position(board)
    with pytest.raises(ValueError, match="inventory"):
        validate_position(
            (*board, *(Piece(f"r{i}", "red", "rook", (i, 8)) for i in range(3)))
        )


def test_mask_metric_rejects_blank_and_filled_paper():
    target = raster([[[0.25, -0.04], [0.25, 0.04]], [[0.21, 0], [0.29, 0]]], 0.004)
    assert tolerant_f(target, target, 0.005) == pytest.approx(1)
    assert tolerant_f(np.zeros_like(target), target, 0.005) == 0
    assert tolerant_f(np.ones_like(target), target, 0.005) < 0.2


def test_s2_level_three_has_four_chars_and_no_tracing_geometry():
    scene = generate_scene("S2", 3, 0, variant=0)
    assert len(scene.goal["characters"]) == 4
    centers = [char["center"] for char in scene.goal["characters"]]
    assert centers[0][0] > centers[2][0] and centers[1][0] > centers[3][0]
    assert centers[0][1] > centers[1][1] and centers[2][1] > centers[3][1]
    paper = scene.assets["rice_paper"]
    assert len(paper["visual"]) == 1  # One flat printed surface, no raised strokes.
    assert all(layer["kind"] == "line" for layer in paper["texture"]["image"]["layers"])
    copybook = scene.assets["copybook_reference_0"]["texture"]["image"]
    assert sum(layer["kind"] == "polygon" for layer in copybook["layers"]) == sum(
        len(char["strokes"]) for char in scene.goal["characters"]
    )
    assert any(c["predicate"] == "brush_order" for c in scene.goal["checkpoints"])


def test_s2_selected_goal_updates_static_tracing_only():
    first = generate_scene("S2", 1, 0, variant=0)
    second = generate_scene("S2", 1, 0, variant=1)
    assert first.bodies == second.bodies
    assert (
        first.assets["rice_paper"]["texture"] != second.assets["rice_paper"]["texture"]
    )
    assert first.goal["characters"] != second.goal["characters"]


def test_s2_stroke_cards_keep_complete_brush_contours_in_writing_order():
    scene = generate_scene("S2", 2, 0)
    total = sum(len(char["strokes"]) for char in scene.goal["characters"])
    for step in range(1, total + 1):
        recipe = scene.assets[f"copybook_0_stroke_{step}"]["texture"]["image"]
        strokes = [layer for layer in recipe["layers"] if layer["kind"] == "polygon"]
        assert len(strokes) == step
        assert strokes[-1]["fill"] == "#263d70"
        assert all(stroke["fill"] == "#aaa299" for stroke in strokes[:-1])
        # Closed silhouettes carry authored brush width and tips rather than
        # the fixed-width median guides used by the scoring masks.
        assert all(len(stroke["points"]) >= 3 for stroke in strokes)


def test_s1_capture_mate_requires_victim_in_box_and_flat_board():
    import copy
    from types import SimpleNamespace

    from sim_exam.tasks.s1 import is_mate, point, undisturbed
    from sim_exam.tasks.s1.geometry import tray_position
    from tests.tasks.test_s1_rotated_levels import mate_targets

    scene = generate_scene("S1", 3, 1, variant=0)
    state = {"bodies": {b["id"]: copy.deepcopy(b) for b in scene.bodies}}
    ev = SimpleNamespace(
        scene=scene,
        goal=scene.goal,
        tolerance=scene.config["tolerance"],
        stable=lambda *args, **kwargs: True,
    )
    targets = mate_targets(scene)
    for target in targets:
        state["bodies"][target["body"]]["position"] = target["position"]
    assert is_mate(ev, state)
    assert undisturbed(ev, state)
    victim = next(t["body"] for t in targets if t.get("captured"))
    state["bodies"][victim]["position"] = [0.8, 0.8, -0.5]
    assert not is_mate(ev, state)  # dropping a victim on the floor is not removal
    state["bodies"][victim]["position"] = tray_position(scene.config)
    state["bodies"]["black_king"]["position"] = point(scene.config, (4, 1))
    assert not is_mate(ev, state)


@pytest.mark.parametrize("level", [1, 2, 3])
def test_s1_brush_costs_quality_but_knock_over_or_push_off_fails(level):
    import copy
    from types import SimpleNamespace

    from sim_exam.tasks.s1 import quality, resting_pieces, undisturbed
    from tests.tasks.test_s1_rotated_levels import mate_targets

    scene = generate_scene("S1", level, 1, variant=0)
    state = {"bodies": {b["id"]: copy.deepcopy(b) for b in scene.bodies}}
    ev = SimpleNamespace(
        scene=scene,
        goal=scene.goal,
        tolerance=scene.config["tolerance"],
        stable=lambda *args, **kwargs: True,
    )
    # L3 has no target poses: play the mate in one instead.
    targets = scene.goal["targets"] or mate_targets(scene)
    for target in targets:
        state["bodies"][target["body"]]["position"] = target["position"]
    other = resting_pieces(ev, state)[0]
    params, tau = scene.config["params"], scene.config["tolerance"]["position_m"]
    assert undisturbed(ev, state) and quality(ev, state)[0] == 1
    assert scene.goal["quality"]["pass"] == 0

    def measured(offset=0.0, tilt=0.0):
        tracking = {
            "robot_contacted_pieces": [other],
            "maximum_initial_offset_m": {other: offset},
            "maximum_tilt_rad": {other: tilt},
        }
        return {**state, "mechanisms": {"chess": tracking}}

    # A brush that tips the piece and lets it settle back on its point.
    brush = measured(0.6 * tau, np.radians(params["knock_over_tilt_deg"] - 1))
    assert undisturbed(ev, brush)
    q, info = quality(ev, brush)
    assert info["brushed_pieces"] == [other]
    assert q == pytest.approx(1 - params["brush_quality_cost"])
    assert not undisturbed(
        ev, measured(tilt=np.radians(params["knock_over_tilt_deg"] + 1))
    )
    assert not undisturbed(ev, measured(offset=1.01 * tau))
    # A nudge without robot contact still counts as a brush.
    nudged = {other: params["brush_offset_m"] + 0.0005}
    state["mechanisms"] = {"chess": {"maximum_initial_offset_m": nudged}}
    assert undisturbed(ev, state) and quality(ev, state)[1]["brushed_pieces"] == [other]


def test_s1_l2_remembers_a_displaced_already_placed_piece():
    import copy
    from types import SimpleNamespace

    from sim_exam.tasks.s1.tracking import ChessTracking

    scene = generate_scene("S1", 2, 0, variant=0)
    tracking = ChessTracking(scene)
    state = {"bodies": {b["id"]: copy.deepcopy(b) for b in scene.bodies}}
    target = scene.goal["targets"][0]
    state["bodies"][target["body"]]["position"] = target["position"].copy()
    env = SimpleNamespace(snapshot=lambda: state)
    tracking.after_step(env, 0)
    tracking.after_step(env, 1.1)
    state["bodies"][target["body"]]["position"][0] += 0.006
    tracking.after_step(env, 1.2)
    state["bodies"][target["body"]]["position"][0] -= 0.006
    tracking.after_step(env, 1.3)
    snapshot = tracking.snapshot()
    assert target["body"] in snapshot["dislodged_after_placement"]
    preset = next(
        b["id"]
        for b in scene.bodies
        if "chess_piece" in b["tags"]
        and b["id"] not in {t["body"] for t in scene.goal["targets"]}
    )
    assert snapshot["maximum_tilt_rad"][preset] == pytest.approx(0, abs=1e-6)
    state["bodies"][preset]["quaternion"] = [np.sin(0.2), 0, 0, np.cos(0.2)]
    state["bodies"][preset]["position"][2] += 0.01
    tracking.after_step(env, 1.4)
    snapshot = tracking.snapshot()
    assert snapshot["maximum_tilt_rad"][preset] == pytest.approx(0.4)
    # Lifting by tilting is not an offset from the point.
    assert snapshot["maximum_initial_offset_m"][preset] == pytest.approx(0, abs=1e-6)


def scored_brush(scene, segments, opacity):
    from types import SimpleNamespace

    from sim_exam.tasks.s2.brush import Brush

    brush = Brush(scene)
    brush.segments = segments
    brush.targets = [
        raster([stroke], 0.002)
        for char in scene.goal["characters"]
        for stroke in char["strokes"]
    ]
    brush.simulation = SimpleNamespace(opacity_numpy=lambda: opacity, device="cpu")
    brush._score()
    return brush.snapshot()


def test_s2_order_uses_full_strokes_and_rejects_reverse_or_fragmented_order():
    scene = generate_scene("S2", 2, 0, variant=0)
    strokes = [
        stroke for char in scene.goal["characters"] for stroke in char["strokes"]
    ]
    opacity = raster(strokes, 0.004).astype(np.float32)
    assert scored_brush(scene, strokes, opacity)["stroke_order_tau"] == [1, 1]
    reversed_order = [
        stroke
        for char in scene.goal["characters"]
        for stroke in reversed(char["strokes"])
    ]
    assert scored_brush(scene, reversed_order, opacity)["stroke_order_tau"] == [-1, -1]
    assert (
        scored_brush(scene, [strokes[0], *strokes], opacity)["stroke_order_tau"][0] == 0
    )


def test_s2_box_containment_counts_ink_area_not_tip_samples():
    scene = generate_scene("S2", 1, 0, variant=0)
    opacity = np.zeros((480, 520), np.float32)
    opacity[220:240, 250:270] = 1  # inside the frame
    opacity[0:20, 0:20] = 1  # outside, same area
    stroke = scene.goal["characters"][0]["strokes"][0]
    result = scored_brush(scene, [stroke], opacity)
    assert result["char_in_box"] == [0.5]


def test_single_stroke_character_has_order_only_after_one_complete_stroke():
    from sim_exam.tasks.s2 import characters

    scene = generate_scene("S2", 2, 0, variant=0)
    # 一 (one): a single horizontal stroke.
    scene.goal["characters"] = characters("一", 0.09, [[0.3, 0]])
    stroke = scene.goal["characters"][0]["strokes"][0]
    opacity = raster([stroke], 0.004).astype(np.float32)
    assert scored_brush(scene, [stroke], opacity)["stroke_order_tau"] == [1.0]
    assert scored_brush(scene, [], opacity)["stroke_order_tau"] == [0.0]
    assert scored_brush(scene, [stroke, stroke], opacity)["stroke_order_tau"] == [0.0]


def test_s1_l3_reference_does_not_reveal_the_winning_move():
    scene = generate_scene("S1", 3, 1, variant=0)
    initial = {b["id"]: b["position"] for b in scene.bodies}
    for item in scene.goal["reference_objects"]:
        assert item["position"] == initial[item["body"]]
    assert scene.goal["targets"] == []
    assert scene.goal["rule_objective"] == "legal_mate_in_one"


def test_brush_feedback_can_be_persisted_after_numpy_contact_sample():
    import json
    from types import SimpleNamespace

    from sim_exam.tasks.s2.brush import Brush

    scene = generate_scene("S2", 1, 0, variant=0)
    brush = Brush(scene)
    brush.contact = np.bool_(False)
    brush.targets = [raster([s]) for s in scene.goal["characters"][0]["strokes"]]
    brush.simulation = SimpleNamespace(
        opacity_numpy=lambda: np.zeros((480, 520), np.float32), device="cpu"
    )
    brush._score()
    assert json.loads(json.dumps(brush.snapshot()))["contact"] is False


def test_s2_l2_reference_views_are_ordered_keyframes():
    scene = generate_scene("S2", 2, 0, variant=1)
    count = sum(len(char["strokes"]) for char in scene.goal["characters"])
    assert len(scene.goal["views"]) == count + 1
    assert [view["target_indices"] for view in scene.goal["views"]] == [
        [i] for i in range(count + 1)
    ]
    assert scene.config["quality_weight"] == 0.8


@pytest.mark.parametrize("variant", [0, 1])
def test_s2_l2_prints_a_visible_stroke_order_card_with_a_frame_per_stroke(variant):
    from scipy.spatial.transform import Rotation

    from sim_exam.core.image_recipe import recipe_image

    scene = generate_scene("S2", 2, 0, variant=variant)
    body = next(b for b in scene.bodies if b["id"] == "stroke_order_card")
    assert body["static"] and "goal_card" in body["tags"]
    recipe = scene.assets[body["asset_id"]]["texture"]["image"]
    numbers = [
        layer["text"]
        for layer in recipe["layers"]
        if layer["kind"] == "text" and layer["text"].isdigit()
    ]
    # One numbered frame per stroke, row by row in the paper's box order; each
    # frame highlights exactly its own newest stroke.
    assert numbers == [
        str(step)
        for char in scene.goal["characters"]
        for step in range(1, len(char["strokes"]) + 1)
    ]
    newest = [
        layer
        for layer in recipe["layers"]
        if layer["kind"] == "polygon" and layer["fill"] == "#263d70"
    ]
    assert len(newest) == len(numbers)
    assert recipe_image(recipe).size == tuple(recipe["size"])
    # The card reads upright from the robot and lies wholly in the top camera.
    size = scene.assets[body["asset_id"]]["size"]
    rotation = Rotation.from_quat(body["quaternion"])
    np.testing.assert_allclose(rotation.apply([1, 0, 0]), [0, -1, 0], atol=1e-7)
    camera = next(camera for camera in scene.cameras if camera["id"] == "top")
    world_to_camera = np.linalg.inv(camera["camera_to_world"])
    intrinsics = camera["intrinsics"]
    for local_x in [-size[0] / 2, size[0] / 2]:
        for local_y in [-size[1] / 2, size[1] / 2]:
            corner = rotation.apply([local_x, local_y, 0]) + body["position"]
            x, y, z = (world_to_camera @ [*corner, 1])[:3]
            assert 0 < intrinsics["fx"] * x / z + intrinsics["cx"] < camera["width"]
            assert 0 < intrinsics["fy"] * y / z + intrinsics["cy"] < camera["height"]


@pytest.mark.parametrize("level", [1, 3])
def test_s2_stroke_order_card_is_only_printed_at_level_two(level):
    scene = generate_scene("S2", level, 0, variant=0)
    assert "stroke_order_card" not in {body["id"] for body in scene.bodies}


def test_s2_out_of_model_depth_cannot_masquerade_as_a_lifted_brush():
    from sim_exam.tasks.s2 import stroke_ok

    data = {
        "stroke_coverage": [1.0],
        "stroke_excess": [0.0],
        "contact": False,
        "ink_quiet_s": 1.0,
        "tip_clear_of_paper": False,
    }
    assert not stroke_ok(None, {"mechanisms": {"brush": data}}, 0)
    data["tip_clear_of_paper"] = True
    assert stroke_ok(None, {"mechanisms": {"brush": data}}, 0)
