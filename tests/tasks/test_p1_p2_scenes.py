"""Independent geometry, task-contract and scoring checks for the two v0.3 tasks."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from shapely.geometry import Polygon

from sim_exam.core.assets import geometry_mesh
from sim_exam.core.reward import RewardEvaluator
from sim_exam.core.state import initial_state
from sim_exam.tasks.common.object_geometry import regular_polygon
from sim_exam.tasks.p1.objects import BRICKS, PROCEDURAL, piece
from sim_exam.tasks.p1.scoring import complete, placed
from sim_exam.tasks.p2.objects import block, lid_parts
from sim_exam.tasks.p2.scoring import SorterContacts, oversized_left, quality
from tests.scene_cache import generate_scene


def test_scene_parameter_changes_do_not_leak_to_the_task_registry():
    scene = generate_scene("P1", 1, 0, variant=0)
    original = scene.config["params"]["robot_contact"]["stiffness"]
    scene.config["params"]["robot_contact"]["stiffness"] = 1
    assert (
        generate_scene("P1", 1, 0, variant=0).config["params"]["robot_contact"][
            "stiffness"
        ]
        == original
    )


def test_p2_oversized_identity_is_not_determined_by_the_staging_slot():
    observed = {shape: set() for shape in ["square", "star"]}
    for seed in range(8):
        scene = generate_scene("P2", 3, seed, variant=0)
        for shape in observed:
            required = next(b for b in scene.bodies if b["id"] == f"block_{shape}")
            observed[shape].add(abs(required["position"][1]) > 0.25)
    assert all(slots == {True, False} for slots in observed.values())


def test_triangle_brick_mass_properties_use_its_volume_and_centroid():
    asset = piece("triangle", "red", 1, "test")
    w, d, h = asset["size"]
    assert asset["mass"] == pytest.approx(w * d * h * 0.5 * 580)
    np.testing.assert_allclose(asset["center_of_mass"], [0, 0, -h / 6], atol=1e-10)
    assert np.linalg.eigvalsh(asset["inertia"]).min() > 0


@pytest.mark.parametrize("kind", sorted(BRICKS))
@pytest.mark.parametrize("scale", [1.0, 1.5])
def test_p1_brick_collision_matches_the_scanned_visual(kind, scale):
    asset = piece(kind, "blue", scale, "test")
    visual = geometry_mesh(asset["visual"][0])
    collision = np.concatenate([geometry_mesh(p).vertices for p in asset["collision"]])
    np.testing.assert_allclose(
        visual.bounds, [collision.min(0), collision.max(0)], atol=3e-4 * scale
    )
    np.testing.assert_allclose(visual.bounds.mean(0), 0, atol=1e-9)


@pytest.mark.parametrize("kind", sorted(PROCEDURAL))
@pytest.mark.parametrize("scale", [1.0, 1.5])
def test_p1_procedural_brick_is_a_symmetric_pinchable_solid(kind, scale):
    asset = piece(kind, "green", scale, "test")
    parts = [geometry_mesh(p) for p in asset["collision"]]
    vertices = np.concatenate([m.vertices for m in parts])
    np.testing.assert_allclose(np.ptp(vertices, axis=0), asset["size"], atol=1e-9)
    np.testing.assert_allclose(vertices.min(0) + vertices.max(0), 0, atol=1e-9)
    assert asset["mass"] == pytest.approx(sum(m.volume for m in parts) * 580)
    # Every declared symmetry maps the solid onto itself.
    for symmetry in asset["orientation_symmetries"]:
        turned = Rotation.from_quat(symmetry).apply(vertices)
        gaps = np.linalg.norm(turned[:, None] - vertices[None], axis=2).min(1)
        assert gaps.max() < 1e-9
    # The jaws close across parallel faces narrower than the 60 mm limit.
    if "grasp_sites" in asset:
        for site in asset["grasp_sites"]:
            axis = np.asarray(site["closing_axis"])
            assert np.ptp(vertices @ axis) == pytest.approx(site["width_m"])
            assert site["width_m"] < 0.06
    else:
        for direction in asset["grasp_directions"]:
            width = np.ptp(vertices @ np.asarray(direction))
            assert width == pytest.approx(asset["size"][0]) and width < 0.06


@pytest.mark.parametrize("level", [1, 2])
def test_p1_build_shapes_vary_with_the_seed_and_keep_printed_goals(level):
    from sim_exam.paths import asset_path
    from sim_exam.tasks.p1.templates import templates

    groups = templates(level).shapes
    count = np.prod([len(kinds) for *_, kinds in groups])
    combinations, distractors = set(), set()
    # Until every shape combination and two distractor kinds have been drawn.
    for seed in range(64):
        scene = generate_scene("P1", level, seed, split=("train", "test")[seed % 2])
        shapes = scene.config["randomization"]["shapes"]
        combinations.add(tuple(shapes.values()))
        kind_of = {
            b["id"]: scene.assets[b["asset_id"]]["shape_name"]
            for b in scene.bodies
            if "construction_piece" in b["tags"]
        }
        # One kind per group, used by the pile piece and by every goal target.
        for name, pieces, _ in groups:
            assert {kind_of[p] for p in pieces} == {shapes[name]}
        for goal in scene.goals:
            for t in goal["targets"]:
                assert scene.assets[t["asset_id"]]["shape_name"] == kind_of[t["body"]]
            # Every drawn build has its printed card and base mat released.
            assert asset_path(goal["card_image"]).is_file()
            assert asset_path(goal["base_mat_image"]).is_file()
        # The shape distractor never duplicates a pile kind.
        pile = {kind_of[b["id"]] for b in scene.bodies if "pile" in b["tags"]}
        kind = scene.config["randomization"]["distractor_kinds"][-1]
        assert kind in PROCEDURAL and kind not in pile
        distractors.add(kind)
        if len(combinations) == count and len(distractors) > 1:
            break
    assert len(combinations) == count
    assert len(distractors) > 1


@pytest.mark.parametrize("level", [1, 2, 3])
def test_p1_card_and_bricks_lie_inside_the_top_camera_apart(level):
    # The card is the only place the policy sees the goal and the bricks are
    # what it builds with: the card's four corners and every brick must
    # project into the calibrated top camera, and no brick may start on the
    # card.
    def inside(camera, points):
        world_to_camera = np.linalg.inv(camera["camera_to_world"])
        intrinsics = camera["intrinsics"]
        for point in points:
            x, y, z = (world_to_camera @ [*point, 1])[:3]
            assert z > 0
            assert 0 < intrinsics["fx"] * x / z + intrinsics["cx"] < camera["width"]
            assert 0 < intrinsics["fy"] * y / z + intrinsics["cy"] < camera["height"]

    for seed in range(8):
        scene = generate_scene("P1", level, seed, split=("train", "test")[seed % 2])
        card = next(b for b in scene.bodies if b["id"] == scene.goal["card_body"])
        size = scene.assets[card["asset_id"]]["size"]
        rotation = Rotation.from_quat(card["quaternion"])
        corners = [
            rotation.apply([x, y, size[2] / 2]) + card["position"]
            for x in (-size[0] / 2, size[0] / 2)
            for y in (-size[1] / 2, size[1] / 2)
        ]
        camera = next(c for c in scene.cameras if c["id"] == "top")
        inside(camera, corners)
        low = np.min(corners, axis=0)[:2]
        high = np.max(corners, axis=0)[:2]
        for body in scene.bodies:
            if "construction_piece" not in body["tags"]:
                continue
            asset = scene.assets[body["asset_id"]]
            v = np.concatenate([geometry_mesh(p).vertices for p in asset["collision"]])
            v = Rotation.from_quat(body["quaternion"]).apply(v) + body["position"]
            inside(camera, v)
            a, b = v[:, :2].min(0), v[:, :2].max(0)
            assert np.any(b < low) or np.any(a > high), body["id"]


@pytest.mark.parametrize("level", [1, 2, 3])
def test_p1_colour_schemes_repaint_every_role_consistently(level):
    from sim_exam.tasks.p1.templates import templates

    authored = templates(level)
    authored_colors = {identity: color for identity, _, color, *_ in authored.pile}
    authored_colors.update(
        {
            f"distractor_{i}": color
            for i, (_, color, _) in enumerate(authored.distractors)
        }
    )
    schemes = set()
    # Until every colour scheme has been drawn.
    for seed in range(64):
        scene = generate_scene("P1", level, seed)
        paint = scene.config["randomization"]["colors"]
        schemes.add(scene.config["randomization"]["color_scheme"])
        for body in scene.bodies:
            if "construction_piece" in body["tags"]:
                asset = scene.assets[body["asset_id"]]
                assert asset["color_name"] == paint[authored_colors[body["id"]]]
                assert asset["texture"]["image"].endswith(f"/{asset['color_name']}.png")
        if len(schemes) == len(authored.color_schemes):
            break
    assert schemes == set(range(len(authored.color_schemes)))


def test_sorter_throats_fit_real_parts_and_do_not_fill_the_opening():
    for shape in ["triangle", "square", "circle", "star", "hexagon"]:
        width, gap, chamfer = 0.0252, 0.0015, 0.001
        opening = Polygon(regular_polygon(shape, width + gap))
        assert opening.covers(Polygon(regular_polygon(shape, width)))
        parts = lid_parts(shape, width, gap, chamfer, 0.047, 0.006)
        # The exact hole axis must not lie inside any convex collision part.
        for part in parts:
            hull = ConvexHull(geometry_mesh(part).vertices)
            assert not np.all(hull.equations[:, 3] < -1e-9)
        if shape in ["square", "star"]:
            oversized = regular_polygon(shape, width * 1.20)
            for angle in np.linspace(0, 2 * np.pi, 73):
                r = np.array(
                    [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
                )
                assert not opening.covers(Polygon(oversized @ r.T))


def test_p2_declared_symmetries_preserve_the_actual_hole_profile():
    for shape in ["triangle", "square", "star", "hexagon"]:
        asset = block(
            shape, 0.036, 0.036, "red", "test", grasp_tilts_deg=[0], grasp_preload_n=1.0
        )
        points = np.column_stack([asset["profile"], np.zeros(len(asset["profile"]))])
        original = Polygon(points[:, :2])
        for symmetry in asset["orientation_symmetries"]:
            rotated = Polygon(Rotation.from_quat(symmetry).apply(points)[:, :2])
            assert original.symmetric_difference(rotated).area < 1e-12
        np.testing.assert_allclose(asset["center_of_mass"], 0, atol=1e-12)


def test_round_piece_alignment_removes_tilt_without_constraining_yaw():
    from sim_exam.core.scene import closest_equivalent_rotation

    actual = Rotation.from_euler("xyz", [0.1, -0.2, 1.1])
    aligned = closest_equivalent_rotation(
        [0, 0, 0, 1], actual.as_quat(), [[0, 0, 0, 1]], [0, 0, 1]
    )
    np.testing.assert_allclose(aligned.apply([0, 0, 1]), [0, 0, 1], atol=1e-10)
    assert (aligned * actual.inv()).magnitude() == pytest.approx(
        np.arccos(actual.apply([0, 0, 1])[2])
    )


def arranged(scene):
    state = initial_state(scene)
    for t in scene.goal["targets"]:
        state["bodies"][t["body"]].update(
            position=t["position"], quaternion=t["quaternion"]
        )
    return state


def test_p1_relative_geometry_and_color_credit_are_separate():
    scene = generate_scene("P1", 2, 0, variant=0)
    state = arranged(scene)
    ev = RewardEvaluator(scene)
    assert all(
        placed(ev, state, i, color=True) for i in range(len(scene.goal["targets"]))
    )
    # Shift the whole construction within the printed footprint tolerance:
    # the structure is judged relative to its anchor.
    moved = copy.deepcopy(state)
    for t in scene.goal["targets"]:
        moved["bodies"][t["body"]]["position"] = (
            np.array(t["position"]) + [0.012, -0.009, 0]
        ).tolist()
    assert all(
        placed(ev, moved, i, color=True) for i in range(len(scene.goal["targets"]))
    )
    # A same-shape, same-size distractor in another colour takes one slot.
    index, target, wrong = next(
        (i, t, b)
        for i, t in enumerate(scene.goal["targets"])
        if i > 0
        for b in scene.bodies
        if "distractor" in b["tags"]
        and scene.assets[b["asset_id"]]["shape_name"]
        == scene.assets[t["asset_id"]]["shape_name"]
        and scene.assets[b["asset_id"]]["size"] == scene.assets[t["asset_id"]]["size"]
    )
    assert (
        scene.assets[wrong["asset_id"]]["color_name"]
        != scene.assets[target["asset_id"]]["color_name"]
    )
    wrong_state = copy.deepcopy(state)
    wrong_state["bodies"][wrong["id"]].update(
        position=target["position"], quaternion=target["quaternion"]
    )
    wrong_state["bodies"][target["body"]]["position"] = [0.6, 0.6, 0.04]
    assert placed(ev, wrong_state, index)
    assert not placed(ev, wrong_state, index, color=True)


def test_p1_same_shape_same_color_instances_can_be_swapped():
    scene = generate_scene("P1", 1, 0, variant=0)
    state = arranged(scene)
    (
        state["bodies"]["cube_a"]["position"],
        state["bodies"]["cube_b"]["position"],
    ) = (
        state["bodies"]["cube_b"]["position"],
        state["bodies"]["cube_a"]["position"],
    )
    ev = RewardEvaluator(scene)
    assert all(
        placed(ev, state, i, color=True) for i in range(len(scene.goal["targets"]))
    )


def test_oversized_credit_requires_stable_tabletop_objects_without_insertion_attempts():
    scene = generate_scene("P2", 3, 0)
    ev = RewardEvaluator(scene)
    state = initial_state(scene)
    for time in [0, 0.1, 0.2, 0.3]:
        state["time"] = time
        ev.observe(state)
    assert oversized_left(ev, state)
    for position in [[2, 0, 0.02], [0.42, 0.14, 0.2], [0.42, 0.14, -0.1]]:
        bad = copy.deepcopy(state)
        bad["bodies"]["oversized_square"]["position"] = position
        assert not oversized_left(ev, bad)
    state["mechanisms"] = {
        "sorter_contacts": {"oversized_attempts": ["oversized_square"]}
    }
    assert not oversized_left(ev, state)


def test_measured_wrong_cavity_retries_are_consumed_once_and_exhaust_the_budget():
    scene = generate_scene("P2", 1, 0)
    ev = RewardEvaluator(scene)
    state = initial_state(scene)
    checkpoint = "insert_triangle"
    for i, count in enumerate([1, 1, 1, scene.config["limits"]["max_retry"]]):
        state.update(
            time=i * 0.1,
            mechanisms={"sorter_contacts": {"retry_counts": {checkpoint: count}}},
        )
        report = ev.observe(state)
        assert report["counts"]["retry"] == count
    assert next(c for c in report["checkpoints"] if c["id"] == checkpoint)["failed"]


def test_sorter_quality_scores_only_robot_pressed_hole_contact():
    scene = generate_scene("P2", 1, 0, variant=0)
    mechanism = SorterContacts(scene)
    batch = SimpleNamespace(
        shape0=[0, 0],
        shape1=[1, 2],
        force=np.array([[80.0, 0, 0, 0, 0, 0], [3.0, 0, 0, 0, 0, 0]]),
    )
    env = SimpleNamespace(
        runtime=SimpleNamespace(get_contacts=lambda: batch),
        shape_bodies=[0, 1, 2, 3],
        body_labels=[
            "block_triangle",
            "sorter_base",
            "sorter_triangle_lid_0",
            "left/link7",
        ],
    )
    ev = RewardEvaluator(scene)

    def measure(time):
        mechanism._measure(env, time)
        return quality(ev, {"mechanisms": {mechanism.name: mechanism.snapshot()}})

    score, extras = measure(0)
    # Nothing inserted yet: no insertion to rate.
    assert score == 0
    assert extras["peak_force_quality"] == 1
    assert extras["cavity_landing_peak_forces_n"]["block_triangle"] == 80
    # A released block striking the rim is reported, not scored.
    batch.force[1, 0] = 41
    score, extras = measure(0.001)
    assert extras["peak_force_quality"] == 1
    assert extras["sorter_contact_peaks"]["block_triangle"]["lid"]["free"] == {
        "force_n": 41.0,
        "time": 0.001,
    }
    # The same rim force while a finger touches the block is pressing.
    batch.shape0, batch.shape1 = [0, 0, 0], [1, 2, 3]
    batch.force = np.array(
        [[80.0, 0, 0, 0, 0, 0], [41.0, 0, 0, 0, 0, 0], [2.0, 0, 0, 0, 0, 0]]
    )
    score, extras = measure(0.002)
    assert extras["peak_force_quality"] == pytest.approx(2 / 3)
    assert score == 0
    # Q averages over the inserted blocks only.
    order = ev.goal["insertion_order"]
    ev.first_achieved[f"insert_{order[0]}"] = 0
    score, _ = measure(0.003)
    assert score == (0 if order[0] == "triangle" else 1)
    ev.first_achieved.update({f"insert_{s}": 0 for s in order})
    score, _ = measure(0.004)
    assert score == pytest.approx(2 / 3)


def test_sorter_splits_contact_peaks_by_part_and_robot_touch():
    scene = generate_scene("P2", 1, 0, variant=0)
    mechanism = SorterContacts(scene)
    batch = SimpleNamespace(
        shape0=[0, 0, 0],
        shape1=[1, 2, 3],
        force=np.array(
            [[12.0, 0, 0, 0, 0, 0], [0, 5.0, 0, 0, 0, 0], [2.0, 0, 0, 0, 0, 0]]
        ),
    )
    env = SimpleNamespace(
        runtime=SimpleNamespace(get_contacts=lambda: batch),
        shape_bodies=[0, 1, 2, 3],
        body_labels=[
            "block_square",
            "sorter_square_lid_0",
            "sorter_panel_0_0",
            "right/link7",
        ],
    )
    mechanism._measure(env, 1.0)
    batch.shape1 = [2, 1]
    batch.force = np.array([[21.0, 0, 0, 0, 0, 0], [1.0, 0, 0, 0, 0, 0]])
    mechanism._measure(env, 2.0)
    peaks = mechanism.snapshot()["part_peaks"]["block_square"]
    assert peaks["lid"] == {
        "robot": {"force_n": 12.0, "time": 1.0},
        "free": {"force_n": 1.0, "time": 2.0},
    }
    assert peaks["panel"] == {
        "robot": {"force_n": 5.0, "time": 1.0},
        "free": {"force_n": 21.0, "time": 2.0},
    }
    # Quality sums lid and panel only while the robot touches the block: 12 + 5 N.
    assert mechanism.snapshot()["peak_forces"]["block_square"] == 17.0


def test_each_new_wrong_cavity_entry_counts_once():
    scene = generate_scene("P2", 1, 0, variant=0)
    mechanism = SorterContacts(scene)
    ids = {b["id"]: i for i, b in enumerate(scene.bodies)}
    positions = np.array([[b["position"] for b in scene.bodies]], dtype=float)
    orientations = np.array([[b["quaternion"] for b in scene.bodies]], dtype=float)
    batch = SimpleNamespace(shape0=[], shape1=[], force=np.empty((0, 6)))
    env = SimpleNamespace(
        body_ids=ids,
        runtime=SimpleNamespace(
            get_contacts=lambda: batch,
            get_body_state=lambda: SimpleNamespace(
                position=positions, orientation=orientations
            ),
        ),
    )
    index = ids["block_triangle"]
    wrong = next(
        t["position"] for t in scene.goal["targets"] if t["cavity"] == "square"
    )
    positions[0, index] = wrong
    mechanism.after_step(env, 0.1)
    mechanism.after_step(env, 0.2)
    assert mechanism.snapshot()["retry_counts"] == {"insert_triangle": 1}
    positions[0, index, 2] = 0.3
    mechanism.after_step(env, 0.3)
    positions[0, index] = wrong
    mechanism.after_step(env, 0.4)
    assert mechanism.snapshot()["retry_counts"] == {"insert_triangle": 2}


@pytest.mark.parametrize("level", [1, 2, 3])
def test_all_b1_levels_penalize_out_of_order_insertion(level):
    scene = generate_scene("P2", level, 0, variant=0)
    ev = RewardEvaluator(scene)
    state = initial_state(scene)
    shape = scene.goal["insertion_order"][1]
    ev.first_achieved[f"grasp_{shape}"] = 0
    target = next(t for t in scene.goal["targets"] if t["body"] == f"block_{shape}")
    state["bodies"][f"block_{shape}"].update(
        position=target["position"], quaternion=target["quaternion"]
    )
    for tick in range(5):
        state["time"] = tick / 10
        report = ev.observe(state)
    checkpoint = next(c for c in report["checkpoints"] if c["id"] == f"insert_{shape}")
    assert checkpoint["achieved_at"] is None
    assert checkpoint["failed"]


def test_p2_order_accuracy_counts_first_correct_cavity_entries_and_missing_items():
    ev = RewardEvaluator(generate_scene("P2", 3, 0, variant=0))
    entries = [
        {"body": "block_triangle", "cavity": "square"},  # Wrong cavity is no success.
        {"body": "block_triangle", "cavity": "triangle"},
        {
            "body": "block_triangle",
            "cavity": "triangle",
        },  # Duplicate must not shift order.
        {"body": "block_circle", "cavity": "circle"},
        {"body": "block_square", "cavity": "square"},
    ]
    _, extras = quality(ev, {"mechanisms": {"sorter_contacts": {"entries": entries}}})
    assert extras["insertion_order_observed"] == ["triangle", "circle", "square"]
    assert extras["insertion_order_accuracy"] == pytest.approx(
        sum(
            a == b
            for a, b in zip(
                ["triangle", "circle", "square"], ev.scene.goal["insertion_order"]
            )
        )
        / 5
    )


def test_historical_a1_progress_does_not_make_a_collapsed_construction_successful():
    scene = generate_scene("P1", 1, 0)
    ev = RewardEvaluator(scene)
    state = initial_state(scene)
    # Model checkpoints achieved earlier, followed by a collapsed final layout.
    ev.first_achieved = {c["id"]: 0 for c in scene.goal["checkpoints"]}
    report = ev.observe(state)
    assert report["P"] == pytest.approx(1)
    assert report["SR"] == 0
    assert np.isfinite(report["Q"])
    assert np.isfinite(report["Score"])


@pytest.mark.parametrize("regrasp", [False, True])
@pytest.mark.parametrize("support", ["two_fingers", "single_finger", "palm"])
def test_p1_final_stability_counts_two_seconds_after_release(regrasp, support):
    scene = generate_scene("P1", 1, 0, variant=0)
    state = initial_state(scene)
    for target in scene.goal["targets"]:
        state["bodies"][target["body"]].update(
            position=list(target["position"]), quaternion=list(target["quaternion"])
        )
    held = scene.goal["targets"][-1]["body"]
    state["grippers"] = {
        "left": {
            "closed": True,
            "finger_bodies": ["left/link7", "left/link8"],
            "position": state["bodies"][held]["position"],
            "linear_velocity": [0, 0, 0],
        }
    }
    contacts = [
        {"a": "left/link7", "b": held, "force": [0, 1, 0, 0, 0, 0]},
        {"a": "left/link8", "b": held, "force": [0, -1, 0, 0, 0, 0]},
    ]
    if support == "single_finger":
        contacts = contacts[:1]
    elif support == "palm":
        contacts = [{"a": "left/link6", "b": held, "force": [0, 0, 2, 0, 0, 0]}]
    ev = RewardEvaluator(scene)
    end = 5.6 if regrasp else 4.1
    for tick in range(round(end * 10) + 1):
        closed = tick <= 20 or (regrasp and tick == 35)
        state["grippers"]["left"]["closed"] = closed and support == "two_fingers"
        state["contacts"] = contacts if closed else []
        state["time"] = tick / 10
        report = ev.observe(state)
        assert report["SR"] == int(tick == round(end * 10))


def test_untouched_a1_distractor_does_not_steal_the_placed_reference():
    scene = generate_scene("P1", 2, 0)
    state = initial_state(scene)
    ev = RewardEvaluator(scene)
    assert not placed(ev, state, 0)
    target = scene.goal["targets"][0]
    state = copy.deepcopy(state)
    state["bodies"][target["body"]].update(
        position=target["position"], quaternion=target["quaternion"]
    )
    assert placed(ev, state, 0, color=True)


def test_p1_credits_a_placed_lower_pier_while_identical_pieces_remain_scattered():
    scene = generate_scene("P1", 3, 0, variant=0)
    state = initial_state(scene)
    for target in scene.goal["targets"][:2]:
        state["bodies"][target["body"]].update(
            position=target["position"], quaternion=target["quaternion"]
        )
    ev = RewardEvaluator(scene)
    assert placed(ev, state, 0, color=True)
    assert placed(ev, state, 1, color=True)
    assert not placed(ev, state, 2, color=True)


@pytest.mark.parametrize("level", [1, 2, 3])
def test_p1_bottom_layer_must_stand_on_its_printed_footprint(level):
    scene = generate_scene("P1", level, 0, variant=0)
    ev = RewardEvaluator(scene)
    mat = next(b for b in scene.bodies if "base_mat" in b["tags"])
    assert "goal_card" in mat["tags"] and mat["static"]
    assert (
        scene.goal["base_mat_image"]
        == scene.assets[mat["asset_id"]]["texture"]["image"]
    )
    bottom = [i for i, t in enumerate(scene.goal["targets"]) if not t["supports"]]
    upper = [i for i, t in enumerate(scene.goal["targets"]) if t["supports"]]
    assert bottom and upper
    # The same correct structure built 5 cm away from the printed footprint
    # loses the bottom layer and, through the support requirements, is not
    # complete.
    state = arranged(scene)
    for t in scene.goal["targets"]:
        state["bodies"][t["body"]]["position"] = (
            np.array(t["position"]) + [0.05, 0, 0]
        ).tolist()
    assert not any(placed(ev, state, i) for i in bottom)
    assert not complete(ev, state)


def test_reference_frame_ignores_box_symmetries_without_moving_other_pieces():
    scene = generate_scene("P1", 3, 0, variant=0)
    reference = scene.goal["targets"][0]
    asset = scene.assets[reference["asset_id"]]
    for symmetry in asset["orientation_symmetries"]:
        state = arranged(scene)
        state["bodies"][reference["body"]]["quaternion"] = (
            (Rotation.from_quat(reference["quaternion"]) * Rotation.from_quat(symmetry))
            .as_quat()
            .tolist()
        )
        ev = RewardEvaluator(scene)
        assert all(
            placed(ev, state, i, color=True) for i in range(len(scene.goal["targets"]))
        )


@pytest.mark.parametrize("yaw", [135, 220])
def test_p1_global_rotation_is_immune_to_the_reference_box_symmetry(yaw):
    scene = generate_scene("P1", 2, 0, variant=0)
    state = arranged(scene)
    origin = np.asarray(scene.goal["targets"][0]["position"])
    rotation = Rotation.from_euler("z", yaw, degrees=True)
    for t in scene.goal["targets"]:
        state["bodies"][t["body"]].update(
            position=(
                rotation.apply(np.asarray(t["position"]) - origin) + origin
            ).tolist(),
            quaternion=(rotation * Rotation.from_quat(t["quaternion"]))
            .as_quat()
            .tolist(),
        )
    ev = RewardEvaluator(scene)
    assert all(
        placed(ev, state, i, color=True) for i in range(len(scene.goal["targets"]))
    )


def test_diagram_reference_preserves_aspect_and_invalidates_changed_pixels(
    tmp_path, monkeypatch
):
    from sim_exam.core.render import render_reference
    from sim_exam.paths import asset_root

    # The real assets plus one diagram image in a temporary asset root.
    root = tmp_path / "assets"
    root.mkdir()
    for entry in asset_root().iterdir():
        (root / entry.name).symlink_to(entry)
    monkeypatch.setenv("SIM_EXAM_ASSETS", str(root))
    source = root / "diagram.png"
    scene = generate_scene("example")
    scene.goals[0]["views"] = [{"image": "diagram.png", "width": 80, "height": 80}]
    Image.new("RGB", (80, 20), "red").save(source)
    first = render_reference(scene, 0, 0, tmp_path / "cache")
    with Image.open(first) as image:
        assert image.size == (80, 80)
        assert image.getpixel((40, 40)) == (255, 0, 0)
        assert image.getpixel((40, 5)) != (255, 0, 0)
    Image.new("RGB", (80, 20), "blue").save(source)
    second = render_reference(scene, 0, 0, tmp_path / "cache")
    assert second != first
    with Image.open(second) as image:
        assert image.getpixel((40, 40)) == (0, 0, 255)


def test_p1_symmetric_build_prefers_the_frame_on_its_printed_footprint():
    # A measured L1 house: two identical walls let the mirrored
    # frame fit with a slightly smaller error sum; that frame put each wall
    # on the other wall's printed footprint and failed a correct build.
    scene = generate_scene("P1", 1, 0, variant=0)
    state = arranged(scene)
    offsets_mm = {
        "cube_a": [-0.04, -0.05, 0.04],
        "cube_b": [-0.06, 0.17, 0.04],
        "slab": [0.14, 0.44, 0.07],
        "roof": [-0.13, 0.39, 0.1],
    }
    for target in scene.goal["targets"]:
        state["bodies"][target["body"]]["position"] = (
            np.asarray(target["position"])
            + np.asarray(offsets_mm[target["body"]]) / 1000
        ).tolist()
    ev = RewardEvaluator(scene)
    assert all(
        placed(ev, state, i, color=True) for i in range(len(scene.goal["targets"]))
    )
