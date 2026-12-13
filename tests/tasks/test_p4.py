"""P4 unlocking puzzles: geometry contracts, burr analysis and scoring."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim_exam.core.assets import geometry_mesh
from sim_exam.core.reward import RewardEvaluator
from sim_exam.core.state import initial_state
from sim_exam.tasks.p4 import burr, drawer, families, keyhole
from sim_exam.tasks.p4.scoring import world_vertices
from tests.scene_cache import generate_scene


def family_scenes(level, family, count=1, split="test"):
    """The first ``count`` scenes of ``family`` (seeds in order)."""
    found = []
    for seed in range(256):
        scene = generate_scene("P4", level, seed, split=split, variant=0)
        if scene.config["randomization"]["family"] == family:
            found.append(scene)
            if len(found) == count:
                return found
    raise AssertionError(f"P4 L{level} never samples {family}")


def body(scene, name):
    return next(b for b in scene.bodies if b["id"] == name)


def local_vertices(scene, name, frame):
    """``name``'s collision vertices in the frame of the body ``frame``."""
    state = initial_state(scene)
    fixed = body(scene, frame)
    return (
        Rotation.from_quat(fixed["quaternion"])
        .inv()
        .apply(world_vertices(scene, state, name) - fixed["position"])
    )


@pytest.mark.parametrize("level", [1, 2, 3])
def test_instruction_names_the_scored_mat(level):
    """The prompt names the mat the goal's target region is on, and only it."""
    from sim_exam.tasks.p4.common import MAT_PROMPTS

    for seed in range(6):
        scene = generate_scene("P4", level, seed, variant=0)
        for goal in scene.goals:
            side = goal["targets"][0]["region"].removeprefix("rest_")
            other = next(s for s in MAT_PROMPTS if s != side)
            assert MAT_PROMPTS[side] in goal["instruction"]
            assert MAT_PROMPTS[other] not in goal["instruction"]


@pytest.mark.parametrize("level", [1, 2])
def test_every_family_and_template_is_sampled_in_both_splits(level):
    from sim_exam.tasks import config
    from sim_exam.tasks.p4.common import CONFIG

    layout = config.level_layout(CONFIG, level)["families"]
    assert len(families(level)) == len(layout) == 3
    for split in ("train", "test"):
        randomization = [
            generate_scene("P4", level, seed, split=split).config["randomization"]
            for seed in range(48)
        ]
        assert {(r["family"], r["structure"]["name"]) for r in randomization} == {
            (family, template["name"])
            for family, spec in layout.items()
            for template in spec["templates"]
        }


def test_l1_head_bar_only_passes_when_aligned():
    (scene,) = family_scenes(1, "bayonet")
    base = scene.assets[
        next(b for b in scene.bodies if b["id"] == "lock_base")["asset_id"]
    ]
    head = scene.metadata["head_size_m"]
    gap = scene.metadata["gap_m"]
    assert base["slot_width_m"] == pytest.approx(head[1] + gap)
    assert base["slot_length_m"] == pytest.approx(head[0] + gap)
    # The shaft must pass the slot, the head bar only along the slot.
    from sim_exam.tasks.p4.bayonet import SHAFT_D

    assert SHAFT_D < base["slot_width_m"] < head[0]
    offset = abs(
        (scene.metadata["peg_yaw_rad"] - scene.metadata["slot_yaw_rad"] + np.pi / 2)
        % np.pi
        - np.pi / 2
    )
    assert offset > scene.metadata["yaw_tolerance_rad"] * 3, "peg starts locked"


def test_l2_dependency_chain_is_encoded_in_checkpoints():
    (scene,) = family_scenes(2, "lockbox")
    ids = [c["id"] for c in scene.goal["checkpoints"]]
    assert ids == ["latch", "slider", "key_out", "place"]
    for previous, checkpoint in zip(ids, scene.goal["checkpoints"][1:]):
        assert checkpoint["requires"] == [previous]
    slider = next(b for b in scene.bodies if b["id"] == "slider")
    latch = next(b for b in scene.bodies if b["id"] == "latch")
    assert slider["joint"]["type"] == "prismatic"
    assert latch["joint"]["type"] == "revolute"
    assert slider["joint"]["upper"] >= scene.metadata["slider_travel_m"]


def test_burr_catalog_designs_are_solid_connected_and_single_key():
    designs = burr.catalog()
    assert len(designs) >= 2
    union = set().union(*(burr.full_cells(n) for n in burr.STICKS))
    for design in designs:
        cells = [c for piece in design.pieces.values() for c in piece]
        assert len(cells) == len(set(cells)) == len(union), "solid: every cell once"
        assert all(burr.connected(p) for p in design.pieces.values())
        assert len(design.stages) >= 4
        assert design.stages[0] == (design.sequence[0][0],)
        assert design.sequence[0][0] == "KX"
        assert all(d in burr.ALLOWED[n] for n, d, _, _ in design.sequence)


def test_burr_piece_parts_keep_the_gap_only_on_outer_faces():
    design = burr.catalog()[0]
    gap = 0.0015
    parts = burr.piece_parts(design.pieces["KX"], 0, gap)
    lows = [np.array(p["position"]) - np.array(p["size"]) / 2 for p in parts]
    highs = [np.array(p["position"]) + np.array(p["size"]) / 2 for p in parts]
    assert min(low[0] for low in lows) == pytest.approx(
        -burr.HALF * burr.UNIT_M + gap / 2
    )
    assert max(h[0] for h in highs) == pytest.approx(burr.HALF * burr.UNIT_M - gap / 2)
    # Boxes of one piece do not overlap each other.
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            assert np.any(highs[i] <= lows[j] + 1e-9) or np.any(
                highs[j] <= lows[i] + 1e-9
            )


def test_l3_pieces_do_not_interpenetrate_initially():
    scene = generate_scene("P4", 3, 0, variant=0)
    from sim_exam.core.state import initial_state

    state = initial_state(scene)
    boxes = {}
    for body in scene.bodies:
        if "puzzle_piece" in body["tags"]:
            v = world_vertices(scene, state, body["id"])
            boxes[body["id"]] = (v.min(axis=0), v.max(axis=0))
    names = list(boxes)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            lo = np.maximum(boxes[a][0], boxes[b][0])
            hi = np.minimum(boxes[a][1], boxes[b][1])
            overlap = hi - lo
            # Interlocked bars share bounding boxes but never more than a
            # notch depth minus the clearance in every axis at once.
            assert np.any(overlap <= 0) or np.min(overlap) < 4 * burr.UNIT_M


def test_resting_predicate_requires_release_inside_the_mat():
    (scene,) = family_scenes(1, "bayonet")
    from sim_exam.core.state import initial_state

    ev = RewardEvaluator(scene)
    state = initial_state(scene)
    region = scene.regions["rest_left"]
    peg = state["bodies"]["peg"]
    peg["position"] = [
        region["center"][0],
        region["center"][1],
        region["floor_z"] + 0.0055,
    ]
    peg["quaternion"] = Rotation.identity().as_quat().tolist()
    state["grippers"] = {}
    for t in np.arange(0, 1.6, 0.1):
        state["time"] = float(t)
        ev.observe(state)
    assert ev.predicate(
        {"predicate": "resting", "args": {"body": "peg", "region": "rest_left"}}, state
    )
    assert not ev.predicate(
        {"predicate": "resting", "args": {"body": "peg", "region": "rest_right"}}, state
    )


def test_l3_carrying_the_whole_burr_onto_a_mat_removes_nothing():
    scene = generate_scene("P4", 3, 0, variant=0)
    side = scene.goal["targets"][0]["region"]
    other = "rest_left" if side == "rest_right" else "rest_right"
    pieces = [b["id"] for b in scene.bodies if "puzzle_piece" in b["tags"]]
    key = f"burr_{scene.metadata['design']['sequence'][0][0]}"
    loose = next(p for p in pieces if p != key)

    def fresh():
        state = initial_state(scene)
        state["grippers"] = {}
        return state

    def lay(names, region):
        """Translate ``names`` together onto the floor of ``region``."""
        spec = scene.regions[region]
        low = min(world_vertices(scene, state, n)[:, 2].min() for n in names)
        center = np.mean([state["bodies"][n]["position"] for n in names], axis=0)
        shift = [*(np.asarray(spec["center"][:2]) - center[:2]), 0]
        shift[2] = spec["floor_z"] + 0.001 - low
        for n in names:
            state["bodies"][n]["position"] = (
                np.asarray(state["bodies"][n]["position"]) + shift
            ).tolist()

    def achieved():
        ev = RewardEvaluator(scene)
        for t in np.arange(0, 1.6, 0.1):
            state["time"] = float(t)
            report = ev.observe(state)
        return {c["id"] for c in report["checkpoints"] if c["achieved_at"] is not None}

    # The intact assembly lying on the key's mat: every piece is on the mat and
    # still, but none is apart from the others.
    state = fresh()
    lay(pieces, side)
    assert not {i for i in achieved() if i.startswith("removed_")}
    # A piece pulled clear while the key is still in the assembly.
    state = fresh()
    lay([loose], other)
    assert not {i for i in achieved() if i.startswith("removed_")}
    # Once the key lies apart on its own mat, both count.
    lay([key], side)
    assert {i for i in achieved() if i.startswith("removed_")} == {
        f"removed_{key[5:]}",
        f"removed_{loose[5:]}",
    }


def test_l3_quality_rates_only_pieces_the_robot_touched():
    from sim_exam.tasks.p4.scoring import quality

    scene = generate_scene("P4", 3, 0, variant=0)
    ev = RewardEvaluator(scene)
    measured = {"peak_forces": {"burr_KX": 30.0}, "robot_peak_forces": {}}
    state = {"mechanisms": {"puzzle_contacts": measured}}
    assert quality(ev, state)[0] == 0
    measured["robot_peak_forces"] = {"burr_KX": 5.0, "burr_LX": 2.0}
    # KX at 30 N is past 2 x force_ref (10 N); LX untouched by the puzzle.
    assert quality(ev, state)[0] == pytest.approx(0.5)


def test_all_bayonet_templates_start_with_head_clear_of_cavity_walls():
    from sim_exam.tasks.p4.bayonet import CAVITY_INNER

    observed = set()
    for scene in family_scenes(1, "bayonet", 24):
        observed.add(scene.config["randomization"]["structure"]["name"])
        base = next(body for body in scene.bodies if body["id"] == "lock_base")
        peg = next(body for body in scene.bodies if body["id"] == "peg")
        half = np.asarray(scene.metadata["head_size_m"][:2]) / 2
        corners = np.array(
            [[x, y, 0] for x in (-half[0], half[0]) for y in (-half[1], half[1])]
        )
        world = Rotation.from_quat(peg["quaternion"]).apply(corners) + peg["position"]
        local = (
            Rotation.from_quat(base["quaternion"]).inv().apply(world - base["position"])
        )
        assert np.max(np.abs(local[:, :2])) <= CAVITY_INNER / 2 - 0.0005 + 1e-12
    assert observed == {"standard", "compact", "elongated"}


@pytest.mark.parametrize("level,family", [(1, "keyhole"), (2, "gate")])
def test_keyhole_head_only_passes_the_plate_at_the_window(level, family):
    for scene in family_scenes(level, family, 6):
        meta = scene.metadata
        base = scene.assets[body(scene, "lock_base")["asset_id"]]
        gap, head = meta["gap_m"], meta["head_diameter_m"]
        assert base["slot_width_m"] == pytest.approx(keyhole.SHAFT_D + gap)
        assert base["window_size_m"] == pytest.approx(head + gap)
        # The shaft passes the slot, the head only the window.
        assert keyhole.SHAFT_D < base["slot_width_m"] < head < base["window_size_m"]
        pin = local_vertices(scene, "peg", "lock_base")
        head_part = pin[pin[:, 2] <= pin[:, 2].min() + keyhole.HEAD_T + 1e-9]
        center = (head_part.min(axis=0) + head_part.max(axis=0)) / 2
        # Locked: the head lies under the plate, too far from the window to
        # rise through it (its centre must be within half the gap).
        assert -center[0] > (base["window_size_m"] - head) / 2 + 0.01
        assert head_part[:, 2].max() < base["plate_top_m"] - keyhole.PLATE
        # At any yaw the star head is wider than the slot and passes the
        # window with the level's gap.
        xy = head_part[:, :2] - center[:2]
        widths = [
            np.ptp(xy @ [np.cos(t), np.sin(t)]) for t in np.linspace(0, np.pi, 181)
        ]
        assert min(widths) > base["slot_width_m"]
        assert max(widths) <= base["window_size_m"] - gap + 1e-9
        # Sliding along local +x reaches the window; the slot reaches back
        # behind the shaft's start.
        assert base["slot_end_m"] < center[0] - keyhole.SHAFT_D / 2
        # Unlocked exactly where the head fits the window: anywhere in its play
        # (half the gap each way), not 2 mm beyond, nor at the start; a head
        # risen into the plate is in the window wherever its centre is.
        unlock = next(c for c in scene.goal["checkpoints"] if c["id"] == "unlock")
        ev, state = RewardEvaluator(scene), initial_state(scene)
        assert not ev.predicate(unlock, state)
        pin = state["bodies"]["peg"]
        rest = list(pin["position"])
        turn = Rotation.from_euler("z", meta["slide_yaw_rad"])
        for offset, rise, inside in [
            ((0, 0), 0, True),
            ((-gap / 2, gap / 2), 0, True),
            ((-gap / 2 - 0.002, 0), 0, False),
            ((0, gap / 2 + 0.002), 0, False),
            ((-gap / 2 - 0.002, 0), keyhole.HEAD_T, True),
        ]:
            xy = np.asarray(meta["window_xy"]) + turn.apply([*offset, 0])[:2]
            pin["position"] = [*xy, rest[2] + rise]
            assert ev.predicate(unlock, state) is inside, (offset, rise)
        extract = next(c for c in scene.goal["checkpoints"] if c["id"] == "extract")
        assert extract["requires"] == ["unlock"]


def test_bent_keyhole_shaft_follows_two_turns_but_cannot_take_a_shortcut():
    for scene in family_scenes(1, "keyhole", 8):
        fixture = body(scene, "lock_base")
        rotation = Rotation.from_quat(fixture["quaternion"])
        route = rotation.inv().apply(
            np.c_[
                np.asarray(scene.metadata["pin_route_xy"]) - fixture["position"][:2],
                np.zeros(4),
            ]
        )[:, :2]
        assert route.shape == (4, 2)
        segments = np.diff(route, axis=0)
        np.testing.assert_allclose(
            np.sum(segments[:-1] * segments[1:], axis=1), 0, atol=1e-12
        )
        asset = scene.assets[fixture["asset_id"]]
        head_room = (
            asset["plate_top_m"]
            - keyhole.PLATE
            - asset["cavity_floor_m"]
            - keyhole.HEAD_T
        )
        assert 0 < scene.metadata["slide_lift_m"] < head_room
        plate = [
            part
            for part in asset["collision"]
            if part["position"][2] > keyhole.FLOOR + keyhole.CAVITY_WALL_H
        ]
        angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        shaft = keyhole.SHAFT_D / 2 * np.c_[np.cos(angles), np.sin(angles)]

        def blocked(points):
            probes = (np.asarray(points)[:, None, :] + shaft).reshape(-1, 2)
            for part in plate:
                center, half = (
                    np.asarray(part["position"][:2]),
                    np.asarray(part["size"][:2]) / 2,
                )
                if np.any(np.all(np.abs(probes - center) < half - 1e-10, axis=1)):
                    return True
            return False

        for a, b in zip(route, route[1:]):
            assert not blocked(np.linspace(a, b, 31))
        assert blocked(np.linspace(route[0], route[-1], 61))
        corners = [
            cp for cp in scene.goal["checkpoints"] if cp["id"].startswith("corner_")
        ]
        assert [cp["requires"] for cp in corners] == [["grasp"], ["corner_1"]]
        # A corner counts once the shaft is in the next leg past the junction
        # square, wherever it turned: never on the legs before, always there.
        ev, state = RewardEvaluator(scene), initial_state(scene)
        pin = state["bodies"]["peg"]
        z = pin["position"][2]
        world = np.asarray(scene.metadata["pin_route_xy"])
        entered = asset["slot_width_m"] / 2
        for index, corner in enumerate(corners, 1):
            for a, b in zip(world[:index], world[1 : index + 1]):
                for xy in np.linspace(a, b, 31):
                    pin["position"] = [*xy, z]
                    assert not ev.predicate(corner, state)
            a, b = world[index], world[index + 1]
            length = np.linalg.norm(b - a)
            for along in np.linspace(entered + 1e-6, length, 11):
                pin["position"] = [*(a + (b - a) * along / length), z]
                assert ev.predicate(corner, state)


def test_drawer_rotation_changes_the_physical_exit_and_goal_axis_together():
    observed = set()
    for scene in family_scenes(1, "drawer", 24):
        observed.add(round(np.rad2deg(scene.metadata["rail_yaw_rad"])))
        fixture, bar = body(scene, "lock_base"), body(scene, "key_bar")
        np.testing.assert_allclose(fixture["quaternion"], bar["quaternion"])
        direction = scene.metadata["exit_direction"]
        for checkpoint in scene.goal["checkpoints"]:
            if checkpoint["id"] in ("slide", "key_out"):
                np.testing.assert_allclose(checkpoint["args"]["axis"], direction)
    assert observed == {-45, -15, 15, 45}


def test_gate_blocks_the_slot_until_pushed_its_travel():
    for scene in family_scenes(2, "gate", 6):
        meta = scene.metadata
        gate = body(scene, "slider")
        assert gate["joint"]["type"] == "prismatic"
        assert gate["joint"]["upper"] >= meta["slider_travel_m"]
        assert gate["joint"]["lower"] == 0
        # The joint axis is in the gate's own frame, which is the base's.
        assert gate["quaternion"] == body(scene, "lock_base")["quaternion"]
        assert gate["joint"]["axis"] == [0.0, meta["gate_sign"], 0.0]
        frame = Rotation.from_quat(gate["quaternion"])
        np.testing.assert_allclose(
            frame.apply(gate["joint"]["axis"]), meta["slider_direction"], atol=1e-12
        )
        # Pushed away from the robots, clear of the carry to either mat.
        np.testing.assert_allclose(meta["slider_direction"], [1, 0, 0], atol=1e-12)
        base = scene.assets[body(scene, "lock_base")["asset_id"]]
        bar = local_vertices(scene, "slider", "lock_base")
        bar = bar[bar[:, 2] < bar[:, 2].min() + 1e-9]  # the bar's underside
        pin = local_vertices(scene, "peg", "lock_base")
        shaft = keyhole.SHAFT_D / 2
        pin_x = (pin[:, 0].min() + pin[:, 0].max()) / 2
        # The bar stands between the shaft and the window, above the plate,
        # across the shaft's path ...
        low, high = bar[:, 0].min(), bar[:, 0].max()
        assert pin_x + shaft < low and high < -base["window_size_m"] / 2
        assert bar[:, 2].min() > base["plate_top_m"]
        assert bar[:, 1].min() < -shaft and bar[:, 1].max() > shaft
        # ... and its travel takes it clear of the slot by the clearance.
        moved = bar[:, 1] + meta["gate_sign"] * meta["slider_travel_m"]
        near = moved.min() if meta["gate_sign"] > 0 else -moved.max()
        assert near >= base["slot_width_m"] / 2 + keyhole.GATE_CLEARANCE - 1e-9
        # The whole pushed gate, knob included, is clear of the window
        # column the head rises through.
        gate_all = local_vertices(scene, "slider", "lock_base")
        moved = gate_all[:, 1] + meta["gate_sign"] * meta["slider_travel_m"]
        assert np.all(np.abs(moved) > base["window_size_m"] / 2)
        # Both variants send the pin to the mat on its starting side; the
        # second also pushes the gate back.
        pin_y = body(scene, "peg")["position"][1]
        side = "left" if pin_y > meta["window_xy"][1] else "right"
        assert [g["targets"][0]["region"] for g in scene.goals] == [f"rest_{side}"] * 2
        restore = scene.goals[1]["checkpoints"][-1]
        assert restore["id"] == "gate_restored" and restore["requires"] == ["place"]
        assert restore["args"]["axis"] == [-v for v in meta["slider_direction"]]
        ids = [c["id"] for c in scene.goal["checkpoints"]]
        assert ids == ["gate", "unlock", "extract", "place"]
        for previous, checkpoint in zip(ids, scene.goal["checkpoints"][1:]):
            assert checkpoint["requires"] == [previous]


@pytest.mark.parametrize("level,family", [(1, "drawer"), (2, "catch")])
def test_drawer_bar_is_held_by_the_rail_but_slides_out_of_the_mouth(level, family):
    for scene in family_scenes(level, family, 4):
        meta = scene.metadata
        base = scene.assets[body(scene, "lock_base")["asset_id"]]
        gap = meta["gap_m"]
        assert base["channel_width_m"] == pytest.approx(drawer.FLANGE[0] + gap)
        assert base["lip_opening_m"] == pytest.approx(drawer.NECK[0] + gap)
        # The flange cannot rise through the lips; the neck passes them.
        assert drawer.NECK[0] < base["lip_opening_m"] < drawer.FLANGE[0]
        bar = local_vertices(scene, "key_bar", "lock_base")
        length = base["size"][0]
        # Closed far end: the stop block lies beyond the bar's end.
        assert bar[:, 0].max() < length / 2 - drawer.STOP
        # Open mouth: the bar protrudes toward the robots for the grasp.
        assert bar[:, 0].min() < -length / 2 - 0.04
        direction = Rotation.from_quat(body(scene, "lock_base")["quaternion"]).apply(
            [-1, 0, 0]
        )
        np.testing.assert_allclose(meta["exit_direction"], direction, atol=1e-12)
        # The exit distance takes every vertex past the beyond threshold.
        key_out = next(c for c in scene.goal["checkpoints"] if c["id"] == "key_out")
        world = world_vertices(scene, initial_state(scene), "key_bar")
        assert (world @ direction).min() + meta["exit_distance_m"] > key_out["args"][
            "threshold"
        ]
        assert (world @ direction).min() + meta["exit_distance_m"] - 0.012 < key_out[
            "args"
        ]["threshold"]


def test_catch_arm_blocks_the_stop_block_until_swung_out():
    for scene in family_scenes(2, "catch", 6):
        meta = scene.metadata
        catch = body(scene, "latch")
        swing = meta["latch_swing_sign"]
        assert swing == -meta["catch_side"]
        assert catch["joint"]["type"] == "revolute"
        # The joint only turns the catch outward, by 90 degrees.
        assert {catch["joint"]["lower"], catch["joint"]["upper"]} == {
            0.0,
            swing * np.pi / 2,
        }
        state = initial_state(scene)
        whole = world_vertices(scene, state, "latch")
        # The arm bar alone (the knob stands above the stop block's height).
        part = scene.assets[catch["asset_id"]]["collision"][0]
        arm = (
            Rotation.from_quat(catch["quaternion"]).apply(geometry_mesh(part).vertices)
            + catch["position"]
        )
        bar = world_vertices(scene, state, "key_bar")
        top = bar[:, 2].max()
        lug = bar[bar[:, 2] > top - drawer.LUG[1] + 1e-6]
        neck = drawer.NECK[0] / 2
        y = body(scene, "key_bar")["position"][1]
        # Closed: the arm crosses the bar's corridor in front of (-x) the
        # stop block, low enough to meet it.
        assert arm[:, 0].max() < lug[:, 0].min()
        assert lug[:, 0].min() - arm[:, 0].max() <= meta["gap_m"] + 1e-9
        assert arm[:, 1].min() < y - neck and arm[:, 1].max() > y + neck
        assert arm[:, 2].min() < top
        # Open: turned about the hub, every point of the catch is beside the
        # corridor of the neck and stop block.
        hub = np.asarray(catch["position"])
        turned = Rotation.from_euler("z", swing * np.pi / 2).apply(whole - hub) + hub
        assert np.all(np.abs(turned[:, 1] - y) > neck)
        ids = [c["id"] for c in scene.goal["checkpoints"]]
        assert ids == ["latch", "slide", "key_out", "place"]
        for previous, checkpoint in zip(ids, scene.goal["checkpoints"][1:]):
            assert checkpoint["requires"] == [previous]
