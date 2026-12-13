"""R1-R9: scenes rebuilt from real-rig recordings, their scoring and commands."""

import copy
import hashlib
import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from importlib import import_module
from itertools import product
from pathlib import Path

import numpy as np
import pytest
import trimesh
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from sim_exam.core.cameras import robot_visuals
from sim_exam.core.lens import project
from sim_exam.core.reward import RewardEvaluator
from sim_exam.core.scene import Scene
from sim_exam.core.station import add_station, robot_link_poses, station_layout
from sim_exam.paths import asset_path, sources_root
from sim_exam.tasks import config, level_config
from sim_exam.tasks.common.real_replay import (
    FOAM_PADS,
    calibrated_urdf,
    recording,
    rig_calibration,
    target_errors,
    teleop,
)
from tests.scene_cache import generate_scene

TASKS = [f"R{number}" for number in range(1, 10)]
# R2-R9 use published real-replay assets; R1 is built directly from its RBX.
PACKAGED = TASKS[1:]


def _state(scene, poses):
    """A measured state with ``poses`` (name -> (position, xyzw)), jaws open."""
    bodies = {
        body["id"]: {"position": body["position"], "quaternion": body["quaternion"]}
        for body in scene.bodies
    }
    for name, (position, quaternion) in poses.items():
        bodies[name] = {"position": list(position), "quaternion": list(quaternion)}
    return {
        "time": 0.0,
        "bodies": bodies,
        "grippers": {
            side: {"opening": 0.1, "commanded_opening": 0.1, "contacts": []}
            for side in ("left", "right")
        },
        "contacts": [],
    }


def _final(task):
    data = teleop(task)
    names = [str(name) for name in data["reference_bodies"]]
    return {
        name: (pose[:3], pose[3:])
        for name, pose in zip(names, data["reference_poses"][-1])
    }


def _final_goal(task):
    """The recorded final poses, each ``recorded_relative_to`` target's body
    carried from its recorded reference onto its scored one (R8's tower)."""
    poses = _final(task)
    layout = config.level_layout(
        import_module(f"sim_exam.tasks.{task.lower()}").CONFIG, 1
    )
    for spec in layout["targets"]:
        if "recorded_relative_to" not in spec:
            continue
        recorded = [np.asarray(v) for v in poses[spec["recorded_relative_to"]]]
        scored = [np.asarray(v) for v in poses[spec["relative_to"]]]
        moved = Rotation.from_quat(scored[1]) * Rotation.from_quat(recorded[1]).inv()
        position, quaternion = poses[spec["body"]]
        poses[spec["body"]] = (
            scored[0] + moved.apply(np.subtract(position, recorded[0])),
            (moved * Rotation.from_quat(quaternion)).as_quat(),
        )
    return poses


def test_station_robot_overrides_move_arms_and_wrist_cameras():
    plain = Scene("example", 1, 0, "test", "x", level_config("example", 1))
    add_station(plain, appearance=False)
    moved = Scene("example", 1, 0, "test", "x", level_config("example", 1))
    override = {
        "urdf": "robot/piper/collision-official-v7/piper.urdf",
        "position": [-0.08, -0.27, 0.03],
        "quaternion": Rotation.from_euler("z", 2, degrees=True).as_quat().tolist(),
        "joints": [0.1, 0.4, -0.6, 0.0, 0.3, 0.0],
        "gripper_opening": 0.05,
    }
    add_station(moved, appearance=False, robots={"right": override})
    assert moved.robots[0] == plain.robots[0]
    right = moved.robots[1]
    assert right["urdf"] == override["urdf"]
    assert right["position"] == override["position"]
    assert [right["joints"][f"joint{i}"] for i in range(1, 7)] == override["joints"]
    assert right["gripper_opening"] == 0.05
    cameras = {camera["id"]: camera for camera in moved.cameras}
    expected = robot_link_poses(right)["link6"] @ np.asarray(
        cameras["right"]["mount_transform"]
    )
    np.testing.assert_allclose(
        cameras["right"]["camera_to_world"], expected, atol=1e-12
    )
    assert cameras["top"] == {camera["id"]: camera for camera in plain.cameras}["top"]
    with pytest.raises(ValueError, match="left and right"):
        add_station(
            Scene("example", 1, 0, "test", "x", {"params": {}}), robots={"middle": {}}
        )


@pytest.mark.parametrize("task", TASKS)
def test_recorded_final_state_respects_each_tasks_complete_success_contract(task):
    scene = generate_scene(task)
    evaluator = RewardEvaluator(scene)
    start = _state(scene, {})
    assert not evaluator.predicate(scene.goal["success_conditions"][0], start)
    final = _state(scene, _final_goal(task))
    for index in range(len(scene.goal["targets"])):
        position, rotation = target_errors(evaluator, final, index)
        target = scene.goal["targets"][index]
        assert position < 1e-6 or "within_m" in target
        # upright bounds the lean from the vertical, not from the recording.
        assert position <= 1 and (rotation < 1e-6 or target["rotation"] == "upright")
        assert rotation < 1
    assert not evaluator.observe(final)["SR"]
    final["time"] = 0.6
    if task == "R8":
        # A correct final tower alone provides no legal Hanoi move history.
        assert not evaluator.observe(final)["SR"]
        assert not evaluator.predicate(scene.goal["success_conditions"][0], final)
        return
    assert evaluator.observe(final)["SR"]
    assert evaluator.predicate(scene.goal["success_conditions"][0], final)


def _turned(pose, about, angle):
    """``pose`` turned by ``angle`` about the vertical axis through ``about``."""
    turn = Rotation.from_euler("z", angle)
    position = np.asarray(about) + turn.apply(np.subtract(pose[0], about))
    return position, (turn * Rotation.from_quat(pose[1])).as_quat()


def test_goals_ignore_what_the_cameras_cannot_show():
    """A block's unseen half-turn and an upright cylinder's yaw do not decide
    placement; the visible layout still does. R5's instruction names the
    scored slot as the rightmost in the top image."""
    scene = generate_scene("R1")
    evaluator = RewardEvaluator(scene)
    final = _final("R1")
    teal = final["teal_pillar"][0]
    for angle, placed in ((np.pi, True), (np.pi / 2, False)):
        poses = dict(final, orange_pillar=_turned(final["orange_pillar"], teal, angle))
        error = max(target_errors(evaluator, _state(scene, poses), 0))
        assert (error <= 1) is placed

    scene = generate_scene("R2")
    evaluator = RewardEvaluator(scene)
    final = _final("R2")
    cylinder = final["cylinder"]
    axis = np.asarray(cylinder[0]) + Rotation.from_quat(cylinder[1]).apply(
        [0, 0, 0.0152]
    )
    for angle in np.linspace(0, 2 * np.pi, 7):
        poses = dict(final, cylinder=_turned(cylinder, axis, angle))
        assert max(target_errors(evaluator, _state(scene, poses), 1)) < 0.1
    lying = dict(final, cylinder=(cylinder[0], final["arch"][1]))
    assert target_errors(evaluator, _state(scene, lying), 1)[0] > 1

    # The rack's slots are 27.3 mm apart along its y axis.
    for seed, split in product(range(6), ("train", "test")):
        scene = generate_scene("R5", seed=seed, split=split)
        assert "rightmost slot" in scene.goal["instruction"]
        camera = next(c for c in scene.cameras if c["id"] == "top")
        world_to_camera = np.linalg.inv(camera["camera_to_world"])
        rack = next(body for body in scene.bodies if body["id"] == "rack")
        target = np.asarray(scene.goal["targets"][0]["relative_position"])
        columns = []
        for offset in np.arange(9) * 0.0273:
            point = Rotation.from_quat(rack["quaternion"]).apply(
                target + [0, offset, 0]
            ) + np.asarray(rack["position"])
            optical = world_to_camera[:3, :3] @ point + world_to_camera[:3, 3]
            columns.append(float(project(camera, optical)[0, 0]))
        assert columns[0] == max(columns)

    # R5 scores the plate's lowest rim point and its lean from the vertical:
    # spinning the plate about its axis or leaning it about that point in its
    # slot keeps it placed, as long as it stands within 20 deg of upright and
    # 20 mm along its slot; the next slot or a plate lying flat does not count.
    scene = generate_scene("R5")
    evaluator = RewardEvaluator(scene)
    final = _final("R5")
    rack = Rotation.from_quat(final["rack"][1])
    position, quaternion = (np.asarray(v) for v in final["plate"])
    plate = Rotation.from_quat(quaternion)
    axis = plate.apply([0, 0, 1])
    down = rack.apply([0, 0, -1])
    down = down - axis * np.dot(down, axis)
    rim = position + 0.0217 * axis + 0.095 * down / np.linalg.norm(down)
    slot_axis = rack.apply([1, 0, 0])

    def turned(rotation, about):
        moved = about + rotation.apply(position - about)
        return dict(final, plate=(moved, (rotation * plate).as_quat()))

    def leaned(degrees):
        """The plate turned about its lowest rim point to lean ``degrees``."""
        for sign in (1, -1):
            for turn in np.radians(np.arange(0, 40, 0.5)) * sign:
                rotation = Rotation.from_rotvec(slot_axis * turn)
                up = (rotation * plate).apply([0, 0, 1])
                lean = np.degrees(np.arcsin(abs(np.dot(up, rack.apply([0, 0, 1])))))
                if lean >= degrees:
                    return turned(rotation, rim)
        raise AssertionError(degrees)

    spin = Rotation.from_rotvec(axis * 1.0)
    cases = [
        (turned(spin, position + 0.0217 * axis), True),
        (leaned(18), True),
        (leaned(24), False),
        (dict(final, plate=(position + slot_axis * 0.018, quaternion)), True),
        (dict(final, plate=(position + slot_axis * 0.022, quaternion)), False),
        (dict(final, plate=(position + rack.apply([0, 0.0273, 0]), quaternion)), False),
        (dict(final, plate=(position, final["rack"][1])), False),
    ]
    for poses, placed in cases:
        error = max(target_errors(evaluator, _state(scene, poses), 0))
        assert (error <= 1) is placed, (error, placed)


@pytest.mark.parametrize(
    "contact_body,placed",
    [("left/link6", False), ("left/link7", False), ("table", True)],
)
def test_placed_requires_no_robot_contact_even_without_a_recognized_grasp(
    contact_body, placed
):
    scene = generate_scene("R1")
    evaluator = RewardEvaluator(scene)
    state = _state(scene, _final("R1"))
    state["contacts"] = [
        {"a": contact_body, "b": "orange_pillar", "force": [0, 0, 1, 0, 0, 0]}
    ]
    assert (
        evaluator.predicate({"predicate": "real_placed", "args": {"target": 0}}, state)
        is placed
    )


def test_replay_success_waits_for_a_full_half_second_of_stability():
    scene = generate_scene("R1")
    evaluator = RewardEvaluator(scene)
    state = _state(scene, _final("R1"))
    for time in (0.0, 0.49):
        state["time"] = time
        assert not evaluator.observe(state)["SR"]
    state["time"] = 0.6
    assert evaluator.observe(state)["SR"]


@pytest.mark.parametrize("contacted_body", ["orange_pillar", "teal_pillar"])
def test_release_window_remembers_a_touch_between_scoring_ticks(contacted_body):
    scene = generate_scene("R1")
    evaluator = RewardEvaluator(scene)
    state = _state(scene, _final("R1"))
    assert not evaluator.observe(state)["SR"]
    state["time"] = 0.04
    state["contacts"] = [
        {"a": "left/link7", "b": contacted_body, "force": [0, 0, 1, 0, 0, 0]}
    ]
    assert not evaluator.observe(state)["SR"]
    state["contacts"] = []
    for time in (0.12, 0.24, 0.36, 0.52):
        state["time"] = time
        assert not evaluator.observe(state)["SR"]
    state["time"] = 0.64
    assert evaluator.observe(state)["SR"]


@pytest.mark.parametrize("contacted_body", ["orange_pillar", "teal_pillar"])
def test_replay_settling_window_excludes_robot_contact_with_target_or_support(
    contacted_body,
):
    scene = generate_scene("R1")
    evaluator = RewardEvaluator(scene)
    state = _state(scene, _final("R1"))
    state["contacts"] = [
        {"a": "left/link7", "b": contacted_body, "force": [0, 0, 1, 0, 0, 0]}
    ]
    assert not evaluator.observe(state)["SR"]
    state["contacts"] = []
    for time in (0.1, 0.5):
        state["time"] = time
        assert not evaluator.observe(state)["SR"]
    state["time"] = 0.6
    assert evaluator.observe(state)["SR"]


def test_replay_settling_checks_the_reference_body_movement():
    scene = generate_scene("R1")
    evaluator = RewardEvaluator(scene)
    state = _state(scene, _final("R1"))
    assert not evaluator.observe(state)["SR"]
    for name in ("teal_pillar", "orange_pillar", "arch", "roof"):
        state["bodies"][name]["position"][0] += 0.003
    state["time"] = 0.6
    assert not evaluator.observe(state)["SR"]


def test_commands_and_random_task_robot_pose_respect_the_source_urdf():
    for task in PACKAGED:
        scene = generate_scene(task)
        source = recording(task)
        replay = teleop(task)
        commands = replay["commands"]
        assert commands.shape[1] == 14 and np.isfinite(commands).all()
        assert len(commands) == source["command_count"]
        assert str(replay["action_mode"]) == "joint_sample"
        assert int(replay["command_hz"]) == round(1 / source["physics_dt_s"])
        np.testing.assert_allclose(
            replay["command_time_s"],
            np.arange(len(commands)) * source["physics_dt_s"],
            atol=1e-12,
            rtol=0,
        )
        assert (
            int(replay["source_control_indices"][0])
            == source["initial_state_source_index"] + 1
        )
        geometric = replay["source_position_commands"]
        velocity = replay["source_arm_velocity_targets"]
        ratio = replay["velocity_to_position_scale_s"]
        for side_index in range(2):
            arm = slice(7 * side_index, 7 * side_index + 6)
            v = slice(6 * side_index, 6 * side_index + 6)
            np.testing.assert_allclose(
                commands[:, arm],
                geometric[:, arm] + ratio[v] * velocity[:, v],
                atol=1e-12,
                rtol=0,
            )
        np.testing.assert_array_equal(commands[:, [6, 13]], geometric[:, [6, 13]])
        assert source["fk_max_error_m"] < 1e-4
        assert source["fk_max_rotation_error_rad"] < 1e-3
        for index, robot in enumerate(scene.robots):
            joints = [robot["joints"][f"joint{i}"] for i in range(1, 9)]
            imported = source["robots"][robot["id"]]
            np.testing.assert_array_equal(joints, imported["initial_joint_positions"])
            np.testing.assert_array_equal(
                [robot["joint_velocities"][f"joint{i}"] for i in range(1, 9)],
                np.zeros(8),
            )
            assert robot["gripper_opening"] == source["initial_openings_m"][index]
            assert robot["urdf"] == calibrated_urdf(task, robot["id"])
            # The recorded commands stay within the recording's own limits.
            urdf = ET.parse(asset_path(imported["urdf"])).getroot()
            for number in range(1, 7):
                joint = urdf.find(f"joint[@name='joint{number}']")
                lower, upper = imported["joint_limits"][f"joint{number}"]
                assert float(joint.find("limit").get("lower")) == pytest.approx(lower)
                assert float(joint.find("limit").get("upper")) == pytest.approx(upper)
                values = geometric[:, 7 * index + number - 1]
                assert np.all(values >= lower - 1e-9)
                assert np.all(values <= upper + 1e-9)
        openings = commands[:, [6, 13]]
        assert openings.min() >= 0 and openings.max() <= 0.1


def test_recordings_identify_actuator_inputs_separately_from_accepted_states():
    for task in PACKAGED:
        source = recording(task)
        assert source["arm_command_source"] == "captured_actuator_inputs"
        reconstructed = source["source"]["control_reconstruction"]
        assert reconstructed["physics_steps"] > 0
        assert reconstructed["source_file_sha256"]
        assert reconstructed["controls_sha256"]


@pytest.mark.sources
def test_reconstructed_inputs_identify_the_unmodified_source_controller():
    for task in ["R2", "R3", "R4", "R6", "R8"]:
        source = recording(task)
        package = source["source"]["package"]
        archive_path = sources_root() / "tasks" / "real-replay" / f"{package}.zip"
        hashes = source["source"]["control_reconstruction"]["source_file_sha256"]
        assert {
            "replay.py",
            "common.py",
            "traj_edit.py",
            "accepted_edits.json",
        } <= hashes.keys()
        with zipfile.ZipFile(archive_path) as archive:
            for filename, digest in hashes.items():
                encoded = archive.read(
                    f"{package}/tasks/{source['recording']}/{filename}"
                )
                assert hashlib.sha256(encoded).hexdigest() == digest


@pytest.mark.sources
@pytest.mark.parametrize("task", ["R5", "R7", "R9"])
def test_recorded_actuator_commands_match_the_delivery_inputs(task):
    source = recording(task)
    package = source["source"]["package"]
    archive_path = sources_root() / "tasks" / "real-replay" / f"{package}.zip"
    with zipfile.ZipFile(archive_path) as archive:
        encoded = archive.read(
            f"{package}/tasks/{source['recording']}/{source['source']['states']}"
        )
        calibration_path = "robot_reference/visual_alignment.json"
        calibration = archive.read(
            f"{package}/tasks/{source['recording']}/{calibration_path}"
        )
    assert hashlib.sha256(encoded).hexdigest() == source["source"]["states_sha256"]
    hashes = source["source"]["control_reconstruction"]["source_file_sha256"]
    assert hashlib.sha256(calibration).hexdigest() == hashes[calibration_path]
    offsets = json.loads(calibration)["joint_offsets_deg"]
    with np.load(io.BytesIO(encoded)) as states:
        replay = teleop(task)
        grid = replay["source_time_s"]
        for index, side in enumerate(("left", "right")):
            # Source common.to_model subtracts common.OFFSETS, read directly
            # from this calibration JSON. The imported joint_offsets_rad is
            # inferred from rounded MJCF geometry, not the controller's input.
            targets = states[f"{side}_arm_targets"] - np.radians(offsets[side])
            expected = np.stack(
                [
                    np.interp(grid, states["control_time"], targets[:, joint])
                    for joint in range(6)
                ],
                axis=1,
            )
            np.testing.assert_allclose(
                replay["source_position_commands"][:, 7 * index : 7 * index + 6],
                expected,
                atol=1e-12,
                rtol=0,
            )


@pytest.mark.sources
def test_recorded_jaw_commands_match_the_delivery_actuator_inputs():
    source = recording("R9")
    package = source["source"]["package"]
    archive_path = sources_root() / "tasks" / "real-replay" / f"{package}.zip"
    with zipfile.ZipFile(archive_path) as archive:
        encoded = archive.read(
            f"{package}/tasks/{source['recording']}/{source['source']['states']}"
        )
    with np.load(io.BytesIO(encoded)) as states:
        replay = teleop("R9")
        grid = replay["source_time_s"]
        for index, side in enumerate(("left", "right")):
            assert source["gripper_command_sources"][side] == "captured_actuator_inputs"
            # Delivery targets are one finger's travel; the public action is
            # the full distance between the symmetric pair of fingers.
            expected = np.clip(
                2
                * np.interp(
                    grid, states["control_time"], states[f"{side}_gripper_targets"]
                ),
                0,
                0.1,
            )
            np.testing.assert_allclose(
                replay["source_nominal_gripper_commands"][:, index],
                expected,
                atol=1e-12,
                rtol=0,
            )


@pytest.mark.sources
@pytest.mark.parametrize("task", ["R5", "R9"])
def test_source_force_controls_are_retained_as_explicit_replay_limitations(task):
    source = recording(task)
    package = source["source"]["package"]
    archive_path = sources_root() / "tasks" / "real-replay" / f"{package}.zip"
    with zipfile.ZipFile(archive_path) as archive:
        encoded = archive.read(
            f"{package}/tasks/{source['recording']}/{source['source']['states']}"
        )
    scene = generate_scene(task)
    assert (
        scene.metadata["real_replay"]["control_limitations"]
        == source["control_limitations"]
    )
    actual = {item["control"]: item for item in source["control_limitations"]}
    expected_controls = set()
    with np.load(io.BytesIO(encoded)) as states:
        replay = teleop(task)
        valid = np.abs(states["top"]).sum(axis=1) > 0
        start = states["t_top"][valid][0]
        grid = replay["source_time_s"]
        for index, side in enumerate(("left", "right")):
            for suffix, default, recorded in (
                ("force_request", 0.0, "source_gripper_force_request_N"),
                ("close_limit_N", 15.0, "source_gripper_close_limit_N"),
            ):
                control = f"{side}_gripper_{suffix}"
                if control not in states:
                    continue
                values = states[control]
                np.testing.assert_allclose(
                    replay[recorded][:, index],
                    np.interp(grid, states["control_time"], values),
                    atol=1e-12,
                    rtol=0,
                )
                changed = np.flatnonzero(np.abs(values - default) > 1e-8)
                if not len(changed):
                    continue
                expected_controls.add(control)
                limitation = actual[control]
                np.testing.assert_array_equal(
                    limitation["source_range_N"], [values.min(), values.max()]
                )
                np.testing.assert_array_equal(
                    limitation["source_interval_s"],
                    states["control_time"][[changed[0], changed[-1]]] - start,
                )
                assert limitation["reason"]
    assert actual.keys() == expected_controls


def test_recording_keeps_its_robot_collision_parts_and_source_digests():
    for task in TASKS:
        scene = generate_scene(task)
        source = recording(task)
        assert scene.robots[0]["urdf"] != scene.robots[1]["urdf"]
        if task == "R1":
            digests = [
                source["source"]["recording"]["sha256"],
                source["source"]["extraction"]["episode_npz_sha256"],
                source["source"]["recipe_sha256"],
            ]
        else:
            digests = [
                source["source"][field]
                for field in (
                    "scene_sha256",
                    "states_sha256",
                    "gripper_can_sha256",
                    "state_samples_sha256",
                )
            ]
        for value in digests:
            assert re.fullmatch("[0-9a-f]{64}", value)
        for robot in scene.robots:
            path = asset_path(robot["urdf"])
            assert (
                scene.asset_files[robot["urdf"]]
                == hashlib.sha256(path.read_bytes()).hexdigest()
            )
            root = ET.parse(path).getroot()
            materials = source["robots"][robot["id"]]["collision_materials"]
            for link in root.findall("link"):
                name = link.get("name")
                collisions = link.findall("collision")
                assert len(collisions) == len(materials[name])
                assert [part.get("name") for part in collisions] == [
                    material["name"] for material in materials[name]
                ]
            # A whole-finger hull fills the recess beside the gripping face and
            # touches the nearby cup lid before the decomposed source geometry.
            for name in ("link7", "link8"):
                assert len(root.find(f"link[@name='{name}']").findall("collision")) > 1
            # The finite pads add no thickness beyond the measured opening, and
            # the shared gripper skill reads that from the robot.
            assert robot["finger_pad_total_thickness_m"] == sum(
                face["additional_outward_thickness_m"]
                for face in robot["finger_pad_contact_faces"].values()
            )
            assert robot.get("finger_pad_contact_faces") == source["robots"][
                robot["id"]
            ].get("finger_pad_contact_faces")
            assert robot.get("pad_contact_model") == source["robots"][robot["id"]].get(
                "pad_contact_model"
            )
            for name in ("link6", "link7", "link8"):
                source_parts = source["robots"][robot["id"]]["visual_overrides"][name][
                    "parts"
                ]
                assert (
                    robot["visual_overrides"][name]["parts"][: len(source_parts)]
                    == source_parts
                )


def test_recorded_hand_visuals_keep_renderable_materials_in_link_frames():
    scene = generate_scene("R7")
    labels = [
        f"{robot['id']}/{link.get('name')}"
        for robot in scene.robots
        for link in ET.parse(asset_path(robot["urdf"])).getroot().findall("link")
    ]
    imported = recording("R7")["robots"]
    found = set()
    for _, parent, mesh in robot_visuals(scene, labels):
        side, link = parent.split("/")
        if link not in {"link6", "link7", "link8"}:
            continue
        source = imported[side]["visual_overrides"][link]["parts"][0]
        if mesh.metadata["visual_source"]["path"] != source["path"]:
            continue
        found.add((side, link))
        assert mesh.visual.kind == "texture"
        assert mesh.visual.material is not None
        authored = trimesh.load(asset_path(source["path"]), force="mesh")
        np.testing.assert_allclose(mesh.bounds, authored.bounds, atol=1e-12)
    assert found == {
        (side, link)
        for side in ("left", "right")
        for link in ("link6", "link7", "link8")
    }


def test_recording_preserves_source_servos_and_one_motor_per_gripper():
    for task in TASKS:
        scene = generate_scene(task)
        for robot in scene.robots:
            source = recording(task)["robots"][robot["id"]]
            assert robot["joint_actuation"] == source["joint_actuation"]
            for number, torque in enumerate((32, 32, 32, 13, 13, 13), 1):
                servo = robot["joint_actuation"][f"joint{number}"]
                assert servo["kp"] == (3000 if number <= 3 else 1500)
                assert servo["kd"] == (40 if number <= 3 else 18)
                assert servo["effort_limit"] == torque
            assert robot["joint_actuation"]["joint7"] == {
                "kp": 2000,
                "kd": 0,
                "effort_limit": 15,
            }
            assert robot["joint_actuation"]["joint8"]["kp"] == 0
            assert robot["joint_actuation"]["joint8"]["kd"] == 0
            root = ET.parse(asset_path(robot["urdf"])).getroot()
            mimic = root.find("joint[@name='joint8']/mimic")
            assert mimic.get("joint") == "joint7"
            assert float(mimic.get("multiplier")) == -1
            assert float(mimic.get("offset")) == 0
            assert robot["gravity_compensation"] == source["gravity_compensation"]
            assert set(robot["gravity_compensation"]) == {
                link.get("name") for link in root.findall("link")
            }
            assert set(robot["gravity_compensation"].values()) == {1.0}


def test_source_drives_and_gripper_mimic_survive_public_model_building():
    from sim_exam.core.physics import build_model, station_label

    source = generate_scene("R7")
    scene = Scene("example", 1, 0, "test", "source robot", {"params": {}})
    scene.robots = copy.deepcopy(source.robots)
    model, _ = build_model(scene, "cpu", solver="rigid")
    indices = {station_label(label): i for i, label in enumerate(model.joint_label)}
    dofs = model.joint_qd_start.numpy()
    kp, kd = model.joint_target_ke.numpy(), model.joint_target_kd.numpy()
    effort = model.joint_effort_limit.numpy()
    for robot in scene.robots:
        for joint, servo in robot["joint_actuation"].items():
            dof = dofs[indices[f"{robot['id']}/{joint}"]]
            assert kp[dof] == servo["kp"]
            assert kd[dof] == servo["kd"]
            assert effort[dof] == servo["effort_limit"]
    followers = model.constraint_mimic_joint0.numpy()
    leaders = model.constraint_mimic_joint1.numpy()
    assert len(followers) == 2
    for follower, leader in zip(followers, leaders):
        assert station_label(model.joint_label[follower]).endswith("/joint8")
        assert station_label(model.joint_label[leader]).endswith("/joint7")
    np.testing.assert_array_equal(model.constraint_mimic_coef0.numpy(), [0, 0])
    np.testing.assert_array_equal(model.constraint_mimic_coef1.numpy(), [-1, -1])
    np.testing.assert_array_equal(model.rigid.gravcomp.numpy(), 1)


def test_source_gripper_mimic_keeps_both_coordinates_in_the_controller():
    from sim_exam.core.control import ArmIK, control_defaults

    config = control_defaults()
    for robot in generate_scene("R7").robots:
        arm = ArmIK(robot, config, device="cpu")
        try:
            assert len(arm.coords) == 8
            assert len(arm.model.constraint_mimic_joint0.numpy()) == 1
            joints = [robot["joints"][f"joint{i}"] for i in range(1, 7)]
            opening = robot["gripper_opening"]
            actual, _ = arm.pose(np.r_[joints, opening / 2, -opening / 2])
            flange = robot_link_poses(robot)["link6"]
            expected = flange[:3, 3] + flange[:3, :3] @ config["tcp_offset_m"]
            np.testing.assert_allclose(actual, expected, atol=1e-6)
        finally:
            arm.close()


def test_rig_comes_from_the_real_calibration_on_one_table_surface():
    for task in TASKS:
        scene = generate_scene(task)
        source = recording(task)
        rig = rig_calibration()
        tabletop = source["tabletop_z_m"]
        assert "tabletop" not in {body["id"] for body in scene.bodies}
        table = next(body for body in scene.bodies if body["id"] == "table")
        assert table["static"]
        assert len(scene.assets["table"]["collision"]) == 1
        assert table["position"][2] + scene.assets["table"]["size"][
            2
        ] / 2 == pytest.approx(tabletop, abs=1e-12)
        half = np.asarray(scene.assets["table"]["size"][:2]) / 2
        np.testing.assert_allclose(
            [table["position"][0] + half[0], table["position"][1] - half[1]],
            [rig["table"]["x_m"][1], rig["table"]["y_m"][0]],
            atol=1e-12,
        )
        assert scene.config["control"]["tcp_offset_m"] == rig["tcp_offset_m"]
        robots = {robot["id"]: robot for robot in scene.robots}
        for side, robot in robots.items():
            base = rig["bases"][side]
            # Level on the tabletop at the calibrated x, y and yaw.
            np.testing.assert_allclose(
                robot["position"], [*base["position_m"][:2], tabletop], atol=1e-12
            )
            rotation = Rotation.from_quat(robot["quaternion"])
            np.testing.assert_allclose(rotation.apply([0, 0, 1]), [0, 0, 1], atol=1e-12)
            assert rotation.as_euler("xyz")[2] == pytest.approx(
                base["yaw_rad"], abs=1e-9
            )
            assert robot["urdf"] == calibrated_urdf(task, side)
        for camera in scene.cameras:
            identity = camera["id"]
            spec = rig["cameras"][identity]
            assert (
                camera["serial"]
                == spec["serial"]
                == source["cameras"][identity]["serial"]
            )
            assert (camera["width"], camera["height"]) == (1920, 1080)
            assert camera["intrinsics"] == spec["intrinsics"]
            assert camera["distortion"] == spec["distortion"]
            assert camera["response"] == station_layout()["camera_response"][identity]
            if camera["mount_body"]:
                assert camera["mount_transform"] == spec["flange_from_camera"]
                expected = robot_link_poses(robots[identity])["link6"] @ np.asarray(
                    spec["flange_from_camera"]
                )
            else:
                expected = np.asarray(spec["station_from_camera"])
                expected[2, 3] += tabletop
            np.testing.assert_allclose(camera["camera_to_world"], expected, atol=1e-12)


def test_calibrated_arms_change_only_the_chain_and_the_finger_joints():
    for task in TASKS:
        kinematics = rig_calibration()["kinematics"]
        scene = generate_scene(task)
        for robot in scene.robots:
            side = robot["id"]
            calibrated = ET.parse(asset_path(calibrated_urdf(task, side))).getroot()
            source = ET.parse(
                asset_path(f"{Path(calibrated_urdf(task, side)).parent}/{side}.urdf")
            ).getroot()
            joints = {j.get("name"): j for j in calibrated.findall("joint")}
            for name, spec in kinematics["joints"].items():
                origin = joints[name].find("origin")
                np.testing.assert_allclose(
                    np.fromstring(origin.get("xyz"), sep=" "), spec["xyz"], atol=0
                )
                np.testing.assert_allclose(
                    np.fromstring(origin.get("rpy"), sep=" "), spec["rpy"], atol=0
                )
                assert robot["joint_limits"][name] == spec["limit"]
            for name in ("joint7", "joint8"):
                np.testing.assert_allclose(
                    np.fromstring(joints[name].find("origin").get("xyz"), sep=" "),
                    [0, 0, kinematics["finger_joint_z_m"]],
                    atol=0,
                )
            # Links, meshes and collision parts are the finite-pad source's.
            structure = []
            for element in (calibrated, source):
                for joint in element.findall("joint"):
                    joint.find("origin").attrib.clear()
                    if joint.find("limit") is not None:
                        for key in ("lower", "upper"):
                            joint.find("limit").attrib.pop(key)
                structure.append([(e.tag, e.attrib) for e in element.iter()])
            assert structure[0] == structure[1]


@pytest.mark.parametrize("task", ["R1", "R5"])
def test_wrist_housing_follows_the_calibrated_optical_centre(task):
    """Housing transform times the station mount closes on the scene camera."""
    from sim_exam.paths import camera_calibration_path

    scene = generate_scene(task)
    station = json.loads(camera_calibration_path().read_text())["cameras"]
    cameras = {camera["id"]: camera for camera in scene.cameras}
    for robot in scene.robots:
        side = robot["id"]
        hardware = [
            part
            for part in robot["visual_overrides"]["link6"]["parts"]
            if f"{side}_wrist_" in part["path"] or f"{side}-wrist-" in part["path"]
        ]
        assert len(hardware) == 3
        for part in hardware:
            np.testing.assert_allclose(
                np.asarray(part["transform"])
                @ np.asarray(station[f"{side}_wrist"]["flange_from_camera"]),
                cameras[side]["mount_transform"],
                atol=1e-12,
            )


def test_v100_fingers_draw_the_sponge_without_simulating_it():
    for task in TASKS:
        scene = generate_scene(task)
        pads = json.loads(asset_path(FOAM_PADS).read_text())
        for robot in scene.robots:
            # Only the wrist camera hardware adds colliders; the pads do not.
            assert set(robot["collision_additions"]) == {"link6"}
            for link in ("link7", "link8"):
                *finger, pad = robot["visual_overrides"][link]["parts"]
                assert pad == pads["links"][link]["visual"]
                assert {part["sha256"] for part in finger} <= set(
                    pads["fits_part_sha256"]
                )
        assert (
            scene.metadata["station_appearance"]["finger_pads"]["manifest"] == FOAM_PADS
        )
        assert FOAM_PADS in scene.asset_files
        assert pads["links"]["link7"]["visual"]["path"] in scene.asset_files


@pytest.mark.gpu
def test_snapshot_closed_gripper_uses_the_recorded_100_mm_stroke():
    from sim_exam.core.physics import PhysicsEnvironment

    scene = generate_scene("R1")
    left, right = scene.robots
    left.update(gripper_opening=0.08, gripper_command_opening=0.07)
    left["joints"].update(joint7=0.04, joint8=-0.04)
    right.update(gripper_opening=0.0996, gripper_command_opening=0.0996)
    right["joints"].update(joint7=0.0498, joint8=-0.0498)
    with PhysicsEnvironment(scene, device="cuda:0") as env:
        state = env.snapshot()
    assert state["grippers"]["left"]["opening"] == pytest.approx(0.08)
    assert state["grippers"]["left"]["closed"]
    assert not state["grippers"]["right"]["closed"]


def test_tilt_ignores_yaw_but_not_a_flip():
    scene = generate_scene("R3")
    evaluator = RewardEvaluator(scene)
    final = _final("R3")
    index = next(
        i for i, t in enumerate(scene.goal["targets"]) if t["body"] == "triangle"
    )
    position, quaternion = final["triangle"]
    for turn, placed in [("z", True), ("x", False)]:
        # Turn the triangle about its reference body's vertical axis, or flip it.
        reference = Rotation.from_quat(final["arch"][1])
        rotation = reference * Rotation.from_euler(turn, 90, degrees=True)
        rotation = rotation * reference.inv() * Rotation.from_quat(quaternion)
        state = _state(scene, {**final, "triangle": (position, rotation.as_quat())})
        assert (
            evaluator.predicate(
                {"predicate": "real_placed", "args": {"target": index}}, state
            )
            is placed
        )


def test_container_targets_accept_any_spot_inside():
    scene = generate_scene("R6")
    evaluator = RewardEvaluator(scene)
    final = _final("R6")
    index = next(i for i, t in enumerate(scene.goal["targets"]) if t["body"] == "teal")
    basket_position, basket_quaternion = final["basket"]
    basket = Rotation.from_quat(basket_quaternion)
    for offset, inside in [([0.08, -0.05, 0.01], True), ([0.16, 0.0, 0.01], False)]:
        position = basket_position + basket.apply(offset)
        state = _state(scene, {**final, "teal": (position, [0, 0, 0, 1])})
        assert (
            evaluator.predicate(
                {"predicate": "real_placed", "args": {"target": index}}, state
            )
            is inside
        )


def test_random_initialization_is_independent_valid_and_reproducible():
    for task in TASKS:
        from sim_exam.core.assets import geometry_mesh
        from sim_exam.tasks import config

        definition = config.load(
            Path(__file__).parents[2] / "sim_exam/tasks" / task.lower() / "__init__.py"
        )
        settings = config.level_layout(definition, 1)["initialization"]
        scene = generate_scene(task, 1, seed=3)
        repeat = generate_scene(task, 1, seed=3)
        other = generate_scene(task, 1, seed=4)
        assert scene.bodies == repeat.bodies
        assert scene.goals == repeat.goals
        assert scene.bodies != other.bodies
        assert scene.robots == other.robots
        assert scene.cameras == other.cameras
        assert scene.assets == other.assets
        source = {item["id"]: item for item in recording(task)["objects"]}
        bodies = {body["id"]: body for body in scene.bodies}
        sampled = scene.config["randomization"]["initial_objects"]
        assert {choice["body"] for choice in sampled} == set(source)
        units = {name: name for name in source}
        for group in settings.get("groups", []):
            for name in (group["anchor"], *group["members"]):
                units[name] = group["anchor"]
        anchors = [
            choice for choice in sampled if units[choice["body"]] == choice["body"]
        ]
        assert len({tuple(c["position_m"][:2]) for c in anchors}) == len(anchors)
        assert len({c["yaw_rad"] for c in anchors}) == len(anchors)
        for choice in sampled:
            entry = settings.get("bodies", {}).get(choice["body"], {})
            if "centre_xy_m" in entry:
                low, high = np.asarray(entry["centre_xy_m"])
                assert np.all(low <= choice["position_m"][:2])
                assert np.all(choice["position_m"][:2] <= high)
            low, high = np.radians(entry.get("yaw_deg", settings["yaw_deg"]))
            assert low <= choice["yaw_rad"] <= high
        polygons = []
        lowest_by_unit = {}
        workspace = np.asarray(settings["workspace_xy_m"])
        camera = next(camera for camera in scene.cameras if camera["id"] == "top")
        camera_pose = np.asarray(camera["camera_to_world"])
        for choice in sampled:
            name = choice["body"]
            body = bodies[name]
            assert -np.pi <= choice["yaw_rad"] <= np.pi
            rotation = Rotation.from_quat(body["quaternion"])
            corners = np.array(list(product(*np.array(source[name]["bounds"]).T)))
            vertices = rotation.apply(corners) + body["position"]
            assert np.all(vertices[:, :2] >= workspace[0])
            assert np.all(vertices[:, :2] <= workspace[1])
            optical = (vertices - camera_pose[:3, 3]) @ camera_pose[:3, :3]
            assert np.all(optical[:, 2] > 0)
            pixels = project(camera, optical)
            assert np.all(pixels >= settings["camera_margin_px"])
            assert np.all(
                pixels
                <= np.array([camera["width"], camera["height"]])
                - settings["camera_margin_px"]
            )
            assert (
                min(
                    np.linalg.norm(
                        np.asarray(robot["position"][:2]) - body["position"][:2]
                    )
                    for robot in scene.robots
                )
                <= settings["arm_workspace_radius_m"]
            )
            polygons.append((name, ConvexHull(vertices[:, :2]).equations))
            mesh = np.concatenate(
                [geometry_mesh(part).vertices for part in source[name]["collision"]]
            )
            mesh = rotation.apply(mesh) + body["position"]
            # Render tessellation bounds enclose the analytic support above the
            # tabletop; these imported stable faces should start within 0.2 mm.
            floor = recording(task)["tabletop_z_m"]
            assert floor <= mesh[:, 2].min()
            unit = units[name]
            lowest_by_unit[unit] = min(
                lowest_by_unit.get(unit, np.inf), float(mesh[:, 2].min())
            )
            assert body["linear_velocity"] == [0.0, 0.0, 0.0]
            assert body["angular_velocity"] == [0.0, 0.0, 0.0]
        assert all(height <= floor + 0.0002 for height in lowest_by_unit.values())
        # Source support contacts remain internal to an assembly. Every member's
        # footprint must still clear all independently sampled units.
        for i, (first_name, first) in enumerate(polygons):
            for second_name, second in polygons[i + 1 :]:
                if units[first_name] == units[second_name]:
                    continue
                equations = np.concatenate((first, second))
                result = linprog(
                    np.zeros(2),
                    A_ub=equations[:, :2],
                    b_ub=-equations[:, 2] + settings["minimum_gap_m"] / 2,
                    bounds=[(None, None)] * 2,
                    method="highs",
                )
                assert result.status == 2
        intended = {
            t["body"]: (t["position"], t["quaternion"]) for t in scene.goal["targets"]
        }
        state = _state(scene, intended)
        evaluator = RewardEvaluator(scene)
        for index, target in enumerate(scene.goal["targets"]):
            position_error, rotation_error = target_errors(evaluator, state, index)
            # A scoring-only box centre is off the recorded target spot.
            assert position_error < 1e-6 or (
                "region_center_m" in target and position_error <= 1
            )
            # An upright target scores the lean itself, which the recorded pose has.
            assert rotation_error < 1e-6 or (
                target.get("rotation") == "upright" and rotation_error <= 1
            )
