"""Source captures refuse changed inputs and corrupt actuator data."""

import hashlib
import json
import runpy

import numpy as np
import pytest

from sim_exam.paths import REPO_ROOT


def test_initial_state_uses_body_origin_pose_and_world_com_velocity():
    import mujoco

    joints = "".join(
        f'<body><joint name="{side}_joint{j}"/>'
        '<geom type="sphere" size="0.01" mass="1"/></body>'
        for side in ("left", "right")
        for j in range(1, 9)
    )
    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody>"
        + joints
        + '<body name="object" pos="1 2 3" quat="1 0 0 1">'
        '<freejoint/><inertial pos="0.1 0.2 0.3" mass="1" '
        'diaginertia="0.1 0.1 0.1"/></body></worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    data.qpos[:16] = np.linspace(-0.1, 0.2, 16)
    data.qvel[:16] = np.linspace(-0.3, 0.4, 16)
    origin_speed = np.array([0.2, -0.1, 0.4])
    local_angular = np.array([0.3, 0.5, -0.2])
    data.qvel[-6:] = np.r_[origin_speed, local_angular]
    # A source mj_step can leave the derived cache at its pre-integration pose.
    data.xpos[:] = -123
    before = [x.copy() for x in (data.qpos, data.qvel, data.xpos, data.xquat)]
    capture = runpy.run_path(REPO_ROOT / "scripts/assets/capture_real_replay.py")
    initial = capture["initial_state"](mujoco, model, data)
    np.testing.assert_array_equal(
        initial["initial_robot_joint_positions"], before[0][:16].reshape(2, 8)
    )
    np.testing.assert_array_equal(
        initial["initial_robot_joint_velocities"], before[1][:16].reshape(2, 8)
    )
    assert initial["initial_body_names"].tolist() == ["object"]
    np.testing.assert_allclose(
        initial["initial_body_poses"][0], [1, 2, 3, 0, 0, 2**-0.5, 2**-0.5]
    )
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    expected_speed = origin_speed + rotation @ np.cross(local_angular, [0.1, 0.2, 0.3])
    np.testing.assert_allclose(
        initial["initial_body_velocities"][0],
        np.r_[expected_speed, rotation @ local_angular],
    )
    for original, current in zip(
        before, (data.qpos, data.qvel, data.xpos, data.xquat), strict=True
    ):
        np.testing.assert_array_equal(original, current)


def capture_fixture(tmp_path):
    source = tmp_path / "delivery" / "tasks" / "recording"
    source.mkdir(parents=True)
    catalog = source.parent.parent / "tasks.json"
    catalog.write_text('{"recording": {}}\n')
    script = source / "replay.py"
    script.write_text("# Frozen delivery controller\n")
    root = tmp_path / "capture"
    capture = root / source.name
    capture.mkdir(parents=True)
    controls = capture / "controls.npz"
    data = {
        "time": np.array([1000.0, 1000.001, 1000.002]),
        "physics_dt_s": np.array(0.001),
        "initial_source_index": np.array(0),
        "source_start_index": np.array(1),
        "reference_source_indices_top": np.array([0, 2, -1]),
        "initial_qpos": np.zeros(16),
        "initial_qvel": np.zeros(16),
        "initial_robot_joint_positions": np.zeros((2, 8)),
        "initial_robot_joint_velocities": np.zeros((2, 8)),
        "initial_body_names": np.array(["object"]),
        "initial_body_poses": np.array([[0, 0, 0, 0, 0, 0, 1]]),
        "initial_body_velocities": np.zeros((1, 6)),
        "actual_ctrl": np.zeros((3, 26)),
        "actual_qfrc_applied": np.zeros((3, 16)),
    }
    for side in ("left", "right"):
        data[f"{side}_arm_targets"] = np.zeros((3, 6))
        data[f"{side}_arm_velocity_targets"] = np.zeros((3, 6))
        data[f"{side}_gripper_targets"] = np.full(3, 0.04)
        data[f"{side}_nominal_gripper_targets"] = np.full(3, 0.04)
        data[f"{side}_gripper_force_request"] = np.zeros(3)
        data[f"{side}_gripper_close_limit"] = np.full(3, 15.0)
        data[f"{side}_gripper_applied_force"] = np.zeros(3)
    np.savez_compressed(controls, **data)
    manifest = {
        "schema": "sim_exam.real_replay_capture.v1",
        "controls_sha256": hashlib.sha256(controls.read_bytes()).hexdigest(),
        "source_file_sha256": {
            "replay.py": hashlib.sha256(script.read_bytes()).hexdigest()
        },
        "capture_complete": True,
        "source_catalog_sha256": hashlib.sha256(catalog.read_bytes()).hexdigest(),
        "physics_steps": 3,
        "control_physics_steps": 3,
        "verified_reference_frames": 2,
        "source_unchanged": True,
        "object_resynchronization": False,
        "warnings": {},
        "status": "exact_available_reference_with_missing_frames",
    }
    (capture / "manifest.json").write_text(json.dumps(manifest))
    loader = runpy.run_path(REPO_ROOT / "scripts/assets/real_replay_commands.py")[
        "load_source_commands"
    ]
    return loader, source, root, controls


def test_capture_is_read_without_reconstructing_or_integrating_the_source(tmp_path):
    loader, source, root, _ = capture_fixture(tmp_path)
    result = loader(source, root)
    np.testing.assert_array_equal(result["left_arm_velocity_targets"], np.zeros((3, 6)))
    assert result["provenance"]["source_file_sha256"]


@pytest.mark.parametrize("changed", ["source", "controls"])
def test_capture_rejects_inputs_that_no_longer_match_its_provenance(tmp_path, changed):
    loader, source, root, controls = capture_fixture(tmp_path)
    target = source / "replay.py" if changed == "source" else controls
    target.write_bytes(target.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="changed|digest differs"):
        loader(source, root)


@pytest.mark.parametrize(
    "key,value",
    [
        ("time", np.array([1000.0, 1000.001, 1000.003])),
        ("source_start_index", np.array(0)),
        ("reference_source_indices_top", np.array([0, 3])),
        ("reference_source_indices_top", np.array([0, -1, 2])),
        ("initial_robot_joint_velocities", np.zeros((2, 6))),
        ("initial_body_velocities", np.full((1, 6), np.nan)),
    ],
)
def test_capture_rejects_incomplete_physics_clock_or_dynamic_initial_state(
    tmp_path, key, value
):
    loader, source, root, controls = capture_fixture(tmp_path)
    with np.load(controls) as packed:
        data = {name: packed[name] for name in packed.files}
    data[key] = value
    np.savez_compressed(controls, **data)
    manifest_path = controls.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["controls_sha256"] = hashlib.sha256(controls.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="tick|indices|initial_robot|initial_body"):
        loader(source, root)
