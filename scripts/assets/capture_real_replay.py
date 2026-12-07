"""Execute one delivered controller and capture its actual physics inputs.

Run each recording in a separate process (e.g. one cluster job each), with
original MuJoCo 3.15:

    python scripts/assets/capture_real_replay.py PACKAGE \
        --recording simple --output CAPTURES/simple --engine-packages PACKAGES

This is the physics stage of asset generation, not a scored RoboShadow rollout.
The import stage reads controls.npz without executing the delivered controller.
Source files are read-only. In particular, no resynchronization of object poses
is accepted. Live source controllers are executed, and their actual actuator
inputs are captured before each physics step rather than reconstructed later.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

SCHEMA = "sim_exam.real_replay_capture.v1"
SOURCE_ENGINE = "3.15.0"
SIDES = ("left", "right")
VIEWS = ("top", "left", "right", "orbbec")


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_digest(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(
        str(value.shape).encode() + str(value.dtype).encode() + value.tobytes()
    ).hexdigest()


def replay_arguments(replay_class, edits):
    """Use each delivered constructor's keyword names, never positional guesses."""
    if any(
        edits.get(key) for key in ("resync", "resync_events", "object_pose_updates")
    ):
        raise ValueError("Object-pose resynchronization is not permitted")
    values = {
        "resync": None,
        "edits": edits.get("edits", []),
        "joint_edits": edits.get("joint_offsets", []),
        "base_edits": edits.get("base_corrections", []),
        "gripper_force": edits.get("gripper_force_control"),
        "gripper_timing": edits.get("gripper_timing"),
        "gripper_force_caps": edits.get("gripper_force_caps", []),
    }
    parameters = inspect.signature(replay_class).parameters
    return {key: value for key, value in values.items() if key in parameters}


def run_controller(replay, edits, begin, end, on_step, output):
    """Dispatch the delivered live controller exactly as its accepted program."""
    if edits.get("interaction_control"):
        module = importlib.import_module("interaction_control")
        module.run_controlled(
            replay,
            begin,
            end,
            edits["interaction_control"],
            on_step,
            output / "source-controller-log.json",
        )
        return
    controller_spec = None
    if edits.get("plate_placement"):
        controller_spec = (
            "plate_placement",
            "late_plate_control",
            "LatePlatePlacement",
        )
    elif edits.get("cap_contact_placement"):
        controller_spec = ("cap_contact_placement", "cap_placement", "CapPlacement")
    if controller_spec is None:
        replay.run(begin, end, on_step)
        return
    key, module_name, class_name = controller_spec
    config = edits[key]
    start, stop = replay.index(config["start_s"]), replay.index(config["end_s"])
    if not begin <= start < stop <= end:
        raise ValueError("Source live-controller interval leaves the replay grid")
    replay.run(begin, start, on_step)
    controller = getattr(importlib.import_module(module_name), class_name)(
        replay, config
    )
    for index in range(start, stop, 20):
        controller.step(index, min(index + 20, stop), on_step)
    replay.run(stop, end, on_step)
    (output / "source-controller-log.json").write_text(
        json.dumps(controller.rows, indent=2) + "\n"
    )


def initial_state(mujoco, model, data):
    """Post-integration initial state, with body-origin poses and world COM speed.

    mj_step leaves derived kinematics at its pre-integration configuration.
    Recompute them only in a scratch data object; never forward the live state.
    """
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    scratch.qvel[:] = data.qvel
    mujoco.mj_forward(model, scratch)
    joints = np.array(
        [[model.joint(f"{side}_joint{j}").id for j in range(1, 9)] for side in SIDES]
    )
    bodies = [
        int(model.jnt_bodyid[j])
        for j in range(model.njnt)
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
    ]
    poses, velocities = [], []
    for body in bodies:
        poses.append(np.r_[scratch.xpos[body], scratch.xquat[body][[1, 2, 3, 0]]])
        jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mujoco.mj_jacBodyCom(model, scratch, jacp, jacr, body)
        velocities.append(np.r_[jacp @ scratch.qvel, jacr @ scratch.qvel])
    flag = mujoco.mjtState.mjSTATE_INTEGRATION
    integration = np.zeros(mujoco.mj_stateSize(model, flag))
    mujoco.mj_getState(model, data, integration, flag)
    return {
        "initial_qpos": data.qpos.copy(),
        "initial_qvel": data.qvel.copy(),
        "initial_robot_joint_positions": data.qpos[model.jnt_qposadr[joints]].copy(),
        "initial_robot_joint_velocities": data.qvel[model.jnt_dofadr[joints]].copy(),
        "initial_body_names": np.array([model.body(body).name for body in bodies]),
        "initial_body_poses": np.asarray(poses).reshape((-1, 7)),
        "initial_body_velocities": np.asarray(velocities).reshape((-1, 6)),
        "initial_integration_state": integration,
        "integration_state_spec": np.array(int(flag)),
    }


def camera_comparison(actual, expected, source_indices):
    """Report missing reference rows explicitly instead of calling them matches."""
    available = np.any(expected != 0, axis=1)
    missing = np.flatnonzero(~available)
    if len(missing) and np.any(available[missing[0] :]):
        raise ValueError("An all-zero source camera row occurs before valid rows")
    if not np.isfinite(expected).all():
        raise ValueError("Source camera states contain non-finite values")
    covered = source_indices >= 0
    compared = available & covered
    same = np.all(actual[compared] == expected[compared], axis=1)
    return {
        "reference_frames": len(expected),
        "captured_frames": int(covered.sum()),
        "verified_reference_frames": int(same.sum()),
        "mismatched_reference_indices": np.flatnonzero(compared)[~same].tolist(),
        "reference_unavailable_indices": missing.tolist(),
        "uncaptured_indices": np.flatnonzero(~covered).tolist(),
        "reference_complete": not len(missing),
        "all_available_reference_frames_exact": bool(
            compared.sum() > 0 and same.all() and np.all(covered[available])
        ),
        "max_absolute_difference": float(
            np.max(np.abs(actual[compared] - expected[compared]))
        )
        if compared.any()
        else None,
    }


def capture(package, recording, output):
    """Execute one complete source grid; output must not already exist."""
    import mujoco

    if mujoco.__version__ != SOURCE_ENGINE:
        raise RuntimeError(
            f"Capture requires original MuJoCo {SOURCE_ENGINE}; got {mujoco.__version__}"
        )
    package, output = Path(package).resolve(), Path(output).resolve()
    if output.is_relative_to(package):
        raise ValueError("Capture output must be outside the read-only source package")
    catalog = json.loads((package / "tasks.json").read_text())
    if recording not in catalog:
        raise ValueError(f"Unknown delivered recording: {recording}")
    folder = package / "tasks" / recording
    if "replay" in sys.modules or "common" in sys.modules:
        raise RuntimeError("Capture each recording in a fresh Python process")
    output.mkdir(parents=True, exist_ok=False)
    wall = time.monotonic()
    script_hash = file_digest(__file__)
    sys.dont_write_bytecode = True
    for key in (
        "SIMPLE_VISUAL_ALIGNMENT_FILE",
        "CUPS_VISUAL_ALIGNMENT_FILE",
        "SIMPLE_VISUAL_ALIGNMENT",
        "CUPS_VISUAL_ALIGNMENT",
    ):
        os.environ.pop(key, None)
    source_hashes = {
        str(path.relative_to(folder)): file_digest(path)
        for path in sorted(folder.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    }
    sys.path.insert(0, str(folder))
    source = importlib.import_module("replay")
    edits = json.loads((folder / "accepted_edits.json").read_text())
    replay = source.Replay(
        catalog[recording]["scene_tag"], **replay_arguments(source.Replay, edits)
    )
    if getattr(replay, "events", []):
        raise ValueError("Source Replay contains object-pose resynchronization events")
    model, data = replay.m, replay.d
    with np.load(folder / catalog[recording]["states"], allow_pickle=False) as saved:
        reference = {view: saved[view].copy() for view in VIEWS}
        camera_times = {view: saved[f"t_{view}"].copy() for view in VIEWS}
    grid = np.asarray(replay.grid).copy()
    if grid.ndim != 1 or not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0):
        raise ValueError("Source control grid must be finite and strictly increasing")
    count = len(grid)
    ctrl = np.empty((count, model.nu))
    qfrc = np.empty((count, model.nv))
    nominal_jaws = np.empty((count, 2))
    requested_forces = np.empty((count, 2))
    closing_limits = np.empty((count, 2))
    seen = np.zeros(count, dtype=bool)
    stepped = np.zeros(count, dtype=bool)
    actual = {view: np.zeros_like(reference[view]) for view in VIEWS}
    indices = {
        view: np.full(len(reference[view]), -1, dtype=np.int64) for view in VIEWS
    }
    cursor = dict.fromkeys(VIEWS, 0)
    initial = {}
    begin_time = float(data.time)
    begin = replay.start()
    if begin != 0:
        raise ValueError(
            "Capture requires the complete source grid starting at index zero"
        )
    settled_physics_steps = round((float(data.time) - begin_time) / replay.dt)
    apply = replay.apply

    def record_inputs(index):
        if not 0 <= index < count or seen[index]:
            raise ValueError("Source controller repeated or left its absolute grid")
        apply(index)
        ctrl[index] = data.ctrl
        qfrc[index] = data.qfrc_applied
        for k in range(2):
            nominal_jaws[index, k] = 2 * replay.g_ref[k][index]
            requests = getattr(replay, "g_force_ref", {})
            limits = getattr(replay, "gripper_close_limit_N", {})
            requested_forces[index, k] = requests[k][index] if k in requests else 0.0
            closing_limits[index, k] = (
                limits[k][index]
                if k in limits
                else -model.actuator_forcerange[replay.grip_ids[k], 0]
            )
        seen[index] = True

    replay.apply = record_inputs

    def on_step(index, stamp):
        if not seen[index] or stepped[index] or stamp != grid[index]:
            raise ValueError("Source physics and actuator capture indices differ")
        if not np.array_equal(ctrl[index], data.ctrl) or not np.array_equal(
            qfrc[index], data.qfrc_applied
        ):
            raise ValueError("Source modified an input after its capture")
        stepped[index] = True
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise ValueError("Non-finite source dynamics")
        for view in VIEWS:
            while (
                cursor[view] < len(actual[view])
                and camera_times[view][cursor[view]] <= stamp + replay.dt / 2
            ):
                frame = cursor[view]
                actual[view][frame] = data.qpos
                indices[view][frame] = index
                if view == "top" and frame == 0:
                    initial.update(initial_state(mujoco, model, data))
                    initial["initial_source_index"] = np.array(index)
                    initial["source_start_index"] = np.array(index + 1)
                cursor[view] += 1
        if index % 10000 == 0:
            print(
                json.dumps(
                    {
                        "source_index": index,
                        "time_s": float(stamp - replay.t_first),
                        "wall_s": time.monotonic() - wall,
                    }
                ),
                flush=True,
            )

    run_controller(replay, edits, begin, count, on_step, output)
    comparisons = {
        view: camera_comparison(actual[view], reference[view], indices[view])
        for view in VIEWS
    }
    # Some delivered files have an all-zero final camera row beyond their own
    # controller grid. Keep that missing observation explicit; do not invent
    # another source input or count it as a verified camera frame.
    capture_complete = bool(seen.all() and stepped.all())
    camera_capture_complete = all(np.all(x >= 0) for x in indices.values())
    verified = all(
        row["all_available_reference_frames_exact"] for row in comparisons.values()
    )
    reference_complete = all(row["reference_complete"] for row in comparisons.values())
    warnings = {
        mujoco.mjtWarning(k).name: int(w.number)
        for k, w in enumerate(data.warning)
        if w.number
    }
    unchanged = all(
        file_digest(folder / name) == digest for name, digest in source_hashes.items()
    )
    valid = (
        capture_complete and verified and not warnings and unchanged and bool(initial)
    )
    if not np.isfinite(ctrl).all() or not np.isfinite(qfrc).all():
        valid = False
    payload = {
        "time": grid,
        "physics_dt_s": np.array(replay.dt),
        "reference_source_indices_top": indices["top"],
        "actual_ctrl": ctrl,
        "actual_qfrc_applied": qfrc,
        **initial,
    }
    for k, side in enumerate(SIDES):
        grip = replay.grip_ids[k]
        dof = int(model.jnt_dofadr[model.joint(f"{side}_joint7").id])
        payload.update(
            {
                f"{side}_arm_targets": ctrl[:, replay.pos_ids[k]],
                f"{side}_arm_velocity_targets": ctrl[:, replay.vel_ids[k]],
                f"{side}_gripper_targets": 2 * ctrl[:, grip],
                f"{side}_nominal_gripper_targets": nominal_jaws[:, k],
                f"{side}_gripper_force_request": requested_forces[:, k],
                f"{side}_gripper_close_limit": closing_limits[:, k],
                f"{side}_gripper_applied_force": qfrc[:, dof],
            }
        )
    np.savez_compressed(output / "controls.npz", **payload)
    np.savez_compressed(
        output / "camera-states.npz",
        **actual,
        **{f"t_{view}": camera_times[view] for view in VIEWS},
        **{f"source_indices_{view}": indices[view] for view in VIEWS},
    )
    status = (
        "exact_reference"
        if reference_complete
        else "exact_available_reference_with_missing_frames"
    )
    manifest = {
        "schema": SCHEMA,
        "recording": recording,
        "mujoco_version": mujoco.__version__,
        "status": status if valid else "failed",
        "capture_complete": capture_complete,
        "camera_capture_complete": bool(camera_capture_complete),
        "reference_complete": reference_complete,
        "verified_reference_frames": sum(
            row["verified_reference_frames"] for row in comparisons.values()
        ),
        "camera_verification": comparisons,
        "warnings": warnings,
        "source_unchanged": unchanged,
        "object_resynchronization": False,
        "physics_steps": int(round((float(data.time) - begin_time) / replay.dt)),
        "settling_physics_steps": settled_physics_steps,
        "control_physics_steps": int(stepped.sum()),
        "source_file_sha256": source_hashes,
        "source_catalog_sha256": file_digest(package / "tasks.json"),
        "script_sha256": script_hash,
        "controls_sha256": file_digest(output / "controls.npz"),
        "camera_states_sha256": file_digest(output / "camera-states.npz"),
        "actual_ctrl_sha256": array_digest(ctrl),
        "actual_qfrc_applied_sha256": array_digest(qfrc),
        "initial_state_semantics": "state after initial_source_index physics step; execute source_start_index=initial_source_index+1 next; indices refer to the complete untrimmed time array",
        "body_velocity_semantics": "world-frame COM linear velocity then world angular velocity; poses are body-origin xyz and quaternion xyzw",
        "source_velocity_semantics": "actual source velocity-actuator ctrl at each physics node; not reconstructed from position targets",
        "formal_SR": False,
        "wall_s": time.monotonic() - wall,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if not valid:
        raise RuntimeError("Source capture failed validation; see manifest.json")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("package", type=Path)
    parser.add_argument("--recording", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--engine-packages",
        type=Path,
        help="Directory containing the isolated original MuJoCo 3.15 package",
    )
    args = parser.parse_args(argv)
    if args.engine_packages:
        sys.path.insert(0, str(args.engine_packages.resolve()))
    manifest = capture(args.package, args.recording, args.output)
    print(
        json.dumps(
            {
                key: manifest[key]
                for key in (
                    "recording",
                    "status",
                    "physics_steps",
                    "verified_reference_frames",
                    "reference_complete",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
