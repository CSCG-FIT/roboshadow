"""Read verified source-controller captures without integrating during import.

``capture_real_replay.py`` executes the delivered controller on its specified
CPU engine on Slurm. Import uses its recorded actuator inputs, including node
velocity conventions and live-controller boundaries, independently of video
and trajectory sampling.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def load_source_commands(folder, capture_root):
    """Return a capture whose controls and original source files match hashes."""
    folder = Path(folder).resolve()
    capture = Path(capture_root) / folder.name
    manifest = json.loads((capture / "manifest.json").read_text())
    if manifest.get("schema") != "sim_exam.real_replay_capture.v1":
        raise ValueError("Unsupported source capture schema")
    if (
        not manifest.get("capture_complete")
        or manifest.get("verified_reference_frames", 0) <= 0
        or manifest.get("physics_steps", 0) <= 0
        or manifest.get("warnings")
        or not manifest.get("source_unchanged")
        or manifest.get("object_resynchronization") is not False
        or manifest.get("status")
        not in {"exact_reference", "exact_available_reference_with_missing_frames"}
    ):
        raise ValueError(
            "Source capture is incomplete or lacks unmodified verified dynamics"
        )
    path = capture / "controls.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["controls_sha256"]:
        raise ValueError(f"{folder.name}: source control capture digest differs")
    hashes = manifest["source_file_sha256"]
    if not hashes:
        raise ValueError("A source capture must identify its input files")
    for name, expected in hashes.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{folder.name}: source input changed: {name}")
    catalog = folder.parent.parent / "tasks.json"
    if (
        hashlib.sha256(catalog.read_bytes()).hexdigest()
        != manifest["source_catalog_sha256"]
    ):
        raise ValueError(f"{folder.name}: source input changed: tasks.json")
    with np.load(path, allow_pickle=False) as encoded:
        values = {key: encoded[key].copy() for key in encoded.files}
    time = values["time"]
    if (
        time.ndim != 1
        or len(time) < 2
        or not np.isfinite(time).all()
        or np.any(np.diff(time) <= 0)
    ):
        raise ValueError("Source actuator clock must be finite and strictly increasing")
    dt = float(values["physics_dt_s"])
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Source physics period must be finite and positive")
    # SDK timestamps are absolute float64 values; their representable spacing
    # is much coarser than a relative physics clock's. Permit only that clock
    # quantization, never an omitted, repeated or interpolated physics input.
    precision = max(float(np.max(np.spacing(np.abs(time)))), np.finfo(float).eps)
    if not np.allclose(np.diff(time), dt, atol=precision, rtol=0):
        raise ValueError("Source actuator clock must retain every physics tick")
    if manifest["control_physics_steps"] != len(time):
        raise ValueError("Source capture does not cover its complete control clock")

    def source_index(key):
        value = values[key]
        if value.shape != () or not np.issubdtype(value.dtype, np.integer):
            raise ValueError("Source initialization indices must be scalar integers")
        return int(value)

    initial = source_index("initial_source_index")
    start = source_index("source_start_index")
    if not 0 <= initial < start < len(time) or start != initial + 1:
        raise ValueError("Source initialization must continue at the next physics tick")
    reference = values["reference_source_indices_top"]
    if (
        reference.ndim != 1
        or not np.issubdtype(reference.dtype, np.integer)
        or not len(reference)
        or np.any(reference < -1)
        or np.any(reference >= len(time))
        or reference[0] != initial
        or np.any(np.diff(reference[reference >= 0]) <= 0)
        or np.any((reference[:-1] < 0) & (reference[1:] >= 0))
    ):
        raise ValueError("Source camera references must use absolute control indices")

    def finite_array(key, shape):
        array = values[key]
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"Source {key} must be finite with shape {shape}")

    qpos, qvel = values["initial_qpos"], values["initial_qvel"]
    if qpos.ndim != 1 or qvel.ndim != 1 or not len(qpos) or not len(qvel):
        raise ValueError("Source initialization must include full qpos and qvel")
    finite_array("initial_qpos", qpos.shape)
    finite_array("initial_qvel", qvel.shape)
    finite_array("initial_robot_joint_positions", (2, 8))
    finite_array("initial_robot_joint_velocities", (2, 8))
    bodies = values["initial_body_names"]
    if bodies.ndim != 1 or len(set(bodies.tolist())) != len(bodies):
        raise ValueError("Source body initialization must use unique body names")
    finite_array("initial_body_poses", (len(bodies), 7))
    finite_array("initial_body_velocities", (len(bodies), 6))
    finite_array("actual_qfrc_applied", (len(time), len(qvel)))
    ctrl = values["actual_ctrl"]
    if ctrl.ndim != 2 or not ctrl.shape[1]:
        raise ValueError("Source capture must include actual actuator controls")
    finite_array("actual_ctrl", (len(time), ctrl.shape[1]))
    for side in ("left", "right"):
        for suffix, shape in (
            ("arm_targets", (len(time), 6)),
            ("arm_velocity_targets", (len(time), 6)),
            ("gripper_targets", (len(time),)),
            ("nominal_gripper_targets", (len(time),)),
            ("gripper_force_request", (len(time),)),
            ("gripper_close_limit", (len(time),)),
            ("gripper_applied_force", (len(time),)),
        ):
            finite_array(f"{side}_{suffix}", shape)
        jaw = values[f"{side}_gripper_targets"]
        if np.any(jaw < 0) or np.any(jaw > 0.1):
            raise ValueError("Source jaw opening exceeds the V100 stroke")
    values["provenance"] = manifest
    return values
