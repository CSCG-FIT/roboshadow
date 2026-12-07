"""Fixed-action comparison checks use measured samples; no simulator required."""

import copy
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.benchmark.equivalence import ContactWindow, compare, scene_identity
from sim_exam.core.scene import Scene


def test_capture_identity_uses_public_serialized_scene_hashes():
    scene = Scene("example", 1, 0, "test", "fixture", {}, goals=[{"id": "goal"}])
    serialized = scene.to_dict()
    identity = scene_identity(scene)
    for field in ("scene_hash", "goal_hash", "config_hash"):
        assert identity[field] == serialized[field]
    assert len(identity["scene_sha256"]) == 64


def test_contact_window_reads_raw_rows_and_requires_contiguous_ticks():
    batch = SimpleNamespace(
        count=1,
        shape0=[0],
        shape1=[-1],
        point0=np.array([[1, 2, 3]]),
        point1=np.array([[4, 5, 6]]),
        normal=np.array([[0, 0, 1]]),
        force=np.array([[3.0, 4.0, 0.0, 0.0, 0.0, 7.0]]),
    )
    env = SimpleNamespace(
        dt=0.001,
        peak_force=2.0,
        shape_bodies=[0],
        body_labels=["block"],
        model=SimpleNamespace(shape_label=["mesh"]),
        runtime=SimpleNamespace(get_contacts=lambda: batch),
    )
    stream = io.StringIO()
    observer = ContactWindow(stream, 17600, 17601)
    observer(env, 17.6)
    with pytest.raises(ValueError, match="Missing"):
        observer.finish()
    with pytest.raises(ValueError, match="Expected"):
        observer(env, 17.6)
    observer(env, 17.601)
    observer.finish()
    a, b = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert [a["substep"], b["substep"]] == [17600, 17601]
    assert a["boundary_anchored_rigid_peak_N"] == 5.0
    assert a["env_peak_visible_at_callback_N"] == 2.0
    assert a["contacts"][0] == {
        "shape_ids": [0, -1],
        "shapes": ["mesh", "world"],
        "bodies": ["block", "world"],
        "point0_local_m": [1, 2, 3],
        "point1_local_m": [4, 5, 6],
        "normal_world": [0, 0, 1],
        "wrench_world_N_Nm": [3, 4, 0, 0, 0, 7],
    }


def sample_pair():
    manifest = {"identity": {"actions_sha256": "same"}, "provenance": {"code": "one"}}
    frame = {
        "step": 0,
        "frame": 0,
        "time": 0.0,
        "bodies": {"obj": [0, 0, 0, 0, 0, 0, 1]},
        "q": [0] * 16,
        "qd": [0] * 16,
        "contacts": [["obj", "world", 1, 0, 0, 0, 0, 0, 1]],
        "events": [[], []],
        "peak": 1.0,
    }
    a = manifest, [frame]
    return a, copy.deepcopy(a)


def test_sign_invariant_rotation_and_distinct_provenance():
    a, b = sample_pair()
    b[1][0]["bodies"]["obj"][-1] = -1
    b[0]["provenance"]["code"] = "two"
    assert compare(a, b, {})["passed"]
    quat = [0, 0, np.sin(0.01 / 2), np.cos(0.01 / 2)]
    b[1][0]["bodies"]["obj"][3:] = quat
    report = compare(a, b, {})
    assert not report["passed"]
    assert report["max_errors"]["rotation_rad"]["max"] == pytest.approx(0.01)
    assert compare(a, b, {"rotation_rad": 0.011})["passed"]


def test_observed_differences_and_invalid_inputs():
    a, b = sample_pair()
    frame = b[1][0]
    frame["contacts"][0][2] = -1
    frame["time"] = 0.1
    frame["events"][0].append({"kind": "protective_stop"})
    frame["q"][7] = 0.002
    report = compare(a, b, {})
    assert not report["passed"]
    assert report["frame_time_or_index_mismatches"] == 1
    assert report["safety_event_record_mismatches"] == 1
    assert report["max_errors"]["pair_force_N"]["max"] == 2
    assert report["max_errors"]["finger_q_m"]["max"] == 0.002
    frame["contacts"] = []
    assert compare(a, b, {})["contact_pair_set_mismatches"] == 1
    b[0]["identity"]["actions_sha256"] = "different"
    with pytest.raises(ValueError, match="actions_sha256"):
        compare(a, b, {})


def test_nonfinite_and_invalid_quaternion_are_not_equivalent():
    a, b = sample_pair()
    b[1][0]["bodies"]["obj"][-1] = 0
    with pytest.raises(ValueError, match="quaternion"):
        compare(a, b, {})
    b[1][0]["bodies"]["obj"][-1] = 1
    b[1][0]["qd"][5] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        compare(a, b, {})
