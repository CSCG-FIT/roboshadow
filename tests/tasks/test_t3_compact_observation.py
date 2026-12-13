"""The compact observation must preserve every handoff evidence decision."""

import copy

import numpy as np
import pytest
import warp as wp

from sim_exam.core.physics import PhysicsEnvironment
from sim_exam.tasks.t3 import HandoffEvidence, insertion_measure
from sim_exam.tasks.t3.observation import HandoffObservation
from tests.scene_cache import generate_scene


@pytest.mark.gpu
@pytest.mark.parametrize("level", [1, 2, 3])
def test_compact_observation_matches_full_state(level):
    scene = generate_scene("T3", level, 0)
    with PhysicsEnvironment(scene, device="cuda:0") as env:
        observer = HandoffObservation(env, level)
        full_evidence = HandoffEvidence(scene)
        compact_evidence = copy.deepcopy(full_evidence)
        # Includes initial state and evolving contacts; every sampled decision
        # is checked independently of the mechanism already attached to env.
        for step in range(4):
            if step:
                env.step()
            full = env.snapshot()
            compact = observer.snapshot()
            for label, body in compact["bodies"].items():
                for key, value in body.items():
                    np.testing.assert_allclose(
                        value, full["bodies"][label][key], rtol=0, atol=1e-12
                    )
            for side, gripper in compact["grippers"].items():
                assert gripper["closed"] == full["grippers"][side]["closed"]
                for key in ("position", "linear_velocity"):
                    np.testing.assert_allclose(
                        gripper[key], full["grippers"][side][key], rtol=0, atol=1e-12
                    )
            full_evidence.observe(full, env.runtime.time)
            compact_evidence.observe(compact, env.runtime.time)
            assert full_evidence.snapshot() == compact_evidence.snapshot()
            if level == 2:
                assert insertion_measure(None, full) == insertion_measure(None, compact)


@pytest.mark.gpu
def test_compact_observation_uses_live_targets_and_per_contact_thresholds():
    scene = generate_scene("T3", 2, 0)
    with PhysicsEnvironment(scene, device="cuda:0") as env:
        observer = HandoffObservation(env, 2)
        observer.snapshot()  # Capture before targets/contacts change.
        buffers = env.runtime.get_contact_buffers()
        shape_body = env.model.shape_body.numpy()

        def shape(label):
            return int(np.flatnonzero(shape_body == env.body_labels.index(label))[0])

        targets = env.runtime.joint_position_target_buffer
        saved_targets = targets.numpy()
        for force in (0.9, 1.0001):
            # Duplicate subthreshold inter-arm contacts must not be summed into
            # a self-collision. A single contact above 1 N must still trigger.
            pairs = [
                ("left/link7", "right/link7"),
                ("left/link7", "right/link7"),
                ("plug", "left/link7"),
                ("plug", "left/link8"),
                ("socket", "right/link7"),
                ("socket", "right/link8"),
            ]
            wp.copy(
                buffers.shape0,
                wp.array(
                    [shape(a) for a, _ in pairs], dtype=int, device=env.model.device
                ),
                count=len(pairs),
            )
            wp.copy(
                buffers.shape1,
                wp.array(
                    [shape(b) for _, b in pairs], dtype=int, device=env.model.device
                ),
                count=len(pairs),
            )
            values = np.zeros((len(pairs), 6), np.float32)
            values[:, 0] = force
            wp.copy(
                buffers.force,
                wp.array(values, dtype=wp.spatial_vector, device=env.model.device),
                count=len(pairs),
            )
            buffers.count.assign(np.array([len(pairs)], np.int32))
            # Per-finger targets: 0.049 m opens the V100 past its closed
            # threshold (5 mm short of its 0.1 m stroke).
            for opening in (0.0, 0.049):
                updated = saved_targets.copy()
                updated[observer.target_ids.numpy().ravel()] = opening
                targets.assign(updated)
                full, compact = env.snapshot(), observer.snapshot()
                assert [g["closed"] for g in compact["grippers"].values()] == [
                    opening == 0.0
                ] * 2
                left, right = HandoffEvidence(scene), HandoffEvidence(scene)
                left.observe(full, 0.0)
                right.observe(compact, 0.0)
                assert left.snapshot() == right.snapshot()
                assert right.evidence["self_collision"] == (force > 1.0)


@pytest.mark.gpu
def test_compact_kinematics_match_full_snapshot_after_graph_capture():
    """Exercise COM offsets, angular motion and non-unit input quaternions.

    Stationary fingers would hide a missing omega-cross-COM correction. Keep
    the full CPU snapshot as the independent reference for the GPU arithmetic.
    """
    scene = generate_scene("T3", 2, 0)
    rng = np.random.default_rng(20261008)
    with PhysicsEnvironment(scene, device="cuda:0") as env:
        observer = HandoffObservation(env, 2)
        saved = observer.snapshot()
        retained = copy.deepcopy(saved)
        targets = env.runtime.joint_position_target_buffer
        target_ids = observer.target_ids.numpy().ravel()
        for scale in (0.7, -1.3, 1.0):
            poses = env.runtime.state.body_q.numpy()
            velocities = env.runtime.state.body_qd.numpy()
            poses[observer.indices, :3] = rng.uniform(-1, 1, (len(observer.ids), 3))
            quaternions = rng.normal(size=(len(observer.ids), 4))
            quaternions *= scale / np.linalg.norm(quaternions, axis=1)[:, None]
            poses[observer.indices, 3:] = quaternions
            velocities[observer.indices] = rng.uniform(-4, 4, (len(observer.ids), 6))
            env.runtime.state.body_q.assign(poses)
            env.runtime.state.body_qd.assign(velocities)
            for direction in (np.float32(0), np.float32(1)):
                updated = targets.numpy()
                opening = np.nextafter(np.float32(0.0325), direction)
                updated[target_ids] = opening
                targets.assign(updated)
                full, compact = env.snapshot(), observer.snapshot()
                for label, body in compact["bodies"].items():
                    for key, value in body.items():
                        np.testing.assert_allclose(
                            value, full["bodies"][label][key], rtol=0, atol=1e-12
                        )
                for side, gripper in compact["grippers"].items():
                    assert gripper["closed"] == full["grippers"][side]["closed"]
                    for key in ("position", "linear_velocity"):
                        np.testing.assert_allclose(
                            gripper[key],
                            full["grippers"][side][key],
                            rtol=0,
                            atol=1e-12,
                        )
        assert saved == retained


def test_compact_observation_falls_back_when_robot_bodies_are_omitted():
    from types import SimpleNamespace

    scene = generate_scene("T3", 2, 0)
    mechanism = HandoffEvidence(scene)
    mechanism.attach(
        SimpleNamespace(
            scene=scene,
            model=SimpleNamespace(device=SimpleNamespace(is_cuda=True)),
            body_labels=["plug", "socket"],
        )
    )
    assert mechanism.observation is None
