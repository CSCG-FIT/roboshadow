"""The XPolicyLab environment client: message formats, sessions and evaluation."""

import json
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim_exam import generate_scene
from sim_exam.core.observation import proprioception
from sim_exam.core.physics import PhysicsEnvironment
from sim_exam.core.station import robot_link_poses
from sim_exam.episodes import replay, xpolicylab
from sim_exam.episodes.policy_episode import PolicyEpisode
from sim_exam.episodes.scheduler import Clock
from sim_exam.episodes.xpolicylab import (
    Calibration,
    StandardSession,
    evaluate,
    joint_action,
    observation_message,
    pose_action,
)


def observation(proprioception=None, joints=None):
    return {
        "cameras": {
            role: {"rgb": np.full((4, 6, 3), index, np.uint8)}
            for index, role in enumerate(["top", "left", "right"])
        },
        "instruction": "Pick up the yellow cube and set it down on the red pad.",
        "proprioception": np.zeros(14, np.float32)
        if proprioception is None
        else proprioception,
        "joint_positions": np.zeros(12, np.float32) if joints is None else joints,
        "time_s": 0.0,
    }


def test_observation_message_follows_the_xpolicylab_format():
    arm = np.array(
        [0.1, 0.2, 0.3, 0.4, -0.5, 0.6, 0.035, 1, 2, 3, 0, 0, 0, 0.07], np.float32
    )
    joints = np.arange(12, dtype=np.float32) / 10
    message = observation_message(observation(arm, joints), 25)
    assert message["data_format_version"] == "v1.0"
    assert message["instruction"] == (
        "Pick up the yellow cube and set it down on the red pad."
    )
    assert message["additional_info"] == {"frequency": 25, "jaw_stroke_m": 0.07}
    assert set(message["vision"]) == {"cam_head", "cam_left_wrist", "cam_right_wrist"}
    for index, name in enumerate(["cam_head", "cam_left_wrist", "cam_right_wrist"]):
        camera = message["vision"][name]
        assert camera["shape"] == [4, 6] and np.all(camera["color"] == index)
    state = message["state"]
    np.testing.assert_allclose(state["left_arm_joint_state"], joints[:6])
    np.testing.assert_allclose(state["right_arm_joint_state"], joints[6:])
    # Jaws are normalised to the 0.07 m stroke; poses are x, y, z, qw, qx, qy, qz.
    np.testing.assert_allclose(state["left_ee_joint_state"], [0.5])
    np.testing.assert_allclose(state["right_ee_joint_state"], [1.0])
    np.testing.assert_allclose(state["left_tcp_pose"][:3], [0.1, 0.2, 0.3])
    expected = Rotation.from_euler("xyz", [0.4, -0.5, 0.6]).as_quat()
    np.testing.assert_allclose(
        state["left_tcp_pose"][3:], expected[[3, 0, 1, 2]], atol=1e-6
    )
    np.testing.assert_allclose(state["right_tcp_pose"], [1, 2, 3, 1, 0, 0, 0])
    # The one end-effector pose is reported under both names, and sent back as
    # an ee action it is the proprioception again.
    for side in ["left", "right"]:
        np.testing.assert_array_equal(
            state[f"{side}_ee_pose"], state[f"{side}_tcp_pose"]
        )
    hold = {key: value for key, value in state.items() if "_ee_" in key}
    np.testing.assert_allclose(pose_action(hold), arm, atol=1e-6)
    # Nothing but the observation crosses: no extra state keys.
    assert set(message) == {
        "data_format_version",
        "instruction",
        "env_idx",
        "additional_info",
        "vision",
        "state",
    }
    assert all(
        set(camera) == {"color", "shape"} for camera in message["vision"].values()
    )


def test_depth_and_calibration_come_from_the_camera_configuration():
    scene = generate_scene("example")
    calibration = Calibration.of(scene)
    cameras = {camera["id"]: camera for camera in scene.cameras}
    seen = observation()
    seen["cameras"]["top"]["depth"] = np.full((4, 6), 0.5, np.float32)
    # Both arms where the scene's initial configuration puts them: the wrist
    # cameras must then sit where the station places them.
    poses = {}
    for side in ["left", "right"]:
        robot = next(robot for robot in scene.robots if robot["id"] == side)
        poses[side] = robot_link_poses(robot)["link6"]
    offset = scene.config["control"]["tcp_offset_m"]
    arm = np.concatenate(
        [
            [
                *(poses[side][:3, :3] @ offset + poses[side][:3, 3]),
                *Rotation.from_matrix(poses[side][:3, :3]).as_euler("xyz"),
                0.07,
            ]
            for side in ["left", "right"]
        ]
    ).astype(np.float32)
    seen["proprioception"] = arm
    message = observation_message(seen, 25, calibration)
    assert message["additional_info"] == {
        "frequency": 25,
        "jaw_stroke_m": 0.07,
        "camera_frame": "opencv",
    }
    vision = message["vision"]
    np.testing.assert_array_equal(vision["cam_head"]["depth"], 0.5)
    assert "depth" not in vision["cam_left_wrist"]
    for name, role in xpolicylab.CAMERAS.items():
        intr = cameras[role]["intrinsics"]
        np.testing.assert_allclose(
            vision[name]["intrinsic_matrix"],
            [[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]],
            rtol=1e-6,
        )
        np.testing.assert_allclose(
            vision[name]["extrinsics_matrix"],
            cameras[role]["camera_to_world"],
            atol=1e-5,
        )
    # Without the opt-in nothing of it is sent.
    plain = observation_message(seen, 25)
    assert all(set(c) == {"color", "shape"} for c in plain["vision"].values())


def action(left=0.0, right=0.0, jaws=(1.0, 1.0)):
    return {
        "left_arm_joint_state": np.full(6, left, np.float32),
        "left_ee_joint_state": np.array([jaws[0]], np.float32),
        "right_arm_joint_state": np.full(6, right, np.float32),
        "right_ee_joint_state": np.array([jaws[1]], np.float32),
    }


def test_joint_action_scales_jaws_and_rejects_malformed_actions():
    np.testing.assert_allclose(
        joint_action(action(0.1, -0.2, jaws=(0.5, 1.7))),
        [0.1] * 6 + [0.035] + [-0.2] * 6 + [0.07],
    )
    assert joint_action(action(jaws=(-1, 0)))[[6, 13]].tolist() == [0, 0]
    # R1-R9 open to the V100's full 0.1 m as the teleoperators did: 1 is 0.1 m there.
    assert (
        xpolicylab.jaw_stroke_m("R4") == 0.1 and xpolicylab.jaw_stroke_m("P3") == 0.07
    )
    assert joint_action(action(jaws=(0.5, 1)), jaw_stroke=0.1)[[6, 13]].tolist() == [
        0.05,
        0.1,
    ]
    with pytest.raises(ValueError, match="dictionary"):
        joint_action([action()])
    with pytest.raises(ValueError, match="left_arm_joint_state"):
        joint_action({**action(), "left_arm_joint_state": np.zeros(7)})
    with pytest.raises(ValueError, match="right_arm_joint_state"):
        joint_action({k: v for k, v in action().items() if not k.startswith("right")})
    with pytest.raises(ValueError, match="finite"):
        joint_action(action(left=float("nan")))


def test_pose_action_gives_positions_wrist_angles_and_openings():
    quaternion = Rotation.from_euler("xyz", [0.4, -0.5, 0.6]).as_quat(scalar_first=True)
    poses = {
        # The quaternion need not be normalised.
        "left_ee_pose": np.r_[0.1, 0.2, 0.3, 2 * quaternion],
        "left_ee_joint_state": [0.5],
        "right_ee_pose": [1, 2, 3, 1, 0, 0, 0],
        "right_ee_joint_state": [1.7],
    }
    np.testing.assert_allclose(
        pose_action(poses),
        [0.1, 0.2, 0.3, 0.4, -0.5, 0.6, 0.035, 1, 2, 3, 0, 0, 0, 0.07],
        atol=1e-12,
    )
    # A joint action where poses are expected, and the reverse.
    with pytest.raises(ValueError, match="left_ee_pose"):
        pose_action(action())
    with pytest.raises(ValueError, match="left_arm_joint_state"):
        joint_action(poses)
    with pytest.raises(ValueError, match="quaternion"):
        pose_action({**poses, "right_ee_pose": [1, 2, 3, 0, 0, 0, 0]})
    with pytest.raises(ValueError, match="finite"):
        pose_action({**poses, "left_ee_pose": [np.inf, 0, 0, 1, 0, 0, 0]})


class ModelClient:
    """A server stand-in that records the calls it gets.

    ``answer(obs)`` gives the chunk for a request from the last observation
    sent; after ``fail_after`` requests the next one raises ``raises``.
    """

    def __init__(self, answer=None, fail_after=None, raises=None):
        self.calls, self.closed = [], False
        self.answer, self.fail_after, self.raises = answer, fail_after, raises
        self.obs, self.requests = None, 0

    def call(self, func_name, obs=None):
        self.calls.append(func_name)
        if func_name == "update_obs":
            self.obs = obs
        if func_name != "get_action":
            return None
        if self.requests == self.fail_after:
            raise self.raises
        self.requests += 1
        return self.answer(self.obs)

    def close(self):
        self.closed = True


class ProviderDown(BaseException):
    """A policy's own failure that is not an ``Exception``."""


def holding(obs, length=4):
    """A chunk that holds the arms where the observation has them."""
    state = obs["state"]
    return [{k: v for k, v in state.items() if k.endswith("joint_state")}] * length


def evaluated(
    directory, client, *, timeout_s=0.2, action_mode="joint", clock=None, task=None
):
    """``client`` evaluated with the standard session on an example episode."""
    scene = generate_scene("example")
    scene.config["limits"]["timeout_s"] = timeout_s
    with PhysicsEnvironment(scene, device="cpu") as env:
        # Cameras need a GPU; the observation boundary itself is unchanged.
        env.observe = lambda **_: observation(
            proprioception(env.snapshot()), env.arm_joint_positions()
        )
        episode = PolicyEpisode(
            env, directory, frequency=25, policy_id="test", action_mode=action_mode
        )
        start = env.snapshot()["grippers"]["left"]["position"]
        summary = evaluate(
            episode,
            lambda: client,
            lambda model_client, run_id: StandardSession(model_client, batch=False),
            Clock("zero") if clock is None else clock,
            gpu="cpu",
            task=task,
        )
        raised = env.snapshot()["grippers"]["left"]["position"][2] - start[2]
    saved = json.loads((directory / "summary.json").read_text())
    assert (saved["status"], saved["error"]) == (summary["status"], summary["error"])
    return summary, raised


def test_episode_executes_end_effector_actions_in_tcp_mode(tmp_path):
    def raise_left(obs):
        # Hold the right arm where it is and raise the left by 5 mm.
        step = {k: v for k, v in obs["state"].items() if "_ee_" in k}
        step["left_ee_pose"] = step["left_ee_pose"] + [0, 0, 0.005, 0, 0, 0, 0]
        return [step]

    summary, raised = evaluated(tmp_path, ModelClient(raise_left), action_mode="tcp")
    assert raised > 0.005
    assert summary["action_mode"] == "tcp" and summary["action_count"] == 5
    with np.load(tmp_path / "actions.npz") as data:
        assert data["actions"].shape == (5, 14)
        assert str(data["action_mode"].item()) == "tcp"
    rows = [json.loads(line) for line in (tmp_path / "trace.jsonl").open()]
    assert all(row["control"]["mode"] == "tcp" for row in rows[1:])
    assert all(
        arm["accepted"] for row in rows[1:] for arm in row["control"]["arms"].values()
    )
    assert replay.read_actions(tmp_path)[0].shape == (5, 14)


def test_the_arm_gate_holds_two_arms_driven_into_each_other(tmp_path):
    # Both arms bent forward, 0.09 m apart, then swung towards each other: the
    # targets would bring the surfaces into contact; the gate holds both short.
    scene = generate_scene("example")
    start = {"left": -0.6, "right": 0.6}
    for robot in scene.robots:
        bent = [start[robot["id"]], 1.3, -1.2, 0.0, 0.785, 0.0]
        robot["joints"].update({f"joint{i}": v for i, v in enumerate(bent, 1)})
    with PhysicsEnvironment(scene, device="cpu") as env:
        episode = PolicyEpisode(
            env,
            tmp_path,
            frequency=25,
            policy_id="test",
            action_mode="joint",
            arm_gate=0.02,
        )
        q = env.arm_joint_positions().astype(float)
        jaws = [
            env.snapshot()["grippers"][side]["opening"] for side in ("left", "right")
        ]
        held = {"left": [], "right": []}
        for k in range(25):
            swing = 0.4 * (k + 1) / 25
            episode.act(
                np.r_[
                    q[:6] - [swing, 0, 0, 0, 0, 0],
                    jaws[0],
                    q[6:] + [swing, 0, 0, 0, 0, 0],
                    jaws[1],
                ]
            )
            for side, reasons in held.items():
                reasons.append(episode.state["control"]["arms"][side].get("held"))
        gate = env._controller.gate
        now = env.arm_joint_positions().astype(float)
        apart = gate.clearance(np.r_[now[:6], 0, 0], np.r_[now[6:], 0, 0])
        assert episode.report["termination_reason"] is None
        episode.save_result(status="failed")
    assert all(any(reasons) for reasons in held.values())
    assert "within" in next(r for r in held["right"] if r)
    assert apart >= 0.01
    with np.load(tmp_path / "actions.npz") as data:
        assert float(data["arm_gate_clearance_m"]) == 0.02


def test_the_table_gate_holds_a_hand_driven_into_the_table(tmp_path):
    # The left arm bent forward over the table, then pitched down past the top: the
    # gate holds it at the table top; the right arm, raised, moves freely.
    scene = generate_scene("example")
    for robot in scene.robots:
        bent = [0.0, 1.3, -1.2, 0.0, 0.785, 0.0]
        robot["joints"].update({f"joint{i}": v for i, v in enumerate(bent, 1)})
    with PhysicsEnvironment(scene, device="cpu") as env:
        episode = PolicyEpisode(
            env,
            tmp_path,
            frequency=25,
            policy_id="test",
            action_mode="joint",
            arm_gate=0.02,
            table_gate=0.0,
        )
        gate = env._controller.gate
        q = env.arm_joint_positions().astype(float)
        jaws = [
            env.snapshot()["grippers"][side]["opening"] for side in ("left", "right")
        ]
        held = {"left": [], "right": []}
        for k in range(50):
            dive = 0.8 * min(1.0, (k + 1) / 25)
            episode.act(np.r_[q[:6] + [0, dive, 0, 0, 0, 0], jaws[0], q[6:], jaws[1]])
            for side, reasons in held.items():
                reasons.append(episode.state["control"]["arms"][side].get("held"))
        now = env.arm_joint_positions().astype(float)
        height = gate.table_height("left", np.r_[now[:6], jaws[0] / 2, -jaws[0] / 2])
        assert episode.report["termination_reason"] is None
        episode.save_result(status="failed")
    assert "mount plate top" in next(r for r in held["left"] if r)
    assert not any(held["right"])
    assert -0.002 <= height <= 0.02
    with np.load(tmp_path / "actions.npz") as data:
        assert float(data["table_gate_clearance_m"]) == 0.0


def test_episode_runs_on_the_clock_to_the_deadline_and_records_it(tmp_path):
    client = ModelClient(holding)
    summary, _ = evaluated(tmp_path, client, timeout_s=0.4)
    report = summary["report"]
    assert summary["status"] == "failed" and summary["error"] is None
    assert report["finished"] and report["termination_reason"] == "timeout"
    assert summary["action_count"] == 10 and summary["action_hz"] == 25
    assert summary["wait_steps"] == 0
    assert summary["simulation_time_s"] == pytest.approx(0.4)
    clock = summary["clock"]
    assert (clock["latency"], clock["replan_after"], clock["align"]) == (
        "zero",
        None,
        "start",
    )
    assert clock["inferences"] == 3 and clock["gpu"] == "cpu"
    assert clock["charged_s"] == 0 and clock["unexecuted_actions"] == 2
    # The reference loop's calls, and the server hears how the trial ended.
    assert client.calls == [
        "reset",
        "reset",
        *(["update_obs", "get_action"] + ["update_obs"] * 3) * 2,
        "update_obs",
        "get_action",
        "update_obs",
        "trial_end",
    ]
    assert client.closed
    rows = [json.loads(line) for line in (tmp_path / "inferences.jsonl").open()]
    assert [row["step"] for row in rows] == [0, 4, 8]
    assert [row["executed"] for row in rows] == [4, 4, 2]
    assert rows[-1]["unexecuted"] == 2
    with np.load(tmp_path / "actions.npz") as data:
        assert data["actions"].shape == (10, 14)
        assert str(data["action_mode"].item()) == "joint"
        assert int(data["policy_hz"]) == 25
    trajectory = json.loads((tmp_path / "trajectory.json").read_text())
    assert trajectory["sample_rate_hz"] == 25 and len(trajectory["frames"]) == 11
    np.testing.assert_allclose(
        [frame["time_s"] for frame in trajectory["frames"]], np.arange(11) * 0.04
    )
    trace = [json.loads(line) for line in (tmp_path / "trace.jsonl").open()]
    assert trace[0]["action"] is None and trace[1]["control"]["mode"] == "joint"
    assert [row["chunk"] for row in trace[1:]] == [
        [inference, index] for inference in range(3) for index in range(4)
    ][:10]
    assert {row["source"] for row in trace[1:]} == {"policy"}
    assert replay.read_actions(tmp_path)[0].shape == (10, 14)


def test_observations_carry_the_episode_clock_and_the_report_is_saved(tmp_path):
    seen, usage = [], {"usage": {"input_tokens": 1200, "output_tokens": 300}}

    class Reporting(ModelClient):
        def call(self, func_name, obs=None):
            if func_name == "update_obs":
                seen.append(obs["additional_info"])
            answer = super().call(func_name, obs)
            return usage if func_name == "trial_end" else answer

    summary, _ = evaluated(tmp_path, Reporting(holding), task="example-L1")
    assert summary["error"] is None
    assert seen[0] == {
        "frequency": 25,
        "task": "example-L1",
        "step": 0,
        "step_limit": 5,
        "latency": "zero",
        "fixed_latency_s": None,
        "token_rate": None,
        "call_overhead_s": None,
        "jaw_stroke_m": 0.07,
    }
    assert [info["step"] for info in seen] == list(range(len(seen)))
    assert json.loads((tmp_path / "policy_report.json").read_text()) == usage
    # A server that answers trial_end with nothing leaves no report.
    evaluated(tmp_path / "plain", ModelClient(holding))
    assert not (tmp_path / "plain" / "policy_report.json").exists()


def test_a_slow_policy_makes_the_robot_wait(tmp_path):
    # Every request takes 0.1 s of wall time, charged as simulated time; a
    # render takes 1 s, never charged.
    timer = [0.0]

    def slow(obs):
        timer[0] += 0.1
        return holding(obs, 2)

    scene = generate_scene("example")
    scene.config["limits"]["timeout_s"] = 0.4
    client = ModelClient(slow)
    with PhysicsEnvironment(scene, device="cpu") as env:

        def observe(**_):
            timer[0] += 1.0
            return observation(joints=env.arm_joint_positions())

        env.observe = observe
        episode = PolicyEpisode(
            env, tmp_path, frequency=25, policy_id="test", action_mode="joint"
        )
        summary = evaluate(
            episode,
            lambda: client,
            lambda model_client, run_id: StandardSession(model_client, batch=False),
            Clock("wall"),
            timer=lambda: timer[0],
        )
    # Two actions, then 0.1 s (to the next 0.04 s boundary: three steps)
    # waiting for the next two; the first request was free.
    trace = [json.loads(line) for line in (tmp_path / "trace.jsonl").open()][1:]
    assert [row["source"] for row in trace] == (["policy"] * 2 + ["wait"] * 3) * 2
    assert summary["wait_steps"] == 6 and summary["clock"]["wait_steps"] == 6
    assert summary["clock"]["charged_s"] == pytest.approx(0.2)
    progress = [json.loads(line) for line in (tmp_path / "progress.jsonl").open()]
    assert [row["wait"] for row in progress] == [
        row["source"] == "wait" for row in trace
    ]
    # The video has a frame for every state an action started from. The policy
    # was sent the first and those after its own actions; the states the robot
    # waited through were rendered for the video alone, not sent.
    index = [
        json.loads(line) for line in (tmp_path / "observed" / "index.jsonl").open()
    ]
    assert [row["step"] for row in index] == list(range(10))
    assert [row["observed"] for row in index] == [True] + [
        row["source"] == "policy" for row in trace[:-1]
    ]
    assert client.calls.count("update_obs") == sum(row["observed"] for row in index)


class SlowClient(ModelClient):
    """A server that answers ``latency`` (timer) seconds after a request, in ``wall`` seconds.

    The timer moves on in slices while the request is answered and stops
    exactly ``latency`` later, so both clocks measure the same time.
    """

    def __init__(self, timer, *, latency, wall):
        super().__init__(holding)
        self.timer, self.latency, self.wall = timer, latency, wall

    def call(self, func_name, obs=None):
        if func_name == "get_action":
            start = self.timer[0]
            for index in range(1, 5):
                time.sleep(self.wall / 4)
                self.timer[0] = start + self.latency * index / 4
            self.timer[0] = start + self.latency
        return super().call(func_name, obs)


def lines(path):
    return [json.loads(line) for line in path.open()]


def test_remote_inference_runs_the_same_episode_while_the_policy_computes(tmp_path):
    summaries = {}
    for inference in ("local", "remote"):
        timer = [0.0]
        client = SlowClient(timer, latency=0.1, wall=0.05)
        scene = generate_scene("example")
        scene.config["limits"]["timeout_s"] = 0.6
        with PhysicsEnvironment(scene, device="cpu") as env:
            env.observe = lambda **_: observation(joints=env.arm_joint_positions())
            episode = PolicyEpisode(
                env,
                tmp_path / inference,
                frequency=25,
                policy_id="test",
                action_mode="joint",
            )
            summaries[inference] = evaluate(
                episode,
                lambda: client,
                lambda model_client, run_id: StandardSession(model_client, batch=False),
                Clock("wall", inference=inference),
                timer=lambda: timer[0],
            )
        assert client.calls[-1] == "trial_end" and client.closed
    local, remote = (tmp_path / "local", tmp_path / "remote")
    # The same actions from the same chunks, the same waits and the same rows.
    keys = ("action", "source", "chunk", "time_s")
    assert [{k: row.get(k) for k in keys} for row in lines(remote / "trace.jsonl")] == [
        {k: row.get(k) for k in keys} for row in lines(local / "trace.jsonl")
    ]
    assert lines(remote / "inferences.jsonl") == lines(local / "inferences.jsonl")
    assert summaries["remote"]["report"] == summaries["local"]["report"]
    clocks = summaries["local"]["clock"], summaries["remote"]["clock"]
    assert [clock["inference"] for clock in clocks] == ["local", "remote"]
    assert clocks[0]["overlapped_steps"] == 0 < clocks[1]["overlapped_steps"]
    assert clocks[0]["wait_steps"] == clocks[1]["wait_steps"] > 0


@pytest.mark.parametrize(
    ("raises", "status", "error"),
    [
        (
            ProviderDown("provider down"),
            "failed",
            "ProviderDown: provider down (at 0.160 s of simulated time)",
        ),
        (KeyboardInterrupt(), "interrupted", "Evaluation interrupted"),
    ],
    ids=["base-exception", "interrupt"],
)
def test_a_policy_that_fails_before_the_scorer_ends_is_an_error(
    tmp_path, raises, status, error
):
    client = ModelClient(holding, fail_after=1, raises=raises)
    summary, _ = evaluated(tmp_path, client)
    assert summary["status"] == status and summary["error"] == error
    assert not summary["report"]["finished"]
    assert summary["report"]["termination_reason"] is None
    assert summary["action_count"] == 4
    assert summary["simulation_time_s"] == pytest.approx(0.16)
    assert summary["clock"]["inferences"] == 1
    # An error is no result: the server is not told the trial ended with one.
    assert "trial_end" not in client.calls and client.closed


def write_policy(root, name, source):
    folder = root / "policy" / name
    folder.mkdir(parents=True)
    (folder / "deploy.py").write_text(source)


REFERENCE = """def eval_one_episode(TASK_ENV, model_client):
    model_client.call(func_name="reset") # reset policy
    while not TASK_ENV.is_episode_end():
        obs = TASK_ENV.get_obs()
        model_client.call(func_name="update_obs", obs=obs)
"""


def test_only_the_reference_loop_or_an_own_session_runs_on_the_clock(tmp_path):
    write_policy(tmp_path, "demo_policy", REFERENCE)
    # The same code laid out and commented differently, with a docstring.
    write_policy(
        tmp_path,
        "Same",
        'def eval_one_episode(TASK_ENV, model_client):\n    """Loop."""\n'
        + REFERENCE.split(":\n", 1)[1].replace("# reset policy", ""),
    )
    write_policy(tmp_path, "Other", REFERENCE.replace('"reset"', '"reset_evaluation"'))
    deploy = type("Deploy", (), {})()
    session = xpolicylab.policy_session("Same", deploy, {}, tmp_path)(None, "run")
    assert isinstance(session, StandardSession) and not session.batch
    # eval_batch picks the batch loop, which these files do not have.
    with pytest.raises(ValueError, match="eval_one_episode_batch"):
        xpolicylab.policy_session("Same", deploy, {"eval_batch": True}, tmp_path)
    with pytest.raises(ValueError, match="open_session"):
        xpolicylab.policy_session("Other", deploy, {}, tmp_path)
    # A policy with its own session is asked for it with the episode's id.
    own = type("Deploy", (), {"open_session": staticmethod(lambda c, run_id: run_id)})
    assert (
        xpolicylab.policy_session("Other", own, {}, tmp_path)("client", "run") == "run"
    )


def test_command_names_the_missing_checkout(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SIM_EXAM_XPOLICYLAB", str(tmp_path / "XPolicyLab"))
    with pytest.raises(SystemExit) as error:
        xpolicylab.main(
            ["example", "--policy-name", "demo_policy", "--port", "1"]
            + ["--output", str(tmp_path / "run")]
        )
    assert error.value.code == 2
    assert "SIM_EXAM_XPOLICYLAB" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_a_ready_start_moves_only_the_arm_joints_and_changes_the_scene_hash():
    scene = generate_scene("R3", 1, 1000)
    before = scene.scene_hash
    grippers = [
        {k: v for k, v in robot["joints"].items() if k in ("joint7", "joint8")}
        for robot in scene.robots
    ]
    xpolicylab.start_from_ready(scene)
    for robot, gripper in zip(scene.robots, grippers):
        arm = [robot["joints"][f"joint{i}"] for i in range(1, 7)]
        assert np.allclose(np.rad2deg(arm), [0, 40, -45, 0, 45, 0])
        assert {k: robot["joints"][k] for k in gripper} == gripper
    assert scene.scene_hash != before
