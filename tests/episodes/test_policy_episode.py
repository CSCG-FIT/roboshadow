"""The episode recorder: executed commands, live progress and camera previews."""

import json
import time

import imageio_ffmpeg
import numpy as np
import pytest
from PIL import Image

from sim_exam import generate_scene
from sim_exam.core.physics import PhysicsEnvironment
from sim_exam.episodes.policy_episode import PolicyEpisode

COLOURS = {"top": (200, 30, 30), "left": (30, 200, 30), "right": (30, 30, 200)}
PROGRESS_KEYS = {
    "schema",
    "task",
    "level",
    "seed",
    "variant",
    "policy_id",
    "instruction",
    "time_s",
    "timeout_s",
    "action_count",
    "action_hz",
    "P",
    "Q",
    "Score",
    "counts",
    "finished",
    "termination_reason",
    "started_utc",
    "updated_utc",
    "wall_s",
    "inference_count",
    "latency_median_s",
    "wait_steps",
    "preview_count",
}
OBSERVATION_KEYS = {
    "cameras",
    "instruction",
    "proprioception",
    "joint_positions",
    "time_s",
}


def observation(env):
    """What ``env.observe()`` returns, with flat colours instead of renders."""
    return {
        "cameras": {
            role: {"rgb": np.full((90, 160, 3), colour, np.uint8)}
            for role, colour in COLOURS.items()
        },
        "instruction": env.scene.goal["instruction"],
        "proprioception": np.zeros(14, np.float32),
        "joint_positions": env.arm_joint_positions(),
        "time_s": env.snapshot()["time"],
    }


def environment(timeout_s):
    scene = generate_scene("example")
    scene.config["limits"]["timeout_s"] = timeout_s
    env = PhysicsEnvironment(scene, device="cpu")
    # Cameras need a GPU; the observation boundary itself is unchanged.
    env.observe = lambda **_: observation(env)
    return env


def initial_targets(env):
    """A joint command that keeps both arms and jaws at their initial targets."""
    values = []
    for robot in env.scene.robots:
        values += [robot["joints"][f"joint{number}"] for number in range(1, 7)]
        values.append(robot["gripper_opening"])
    return np.array(values)


def read_json(path):
    return json.loads(path.read_text())


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def read_videos(folder):
    """Frame rate and decoded frames of each camera video in ``observed/``."""
    videos = {}
    for role in COLOURS:
        reader = imageio_ffmpeg.read_frames(str(folder / f"{role}.mp4"))
        meta = next(reader)
        width, height = meta["size"]
        frames = [np.frombuffer(f, np.uint8).reshape(height, width, 3) for f in reader]
        videos[role] = (meta["fps"], frames)
    return videos


def assert_observed_frames(folder, fps, count):
    """``count`` frames per camera at ``fps``, each the camera's flat colour."""
    for role, (rate, frames) in read_videos(folder).items():
        assert rate == pytest.approx(fps, rel=1e-2) and len(frames) == count, role
        for frame in frames:
            assert frame.shape == (90, 160, 3)
            centre = frame[45, 80].astype(int)
            assert np.abs(centre - COLOURS[role]).max() <= 10, (role, centre)


def test_recorder_reports_progress_and_previews_while_the_episode_runs(tmp_path):
    with environment(0.4) as env:
        created = time.monotonic()
        episode = PolicyEpisode(
            env,
            tmp_path,
            frequency=25,
            policy_id="test",
            action_mode="joint",
            preview_period_s=0.1,
        )
        # A reader that arrives before the first action finds the episode.
        progress = read_json(tmp_path / "progress.json")
        assert set(progress) == PROGRESS_KEYS
        assert progress["schema"] == "sim_exam.progress.v1"
        scene = env.scene
        assert [progress[key] for key in ("task", "level", "seed", "variant")] == [
            "example",
            scene.level,
            scene.seed,
            scene.selected_goal,
        ]
        assert progress["policy_id"] == "test" and progress["action_hz"] == 25
        assert progress["instruction"] == scene.goal["instruction"]
        assert progress["timeout_s"] == 0.4 and progress["time_s"] == 0
        assert progress["action_count"] == 0 and progress["preview_count"] == 0
        assert not progress["finished"] and progress["termination_reason"] is None
        assert progress["inference_count"] == progress["wait_steps"] == 0
        assert progress["latency_median_s"] is None
        assert (tmp_path / "progress.jsonl").read_text() == ""

        command, rewrites = initial_targets(env), 0
        while not episode.finished:
            # The policy gets env.observe() itself, nothing added or removed.
            assert set(episode.observe()) == OBSERVATION_KEYS
            episode.act(command)
            # A row per action reaches the file at once; progress.json waits.
            assert len(read_lines(tmp_path / "progress.jsonl")) == len(episode.actions)
            progress = read_json(tmp_path / "progress.json")
            rewrites += progress["action_count"] == len(episode.actions)
            # It is never older than its 2 s period (1 s to read it back).
            age = time.monotonic() - episode.started - progress["wall_s"]
            assert age < 2 + 1
        elapsed = time.monotonic() - created
        # At most one rewrite per 2 s of wall time, and one when the scorer
        # finishes.
        assert rewrites <= elapsed // 2 + 1
        assert set(progress) == PROGRESS_KEYS
        assert progress["finished"] and progress["termination_reason"] == "timeout"
        assert progress["action_count"] == 10 and progress["preview_count"] == 4
        assert progress["time_s"] == pytest.approx(0.4)
        assert set(progress["counts"]) == {
            "contact",
            "protective_stop",
            "press",
            "drop",
            "retry",
        }
        assert 0 <= progress["wall_s"] <= elapsed
        summary = episode.save_result(status="failed")

    progress = read_json(tmp_path / "progress.json")
    assert progress["finished"] and progress["action_count"] == 10
    assert [progress[key] for key in ("P", "Q", "Score")] == [
        summary["report"][key] for key in ("P", "Q", "Score")
    ]
    assert progress["counts"] == summary["report"]["counts"]
    # Nothing charged the policy's time and it was never asked for actions.
    assert summary["clock"] is None and summary["wait_steps"] == 0
    assert not (tmp_path / "inferences.jsonl").exists()

    rows = read_lines(tmp_path / "progress.jsonl")
    trace = read_lines(tmp_path / "trace.jsonl")[1:]
    assert len(rows) == len(trace) == 10
    assert all(set(row) == {"t", "P", "Q", "S", "wait"} for row in rows)
    np.testing.assert_allclose([row["t"] for row in rows], np.arange(1, 11) * 0.04)
    for row, measured in zip(rows, trace, strict=True):
        assert [row["P"], row["Q"], row["S"]] == pytest.approx(
            [measured["progress"], measured["quality"], measured["score"]], abs=1e-6
        )
        assert row["wait"] is False
        assert measured["source"] == "policy" and measured["chunk"] is None

    # A mosaic for the first observation at or after every 0.1 s of simulated
    # time: the policy observed every 0.04 s.
    index = read_lines(tmp_path / "preview" / "index.jsonl")
    assert index == [
        {"file": "000000.jpg", "t": 0.0, "step": 0},
        {"file": "000003.jpg", "t": 0.12, "step": 3},
        {"file": "000005.jpg", "t": 0.2, "step": 5},
        {"file": "000008.jpg", "t": 0.32, "step": 8},
    ]
    assert {path.name for path in (tmp_path / "preview").iterdir()} == {
        "index.jsonl",
        *(row["file"] for row in index),
    }
    for row in index:
        with Image.open(tmp_path / "preview" / row["file"]) as mosaic:
            # top | left | right, each 256 px wide at the camera's aspect ratio.
            assert mosaic.format == "JPEG" and mosaic.size == (768, 144)
            pixels = np.asarray(mosaic.convert("RGB")).astype(int)
        for tile, colour in enumerate(COLOURS.values()):
            centre = pixels[72, tile * 256 + 128]
            assert np.abs(centre - colour).max() <= 8, (row["file"], tile, centre)

    # Every state an action started from is a video frame at full camera
    # resolution, in real time; the policy observed each of them.
    assert read_lines(tmp_path / "observed" / "index.jsonl") == [
        {"frame": step, "step": step, "t": round(step * 0.04, 6), "observed": True}
        for step in range(10)
    ]
    assert_observed_frames(tmp_path / "observed", fps=25, count=10)


def test_recorder_films_every_state_an_action_starts_from(tmp_path):
    with environment(0.4) as env:
        renders = []

        def observe(**_):
            # Each state in its own shade, to tell the frames apart.
            step = round(env.snapshot()["time"] / 0.04)
            renders.append(step)
            rgb = np.full((90, 160, 3), 10 + 20 * step, np.uint8)
            return {
                **observation(env),
                "cameras": {role: {"rgb": rgb} for role in COLOURS},
            }

        env.observe = observe
        episode = PolicyEpisode(
            env,
            tmp_path,
            frequency=25,
            policy_id="test",
            action_mode="joint",
            preview_period_s=0,
        )
        command = initial_targets(env)
        while not episode.finished:
            # A chunk of three actions per observation; looking twice at the
            # same state adds no frame.
            episode.observe()
            episode.observe()
            for _ in range(3):
                episode.act(command)
        episode.save_result(status="failed")

    # The policy looked every three actions (twice each time); the states in
    # between were rendered once each, for the video alone, and the final
    # state, which starts no action, not at all.
    assert renders == [0, 0, 1, 2, 3, 3, 4, 5, 6, 6, 7, 8, 9, 9]
    assert read_lines(tmp_path / "observed" / "index.jsonl") == [
        {
            "frame": step,
            "step": step,
            "t": round(step * 0.04, 6),
            "observed": step % 3 == 0,
        }
        for step in range(10)
    ]
    # One frame per action: the video plays in real time, each frame its state.
    for role, (rate, frames) in read_videos(tmp_path / "observed").items():
        assert rate == pytest.approx(25, rel=1e-2) and len(frames) == 10, role
        for step, frame in enumerate(frames):
            assert abs(int(frame[45, 80].mean()) - (10 + 20 * step)) <= 4, (role, step)


def test_recorder_without_a_preview_period_executes_delta_tcp_actions(tmp_path):
    with environment(0.3) as env:
        # What env.step cannot execute is refused before anything is written.
        for options, message in [
            ({"frequency": 25, "action_mode": "delta_tcp"}, "delta_tcp"),
            ({"frequency": 7, "action_mode": "joint"}, "whole number"),
            ({"frequency": 10, "action_mode": "torque"}, "action_mode"),
            (
                {"frequency": 10, "action_mode": "joint", "preview_period_s": -1},
                "preview_period_s",
            ),
        ]:
            with pytest.raises(ValueError, match=message):
                PolicyEpisode(env, tmp_path / "refused", policy_id="test", **options)
        assert not (tmp_path / "refused").exists()

        episode = PolicyEpisode(
            env,
            tmp_path,
            frequency=10,
            policy_id="test",
            action_mode="delta_tcp",
            preview_period_s=0,
        )
        start = env.snapshot()["grippers"]["left"]["position"]
        # Raise the left TCP by 2 mm per step; the right arm stays.
        command = np.zeros(14)
        command[[2, 6, 13]] = [0.002, 0.07, 0.07]
        episode.observe()
        while not episode.finished:
            # One observation, then a chunk of actions without looking again.
            episode.act(command)
        raised = env.snapshot()["grippers"]["left"]["position"][2] - start[2]
        episode.act(command)
        summary = episode.save_result(status="failed", note="kept")

    assert raised > 0.002
    assert summary["note"] == "kept" and summary["action_mode"] == "delta_tcp"
    assert summary["action_count"] == 3 and summary["action_hz"] == 10
    assert summary["report"]["termination_reason"] == "timeout"
    rows = read_lines(tmp_path / "trace.jsonl")
    assert [row["control"]["mode"] for row in rows[1:]] == ["delta_tcp"] * 3
    assert [row["source"] for row in rows[1:]] == ["policy"] * 3
    # The policy observed, but no period means no preview directory.
    assert not (tmp_path / "preview").exists()
    assert read_json(tmp_path / "progress.json")["preview_count"] == 0
    # Its one observation starts the video; the states it did not look at
    # follow, at the action rate.
    assert read_lines(tmp_path / "observed" / "index.jsonl") == [
        {"frame": step, "step": step, "t": step / 10, "observed": step == 0}
        for step in range(3)
    ]
    assert_observed_frames(tmp_path / "observed", fps=10, count=3)
    with np.load(tmp_path / "actions.npz") as data:
        assert data["actions"].shape == (3, 14)
        assert str(data["action_mode"].item()) == "delta_tcp"
        assert int(data["policy_hz"]) == 10


def test_unwritable_progress_and_previews_do_not_end_the_episode(tmp_path, capsys):
    # Stand-ins for a full disk: none of the monitoring outputs can be written.
    (tmp_path / "progress.json" / "occupied").mkdir(parents=True)
    (tmp_path / "progress.jsonl").mkdir()
    (tmp_path / "preview").write_text("")
    (tmp_path / "observed").write_text("")
    with environment(0.2) as env:
        observe, renders = env.observe, []
        env.observe = lambda **options: renders.append(1) or observe(**options)
        episode = PolicyEpisode(
            env,
            tmp_path,
            frequency=25,
            policy_id="test",
            action_mode="joint",
            preview_period_s=0.1,
        )
        command = initial_targets(env)
        episode.observe()
        while not episode.finished:
            episode.act(command)
        summary = episode.save_result(status="failed")

    # The cameras still capture every state an action starts from: their
    # temporal history is part of what the policy sees, so it must not depend
    # on whether the video can be written.
    assert len(renders) == 5
    # Each output says once that it stopped; the measured episode is complete.
    warnings = capsys.readouterr().err
    for output in ("progress.json", "progress.jsonl", "preview", "observed"):
        assert warnings.count(f"sim_exam: {output} is no longer written") == 1
    assert summary["report"]["termination_reason"] == "timeout"
    assert summary["action_count"] == 5
    assert read_json(tmp_path / "summary.json")["action_count"] == 5
    assert len(read_json(tmp_path / "trajectory.json")["frames"]) == 6
    assert len(read_lines(tmp_path / "trace.jsonl")) == 6
    with np.load(tmp_path / "actions.npz") as data:
        assert data["actions"].shape == (5, 14)
    assert (tmp_path / "preview").read_text() == ""
    assert (tmp_path / "observed").read_text() == ""
    assert (tmp_path / "progress.jsonl").is_dir()


def test_recorder_marks_wait_steps_and_keeps_the_requests(tmp_path):
    with environment(0.2) as env:
        episode = PolicyEpisode(
            env,
            tmp_path,
            frequency=25,
            policy_id="test",
            action_mode="joint",
            preview_period_s=0,
        )
        command = initial_targets(env)
        for inference, latency in enumerate([2.0, 0.03, 0.05]):
            episode.record_inference({"inference": inference, "latency_s": latency})
        episode.act(command, chunk=[0, 0])
        episode.act(command, source="wait")
        with pytest.raises(ValueError, match="source"):
            episode.act(command, source="replay")
        summary = episode.save_result(status="failed", clock={"latency": "wall"})

    trace = read_lines(tmp_path / "trace.jsonl")[1:]
    assert [(row["source"], row["chunk"]) for row in trace] == [
        ("policy", [0, 0]),
        ("wait", None),
    ]
    rows = read_lines(tmp_path / "progress.jsonl")
    assert [row["wait"] for row in rows] == [False, True]
    assert read_lines(tmp_path / "inferences.jsonl") == [
        {"inference": 0, "latency_s": 2.0},
        {"inference": 1, "latency_s": 0.03},
        {"inference": 2, "latency_s": 0.05},
    ]
    # The first request loads the policy and is left out of the median.
    progress = read_json(tmp_path / "progress.json")
    assert progress["inference_count"] == 3 and progress["wait_steps"] == 1
    assert progress["latency_median_s"] == pytest.approx(0.04)
    assert summary["wait_steps"] == 1 and summary["clock"] == {"latency": "wall"}


def test_sampled_servo_actions_keep_their_clock_and_exact_replay_values(tmp_path):
    from sim_exam.episodes.replay import read_actions

    with environment(0.08) as env:
        episode = PolicyEpisode(
            env,
            tmp_path,
            frequency=500,
            sample_frequency=25,
            policy_id="sampled-servo",
            action_mode="joint_sample",
            preview_period_s=0,
        )
        target = initial_targets(env)
        target[0] += 0.000000000013
        while not episode.finished:
            episode.act(target)
        episode.save_result(status="failed")
    trace = read_lines(tmp_path / "trace.jsonl")
    trajectory = read_json(tmp_path / "trajectory.json")
    assert len(trace) == 41
    assert len(trajectory["frames"]) == 3
    assert trajectory["sample_rate_hz"] == 25
    np.testing.assert_allclose(
        [frame["time_s"] for frame in trajectory["frames"]], [0, 0.04, 0.08]
    )
    exact, _ = read_actions(tmp_path)
    packed, _ = read_actions(tmp_path, "npz")
    assert exact.shape == (40, 14)
    np.testing.assert_array_equal(exact, packed)
    np.testing.assert_array_equal(exact, np.broadcast_to(target, exact.shape))
