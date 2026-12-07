"""``python -m sim_exam run``: policy modules, argument checks, camera resizing."""

import importlib
import json
import re
import sys

import numpy as np
import pytest

from sim_exam.episodes import run as cli


@pytest.fixture
def policy_module(tmp_path, monkeypatch):
    """Write importable policy modules; they are forgotten after the test."""
    monkeypatch.syspath_prepend(str(tmp_path))
    written = []

    def write(name, source):
        (tmp_path / f"{name}.py").write_text(source)
        written.append(name)
        sys.modules.pop(name, None)
        importlib.invalidate_caches()
        return name

    yield write
    for name in written:
        sys.modules.pop(name, None)


@pytest.mark.parametrize(
    "name, source, message",
    [
        ("missing_policy_module", None, "No policy module"),
        ("missing_package.policy", None, "No policy module"),
        ("constant_policy", "VALUE = 1\n", r"does not define make_policy\(task\)"),
        (
            "mode_policy",
            "make_policy = print\nACTION_MODE = 'velocity'\n",
            "ACTION_MODE must be one of joint, joint_sample, tcp, delta_tcp",
        ),
        (
            "rate_policy",
            "make_policy = print\nFREQUENCY = 2.5\n",
            "FREQUENCY must be a positive integer",
        ),
        (
            "zero_rate_policy",
            "make_policy = print\nFREQUENCY = 0\n",
            "FREQUENCY must be a positive integer",
        ),
    ],
)
def test_bad_policy_module_is_refused_before_anything_is_written(
    tmp_path, policy_module, capsys, name, source, message
):
    if source is not None:
        policy_module(name, source)
    output = tmp_path / "episode"
    with pytest.raises(SystemExit) as end:
        cli.main(["example", "--policy", name, "--output", str(output)])
    assert end.value.code == 2 and not output.exists()
    assert re.search(message, capsys.readouterr().err)


def test_missing_dependency_of_a_policy_module_is_not_hidden(policy_module):
    name = policy_module("needy_policy", "import no_such_dependency_xyz\n")
    with pytest.raises(ModuleNotFoundError, match="no_such_dependency_xyz"):
        cli.load_policy(name)


@pytest.mark.parametrize(
    "arguments, message",
    [
        (["R3", "--level", "2"], "R3 has one setting and no difficulty levels"),
        (["example", "--max-steps", "0"], "--max-steps must be positive"),
        (["example", "--device", "cpu"], "Physics runs on CUDA"),
        (
            ["example", "--policy", "delta_policy"],
            r"delta_policy.FREQUENCY 20: a delta_tcp action lasts exactly 0.1 s",
        ),
    ],
)
def test_invalid_settings_are_refused_before_anything_is_written(
    tmp_path, policy_module, capsys, arguments, message
):
    policy_module("hold_still", "make_policy = print\n")
    policy_module(
        "delta_policy",
        "make_policy = print\nACTION_MODE = 'delta_tcp'\nFREQUENCY = 20\n",
    )
    output = tmp_path / "episode"
    if "--policy" not in arguments:
        arguments = [*arguments, "--policy", "hold_still"]
    with pytest.raises(SystemExit) as end:
        cli.main([*arguments, "--output", str(output)])
    assert end.value.code == 2 and not output.exists()
    assert re.search(message, capsys.readouterr().err)


def test_existing_episode_is_not_overwritten(tmp_path, policy_module):
    policy_module("hold_still", "make_policy = print\n")
    record = tmp_path / "episode" / "scene.json"
    record.parent.mkdir()
    record.write_text("existing experiment")
    with pytest.raises(SystemExit) as end:
        cli.main(["P1", "--policy", "hold_still", "--output", str(record.parent)])
    assert end.value.code == 2 and record.read_text() == "existing experiment"


def test_make_policy_receives_the_task_before_physics_starts(
    tmp_path, monkeypatch, policy_module
):
    from sim_exam.core import physics

    policy_module(
        "recording_policy",
        "TASKS = []\n"
        "ACTION_MODE = 'tcp'\n"
        "FREQUENCY = 25\n"
        "def make_policy(task):\n"
        "    TASKS.append(task)\n"
        "    return lambda observation: None\n",
    )

    class Stop(Exception):
        pass

    def no_physics(scene, **kwargs):
        raise Stop

    monkeypatch.setattr(physics, "PhysicsEnvironment", no_physics)
    output = tmp_path / "episode"
    arguments = ["example", "--policy", "recording_policy", "--output", str(output)]
    with pytest.raises(Stop):
        cli.main([*arguments, "--level", "2", "--seed", "3", "--split", "train"])
    [task] = sys.modules["recording_policy"].TASKS
    instruction = task.pop("instruction")
    assert isinstance(instruction, str) and instruction
    assert task == {
        "task": "example",
        "level": 2,
        "seed": 3,
        "variant": 0,
        "split": "train",
        "action_mode": "tcp",
        "frequency": 25,
    }
    record = json.loads((output / "provenance.json").read_text())
    assert record["kind"] == "run"
    assert record["policy"]["module"] == "recording_policy"
    assert (record["policy"]["action_mode"], record["policy"]["action_hz"]) == (
        "tcp",
        25,
    )


def test_camera_size_crops_centre_and_scales_intrinsics():
    camera = {
        "id": "top",
        "width": 1280,
        "height": 720,
        "intrinsics": {"fx": 900.0, "fy": 906.0, "cx": 640.0, "cy": 366.0},
        "camera_to_world": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    }
    (same,) = cli.resized_cameras([camera], 640, 360)
    assert (same["width"], same["height"]) == (640, 360)
    assert same["intrinsics"] == {"fx": 450.0, "fy": 453.0, "cx": 320.0, "cy": 183.0}
    # 4:3 keeps the central 960x720 pixels, then scales by 2/3.
    (cropped,) = cli.resized_cameras([camera], 640, 480)
    assert (cropped["width"], cropped["height"]) == (640, 480)
    assert cropped["intrinsics"] == pytest.approx(
        {"fx": 600.0, "fy": 604.0, "cx": 320.0, "cy": 244.0}
    )
    assert cropped["camera_to_world"] == camera["camera_to_world"]
    assert camera["width"] == 1280
    with pytest.raises(ValueError):
        cli.resized_cameras([camera], 641, 480)


def test_example_hold_policy_repeats_its_first_observed_arm_state():
    module, mode, frequency = cli.load_policy("examples.hold_policy")
    policy = module.make_policy({"action_mode": mode, "frequency": frequency})
    first = {
        "joint_positions": np.arange(12, dtype=np.float32),
        "proprioception": np.r_[np.zeros(6), 0.04, np.zeros(6), -1e-6],
    }
    later = {key: value + 1 for key, value in first.items()}
    expected = [*range(6), 0.04, *range(6, 12), 0.0]
    np.testing.assert_allclose(policy(first), expected)
    np.testing.assert_allclose(policy(later), expected)
