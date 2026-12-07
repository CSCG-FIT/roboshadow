"""task.yaml files: profiles, overrides, validation and the generated snapshots."""

import re

import pytest
import yaml

from sim_exam.tasks import config, registry
from sim_exam.tasks.snapshot import task_folder


def test_merge_is_deep_and_null_deletes():
    base = {"a": 1, "nested": {"x": 1, "y": 2}, "gone": 3}
    merged = config.merge(base, {"nested": {"y": 5}, "gone": None, "b": [1]})
    assert merged == {"a": 1, "nested": {"x": 1, "y": 5}, "b": [1]}
    assert base == {"a": 1, "nested": {"x": 1, "y": 2}, "gone": 3}


def test_profile_plus_overrides():
    params = config.physics_params(
        {
            "profile": "mujoco",
            "mujoco_native_contacts": None,
            "robot_contact": {"stiffness": 3000},
        }
    )
    assert params["physics_solver"] == "mujoco"
    assert "mujoco_native_contacts" not in params
    assert params["robot_contact"] == {"stiffness": 3000}
    with pytest.raises(ValueError, match="Unknown physics profile"):
        config.physics_params({"profile": "missing"})


LEVEL = "{label: L, tolerance_m: 0.01, tolerance_deg: 5, timeout_s: 60, bonus_s: 30.0}"


@pytest.mark.parametrize(
    "text, message",
    [
        (f"id: X\nlevels: {{1: {LEVEL}, 2: {LEVEL}}}\n", "levels must be 1, 2 and 3"),
        (
            f"id: X\nlevels: {{1: {LEVEL}, 2: {LEVEL}, 3: {LEVEL}}}\nextra: 1\n",
            "unknown keys",
        ),
        (
            "id: X\nlayout: {dt: 5e-05}\n"
            f"levels: {{1: {LEVEL}, 2: {LEVEL}, 3: {LEVEL}}}\n",
            "is text",
        ),
        (
            "id: X\nlevels: {1: {label: L, tolerance_m: 0.01, timeout_s: 60, "
            f"bonus_s: 30.0}}, 2: {LEVEL}, 3: {LEVEL}}}\n",
            "exactly one of tolerance_deg",
        ),
    ],
)
def test_invalid_task_files_are_rejected(tmp_path, text, message):
    (tmp_path / "task.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        config.load(str(tmp_path / "__init__.py"))


def test_task_number_validation_is_independent_of_global_yaml_resolvers(
    monkeypatch, tmp_path
):
    class ExternalLoader(yaml.SafeLoader):
        pass

    ExternalLoader.add_implicit_resolver(
        "tag:yaml.org,2002:float", re.compile(r"^5e-05$"), ["5"]
    )
    monkeypatch.setattr(yaml, "SafeLoader", ExternalLoader)
    assert isinstance(yaml.safe_load("dt: 5e-05")["dt"], float)
    (tmp_path / "task.yaml").write_text(
        "id: X\nlayout: {dt: 5e-05}\n"
        f"levels: {{1: {LEVEL}, 2: {LEVEL}, 3: {LEVEL}}}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="is text"):
        config.load(str(tmp_path / "__init__.py"))


def configured_tasks():
    return sorted(
        task for task in registry() if (task_folder(task) / "task.yaml").is_file()
    )


def test_levels_come_from_the_task_file():
    for task in configured_tasks():
        data = config.load(str(task_folder(task) / "__init__.py"))
        definition = registry()[task]
        assert definition.id == data["id"] and definition.name == data["name"]
        single = "setting" in data
        assert definition.single_setting is single, task
        specs = {1: data["setting"]} if single else data["levels"]
        for number, spec in specs.items():
            level = definition.levels[number]
            assert level.label == spec["name" if single else "label"], task
            assert level.timeout_s == spec["timeout_s"], task


def test_instructions_are_english():
    """Prompts are English; scene content in another script is quoted verbatim."""
    for task in configured_tasks():
        for path in sorted((task_folder(task) / "scenes").glob("*.yaml")):
            text = path.read_text(encoding="utf-8")
            instruction = yaml.safe_load(text)["instruction"]
            unquoted = re.sub(r'"[^"]*"', "", instruction)
            assert unquoted.isascii(), f"{task}/{path.name}: {instruction}"
            assert len(instruction.split()) >= 12, f"{task}/{path.name}: {instruction}"
