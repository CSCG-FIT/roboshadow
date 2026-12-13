"""Task configuration: ``sim_exam/tasks/<id>/task.yaml``.

A task.yaml holds what a task is made of as data rather than logic: its name
and capabilities, one setting or the L1-L3 level table, the physics settings (a shared
profile from ``core/physics_profiles.yaml`` plus overrides) and the
``layout`` values its ``build()`` reads (positions, sizes, counts, templates,
speeds, randomisation ranges). Randomisation, geometry generation, mechanisms
and scoring stay in Python; values derived from configured ones (e.g. P3's
clutch preload from its hold force) are derived there too.

Key suffixes give units: ``_m``, ``_mm``, ``_deg``, ``_rad``, ``_s``,
``_ms``, ``_n``, ``_kg``, ``_rpm``, ``_mps``. ``tolerance_deg`` is converted
with ``numpy.deg2rad`` exactly as the code did before, so scenes stay
bit-identical. See docs/task-config.md.
"""

from __future__ import annotations

import copy
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from sim_exam.tasks import Level, TaskDefinition

PROFILES = Path(__file__).resolve().parents[1] / "core" / "physics_profiles.yaml"
TASK_KEYS = {
    "id",
    "source_id",
    "name",
    "capabilities",
    "benchmark",
    "physics",
    "params",
    "levels",
    "setting",
    "layout",
}
LEVEL_KEYS = {
    "label",
    "tolerance_m",
    "tolerance_deg",
    "tolerance_rad",
    "timeout_s",
    "bonus_s",
    "time_mode",
    "substep_ms",
    "max_retry",
    "quality_weight",
    "goal_mode",
    "physics",
    "params",
    "layout",
}
SETTING_KEYS = (LEVEL_KEYS - {"label"}) | {"name"}
# PyYAML reads 5e-05 (no decimal point) as text; numbers must be written 5.0e-05.
NUMBER_TEXT = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")
OPTIONAL_LEVEL_FIELDS = (
    "time_mode",
    "substep_ms",
    "max_retry",
    "quality_weight",
    "goal_mode",
)


class _TaskLoader(yaml.SafeLoader):
    # Planning SDKs may extend SafeLoader's global float rules at import time.
    # Task spelling and validation must keep the unmodified YAML 1.1 rules.
    yaml_implicit_resolvers = copy.deepcopy(
        yaml.resolver.Resolver.yaml_implicit_resolvers
    )


def merge(base: dict, override: dict) -> dict:
    """Deep merge: nested dicts merge, other values replace, ``None`` deletes."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if value is None:
            result.pop(key, None)
        elif isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


@lru_cache(maxsize=1)
def _profiles() -> dict:
    return yaml.load(PROFILES.read_text(encoding="utf-8"), Loader=_TaskLoader)


def physics_params(spec: dict | None) -> dict:
    """``{"profile": name, **overrides}`` -> physics parameters."""
    if not spec:
        return {}
    spec = dict(spec)
    profile = spec.pop("profile", None)
    if profile is not None and profile not in _profiles():
        raise ValueError(f"Unknown physics profile {profile!r}")
    return merge(_profiles()[profile] if profile else {}, spec)


@lru_cache(maxsize=None)
def _load(path: Path) -> dict:
    config = yaml.load(path.read_text(encoding="utf-8"), Loader=_TaskLoader)
    _validate(config, path)
    return config


def source_id(task: str) -> str:
    """ID a task's random streams and published assets were made under.

    ``source_id`` in its task.yaml (the former ID of a renumbered task), else the ID.
    """
    path = Path(__file__).resolve().parent / task.lower() / "task.yaml"
    return _load(path).get("source_id", task) if path.exists() else task


def load(package_file: str) -> dict:
    """The task.yaml next to a task package's ``__init__.py`` (a fresh copy)."""
    return copy.deepcopy(_load(Path(package_file).resolve().parent / "task.yaml"))


def _numbers_are_numbers(value, where):
    if isinstance(value, dict):
        for key, item in value.items():
            _numbers_are_numbers(item, f"{where}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _numbers_are_numbers(item, f"{where}[{index}]")
    elif isinstance(value, str) and NUMBER_TEXT.match(value):
        raise ValueError(f"{where}: {value!r} is text; write numbers like 5.0e-05")


def _validate(config: dict, path: Path) -> None:
    if not isinstance(config, dict):
        raise ValueError(f"{path}: task configuration must be a mapping")
    _numbers_are_numbers(config, str(path))
    unknown = set(config) - TASK_KEYS
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    if ("setting" in config) == ("levels" in config):
        raise ValueError(f"{path}: give exactly one of setting or levels")
    single = "setting" in config
    if single:
        if not isinstance(config["setting"], dict):
            raise ValueError(f"{path}: setting must be a mapping")
    elif (
        not isinstance(config["levels"], dict)
        or any(type(key) is not int for key in config["levels"])
        or sorted(config["levels"]) != [1, 2, 3]
    ):
        raise ValueError(f"{path}: levels must be 1, 2 and 3")
    for number, spec in _specs(config).items():
        where = f"{path} setting" if single else f"{path} L{number}"
        if not isinstance(spec, dict):
            raise ValueError(f"{where}: configuration must be a mapping")
        unknown = set(spec) - (SETTING_KEYS if single else LEVEL_KEYS)
        if unknown:
            raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
        missing = {
            "name" if single else "label",
            "tolerance_m",
            "timeout_s",
            "bonus_s",
        } - set(spec)
        if missing:
            raise ValueError(f"{where}: missing {sorted(missing)}")
        if single and (not isinstance(spec["name"], str) or not spec["name"].strip()):
            raise ValueError(f"{where}: name must be a nonempty string")
        if ("tolerance_deg" in spec) == ("tolerance_rad" in spec):
            raise ValueError(
                f"{where}: give exactly one of tolerance_deg, tolerance_rad"
            )


def _specs(config):
    return {1: config["setting"]} if "setting" in config else config["levels"]


def level_layout(config: dict, level: int) -> dict:
    """Shared ``layout`` merged with the selected setting's own ``layout``."""
    return merge(config.get("layout") or {}, _specs(config)[level].get("layout") or {})


def levels(config: dict, derive=None) -> dict[int, Level]:
    """``Level`` objects for L1-L3, or the sole internal key 1 of a setting.

    ``derive(number, params)`` may return extra parameters computed from the
    configured ones; they are added to the level's params.
    """
    result = {}
    for number, spec in sorted(_specs(config).items()):
        rotation = (
            float(np.deg2rad(spec["tolerance_deg"]))
            if "tolerance_deg" in spec
            else spec["tolerance_rad"]
        )
        physics = merge(config.get("physics") or {}, spec.get("physics") or {})
        params = merge(
            physics_params(physics),
            merge(config.get("params") or {}, spec.get("params") or {}),
        )
        if derive is not None:
            params.update(derive(number, params))
        result[number] = Level(
            spec["name"] if "setting" in config else spec["label"],
            spec["tolerance_m"],
            rotation,
            spec["timeout_s"],
            spec["bonus_s"],
            params=params,
            **{key: spec[key] for key in OPTIONAL_LEVEL_FIELDS if key in spec},
        )
    return result


def definition(config: dict, *, derive=None, **callbacks) -> TaskDefinition:
    """The task's ``TaskDefinition`` from its task.yaml and Python callbacks."""
    return TaskDefinition(
        id=config["id"],
        name=config["name"],
        capabilities=tuple(config["capabilities"]),
        levels=levels(config, derive),
        benchmark=config.get("benchmark", True),
        single_setting="setting" in config,
        **callbacks,
    )
