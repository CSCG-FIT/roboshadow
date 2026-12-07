"""Task registry: benchmark tasks and how their scenes are generated.

A task is a ``TaskDefinition``: one ungraded setting or three difficulty levels,
a ``build`` function that creates the initial scene with at least two
goal variants (or, where the level declares it, one rule objective or one
goal the scene itself determines), and optional mechanisms, predicates and
quality metrics. Register a task by adding its module to ``_MODULES``; see
``example/`` for a complete template.

Everything else (physics, cameras, reward, API, web preview) is generic and
only talks to tasks through this module.
"""

from __future__ import annotations

import copy
import importlib
import json
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.asset_files import scene_asset_files
from sim_exam.core.scene import Scene

_MODULES = (
    "p1",
    "p2",
    "p3",
    "p4",
    "d1",
    "d2",
    "d3",
    "d4",
    "s1",
    "s2",
    "s3",
    "s4",
    "m1",
    "m2",
    "t1",
    "t2",
    "t3",
    "b2",
    "r1",
    "r2",
    "r3",
    "r4",
    "r5",
    "r6",
    "r7",
    "r8",
    "r9",
    "example",
)
LEVELS = (1, 2, 3)
TIME_MODES = ("static", "dynamic")
# reference_variants: two or more goals for the same scene, told apart by the
# instruction or a printed card. rule_objective: one goal stated as a rule with
# no target poses (S1 L3). scene_objective: one goal that the scene itself
# determines (where the coaster is, the maze, the hidden ball, the defects).
GOAL_MODES = ("reference_variants", "rule_objective", "scene_objective")


class UnknownGoalVariant(ValueError):
    """The requested goal variant does not exist for this task level."""


@dataclass(frozen=True)
class Level:
    """Parameters shared by a difficulty level and an ungraded setting."""

    label: str
    tolerance_m: float
    tolerance_rad: float
    timeout_s: float
    bonus_s: float
    time_mode: str = "static"
    substep_ms: float = 2.0
    max_retry: int = 4
    quality_weight: float = 0.5
    params: dict = field(default_factory=dict)
    goal_mode: str = "reference_variants"


@dataclass(frozen=True)
class TaskDefinition:
    id: str
    name: str
    capabilities: tuple[str, ...]
    levels: dict[int, Level]
    build: Callable[[dict, int, str, np.random.Generator], Scene]
    """Create the initial scene for a level config, seed, asset split and RNG."""
    mechanisms: Callable[[Scene], list] = lambda scene: []
    predicates: dict[str, Callable] = field(default_factory=dict)
    metrics: dict[str, Callable] = field(default_factory=dict)
    quality_settled: dict[str, Callable] = field(default_factory=dict)
    """Per metric, ``(ev, state) -> bool``: once no checkpoint can change, Q cannot rise."""
    benchmark: bool = True
    """False for examples and fixtures that are not part of the benchmark."""
    finalize_scene: Callable[[Scene], Scene] = lambda scene: scene
    """Resolve goal-dependent static cues after variant selection, before validation."""
    deadline: Callable[[Scene, dict], float | None] | None = None
    """Optional measured-state deadline; None from a callback means not yet armed."""
    time_budget: Callable[[Scene], float | None] | None = None
    """Seconds at the end of timeout_s that are the robot's own work (default all
    of it); only their last part is scored late. None: Q scores time itself."""
    completion_released_bodies: tuple[str, ...] = ()
    """Bodies intentionally released by success; their later drops remain recorded."""
    single_setting: bool = False
    """One ungraded setting, represented internally by the sole key 1."""


_REGISTRY: dict[str, TaskDefinition] | None = None


def registry() -> dict[str, TaskDefinition]:
    global _REGISTRY
    if _REGISTRY is None:
        tasks = {}
        for name in _MODULES:
            task = importlib.import_module(f"{__name__}.{name}").TASK
            if task.id in tasks:
                raise ValueError(f"Duplicate task id: {task.id}")
            if not isinstance(task.single_setting, bool):
                raise ValueError("single_setting must be a boolean")
            expected = {1} if task.single_setting else set(LEVELS)
            if set(task.levels) != expected:
                requirement = "one setting" if task.single_setting else "levels L1-L3"
                raise ValueError(f"{task.id} must define {requirement}")
            tasks[task.id] = task
        _REGISTRY = tasks
    return _REGISTRY


def get_task(identity: str) -> TaskDefinition:
    try:
        return registry()[identity]
    except KeyError:
        raise ValueError(f"Unknown task: {identity}") from None


def task_catalog():
    return [
        {
            "id": task.id,
            "name": task.name,
            "capabilities": list(task.capabilities),
            "benchmark": task.benchmark,
            "single_setting": task.single_setting,
            **(
                {
                    "setting": {
                        "name": task.levels[1].label,
                        "tolerance_m": task.levels[1].tolerance_m,
                        "timeout_s": task.levels[1].timeout_s,
                        "time_mode": task.levels[1].time_mode,
                    }
                }
                if task.single_setting
                else {
                    "levels": [
                        {
                            "level": number,
                            "label": level.label,
                            "tolerance_m": level.tolerance_m,
                            "timeout_s": level.timeout_s,
                            "time_mode": level.time_mode,
                        }
                        for number, level in sorted(task.levels.items())
                    ]
                }
            ),
        }
        for task in registry().values()
    ]


def level_config(identity: str, number: int) -> dict:
    """The serializable level config stored in ``Scene.config``."""
    from sim_exam.core.control import control_defaults

    task = get_task(identity)
    if number not in task.levels:
        if task.single_setting:
            raise ValueError(f"{identity} has one setting and no difficulty levels")
        raise ValueError("Difficulty must be L1-L3")
    level = task.levels[number]
    if level.goal_mode not in GOAL_MODES:
        raise ValueError(f"goal_mode must be one of {GOAL_MODES}")
    if level.time_mode not in TIME_MODES:
        raise ValueError(f"time_mode must be one of {TIME_MODES}")
    if not (0 < level.tolerance_m < 1 and 0 < level.tolerance_rad < 1):
        raise ValueError("Tolerances must be positive and below one")
    if min(level.timeout_s, level.bonus_s, level.substep_ms, level.max_retry) <= 0:
        raise ValueError(
            "Timeout, bonus time, substep and retry budget must be positive"
        )
    result = {
        "id": task.id,
        "name": task.name,
        "level": number,
        "label": level.label,
        "time_mode": level.time_mode,
        "tolerance": {
            "position_m": level.tolerance_m,
            "rotation_rad": level.tolerance_rad,
        },
        "limits": {
            "timeout_s": level.timeout_s,
            "bonus_s": level.bonus_s,
            "substep_ms": level.substep_ms,
            "max_retry": level.max_retry,
        },
        "quality_weight": level.quality_weight,
        "params": copy.deepcopy(level.params),
        "control": control_defaults(),
    }
    if level.goal_mode != "reference_variants":
        result["goal_mode"] = level.goal_mode
    if task.single_setting:
        result["single_setting"] = True
    return result


def generate_scene(identity, level=1, seed=0, *, split="test", variant=None) -> Scene:
    """Build and validate a task scene; ``variant`` selects the goal."""
    if split not in {"train", "test"}:
        raise ValueError("split must be train or test")
    config = level_config(identity, level)
    scene = get_task(identity).build(config, seed, split, np.random.default_rng(seed))
    rng = np.random.default_rng([seed, 1])
    scene.selected_goal = (
        int(rng.integers(len(scene.goals))) if variant is None else variant
    )
    if not 0 <= scene.selected_goal < len(scene.goals):
        location = (
            identity if get_task(identity).single_setting else f"{identity} L{level}"
        )
        raise UnknownGoalVariant(
            f"{location} has {len(scene.goals)} goal variant(s), "
            f"not variant {scene.selected_goal}"
        )
    scene = validate_scene(get_task(identity).finalize_scene(scene))
    scene.asset_files = scene_asset_files(scene)
    return scene


def task_mechanisms(scene: Scene):
    return get_task(scene.task).mechanisms(scene) if scene.task in registry() else []


def task_predicates(scene: Scene):
    return get_task(scene.task).predicates if scene.task in registry() else {}


def task_metrics(scene: Scene):
    return get_task(scene.task).metrics if scene.task in registry() else {}


def task_quality_settled(scene: Scene):
    return get_task(scene.task).quality_settled if scene.task in registry() else {}


def task_deadline(scene: Scene):
    return get_task(scene.task).deadline if scene.task in registry() else None


def task_time_budget(scene: Scene):
    """The robot's own seconds at the end of ``timeout_s``; None: no time factor."""
    budget = get_task(scene.task).time_budget if scene.task in registry() else None
    return scene.config["limits"]["timeout_s"] if budget is None else budget(scene)


def task_completion_released_bodies(scene: Scene):
    """Expected released objects during ungraded recording after task success."""
    return (
        get_task(scene.task).completion_released_bodies
        if scene.task in registry()
        else ()
    )


def _min_angle_to_work_cameras(view, cameras):
    rotation = Rotation.from_matrix(np.array(view["camera_to_world"])[:3, :3])
    direction = np.array(view["camera_to_world"])[:3, 2]
    angles = []
    for camera in cameras:
        matrix = np.array(camera["camera_to_world"])
        angles.append(
            (rotation.inv() * Rotation.from_matrix(matrix[:3, :3])).magnitude()
        )
        angles.append(np.arccos(np.clip(direction @ matrix[:3, 2], -1, 1)))
    return min(angles, default=np.pi)


def validate_scene(scene: Scene) -> Scene:
    """Reject scenes that break the anti-shortcut rules of spec v0.3 section 1.4."""
    mode = scene.config.get("goal_mode", "reference_variants")
    if mode == "rule_objective" and (
        len(scene.goals) != 1
        or not scene.goals[0].get("rule_objective")
        or scene.goals[0].get("targets")
    ):
        raise ValueError(
            "Rule objectives require one unsolved goal with no target poses"
        )
    if mode == "scene_objective" and (
        len(scene.goals) != 1 or scene.goals[0].get("rule_objective")
    ):
        raise ValueError("Scene objectives require exactly one goal")
    if mode == "reference_variants" and len(scene.goals) < 2:
        raise ValueError("At least two goal variants are required")
    body_ids = {b["id"] for b in scene.bodies}
    signatures = set()
    for goal in scene.goals:
        checkpoints = goal["checkpoints"]
        ids = [c["id"] for c in checkpoints]
        if not checkpoints or not np.isclose(
            sum(c["weight"] for c in checkpoints), 1, atol=1e-9
        ):
            raise ValueError("Checkpoint weights must sum to one")
        if len(ids) != len(set(ids)) or any(c["weight"] <= 0 for c in checkpoints):
            raise ValueError("Checkpoint IDs must be unique and weights positive")
        resolved, pending = set(), set(ids)
        while pending:
            ready = {
                c["id"]
                for c in checkpoints
                if c["id"] in pending and set(c.get("requires", [])) <= resolved
            }
            if not ready:
                raise ValueError("Checkpoint prerequisites are unknown or cyclic")
            resolved |= ready
            pending -= ready
        for view in goal["views"]:
            if not view.get("diagram") and _min_angle_to_work_cameras(
                view, scene.cameras
            ) <= np.deg2rad(30):
                raise ValueError(
                    "Reference views must differ from work cameras by > 30 deg"
                )
        if any(t["body"] not in body_ids for t in goal.get("targets", [])):
            raise ValueError("Goal references an unknown body")
        # Variants that differ only in the order of their checkpoints (P2 L3,
        # read from the printed card) are different goals.
        signatures.add(
            json.dumps(
                {k: goal.get(k) for k in ("targets", "instruction", "checkpoints")},
                sort_keys=True,
            )
        )
    if len(signatures) != len(scene.goals):
        raise ValueError("Goal variants must actually differ")
    for body in scene.bodies:
        if scene.assets[body["asset_id"]]["pool"] not in {"fixture", scene.split}:
            raise ValueError("Train and test asset pools must not mix")
        if not np.isfinite(body["position"] + body["quaternion"]).all():
            raise ValueError("Nonfinite body pose")
        if not np.isclose(np.linalg.norm(body["quaternion"]), 1, atol=1e-6):
            raise ValueError("Body quaternions must be normalized")
    return scene
