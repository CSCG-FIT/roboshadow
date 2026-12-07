"""Doing nothing earns nothing: the initial state held until the time limit
achieves no checkpoint on any benchmark task and level.

"Did no harm" checkpoints (other pieces undisturbed, look-alikes left out,
items left on the table, doors closed) hold in the untouched scene, so each
must require main-task progress; the zero-action reference run exposed eight
levels that paid for doing nothing.
"""

import json

from sim_exam.core.reward import RewardEvaluator
from sim_exam.core.state import initial_state
from sim_exam.tasks import registry, task_mechanisms
from tests.scene_cache import generate_scene


def initial_mechanisms(scene):
    """Snapshots of the task mechanisms before any physics step. A mechanism
    that can only report from a running environment is left out."""
    snapshots = {}
    for mechanism in task_mechanisms(scene):
        try:
            snapshots[mechanism.name] = mechanism.snapshot()
        except AttributeError:
            continue
    return snapshots


def test_untouched_scene_scores_zero_at_timeout():
    for task in sorted((i for (i, t) in registry().items() if t.benchmark)):
        for level in registry()[task].levels:
            scene = generate_scene(task, level, 0, variant=0)
            ev = RewardEvaluator(scene)
            state = initial_state(scene)
            state["mechanisms"] = initial_mechanisms(scene)
            ev.observe(state)
            state["time"] = float(scene.config["limits"]["timeout_s"])
            report = ev.observe(state)
            assert json.loads(json.dumps(report, allow_nan=False))["task"] == task
            assert report["termination_reason"] == "timeout"
            achieved = [
                c["id"] for c in report["checkpoints"] if c["achieved_at"] is not None
            ]
            assert achieved == [], f"L{level}"
            assert report["P"] == 0, f"L{level}"
            assert report["Score"] <= 0, f"L{level}"
