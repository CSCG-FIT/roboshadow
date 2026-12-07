"""Replay recorded actions in fresh physics, with the current code.

Source body poses are never assigned to physics. The current code regenerates
the source's scene, whose ``scene_hash`` must equal the recorded one (the
physical scene is unchanged; otherwise the source is stale and is refused).
Only that scene and the actual 14D actions enter PhysicsEnvironment, so the
level config (physics, control, tolerances, limits), goal and scoring are the
current ones: a replay re-scores the recorded actions under the current goal
and config. This is an action replay audit, not a new policy run;
provenance and replayed/settling counts are explicit.

After the recorded actions the scene settles for ``hold_s`` seconds: the last
action is repeated, except that a ``delta_tcp`` settling step moves neither
arm (zero deltas) and keeps the last jaw openings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from sim_exam.core.physics import PhysicsEnvironment
from sim_exam.core.scene import recorded_scene_hash
from sim_exam.episodes import provenance as run_provenance
from sim_exam.episodes.policy_episode import ACTION_MODES, PolicyEpisode
from sim_exam.io import atomic_json
from sim_exam.tasks import UnknownGoalVariant, generate_scene


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_actions(source, action_source="trace"):
    if action_source not in {"trace", "npz"}:
        raise ValueError("Action source must be trace or npz")
    with np.load(source / "actions.npz", allow_pickle=False) as data:
        if str(data["schema"].item()) != "sim_exam.actions.v1":
            raise ValueError("Unsupported source action schema")
        mode = str(data["action_mode"].item()) if "action_mode" in data else "delta_tcp"
        if mode not in ACTION_MODES:
            raise ValueError("Unsupported source action mode")
        frequency = float(data["policy_hz"])
        if not math.isfinite(frequency) or frequency <= 0:
            raise ValueError("Expected a finite positive action frequency")
        if mode == "delta_tcp" and frequency != 10:
            raise ValueError("Expected the benchmark 10 Hz action stream")
        packed = np.array(data["actions"], copy=True)
    if packed.ndim != 2 or packed.shape[1] != 14 or not np.isfinite(packed).all():
        raise ValueError("Expected finite N x 14 actions")
    rows = []
    with (source / "trace.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("action") is not None:
                rows.append(
                    {
                        "action": row["action"],
                        "stage": row.get("stage", "recorded_action"),
                    }
                )
    exact = (
        np.asarray([row["action"] for row in rows], dtype=np.float64)
        if rows
        else np.empty((0, 14), dtype=np.float64)
    )
    if exact.shape != packed.shape or not np.isfinite(exact).all():
        raise ValueError("Trace and NPZ action counts/shapes differ")
    if not np.array_equal(exact.astype(packed.dtype), packed):
        raise ValueError("Trace and NPZ describe different actions")
    return (exact if action_source == "trace" else packed), [
        row["stage"] for row in rows
    ]


def replay_scene(source):
    """The scene a replay of ``source`` runs in, and which hashes changed.

    The current code regenerates the source's scene. A source whose physical
    scene changed (``scene_hash``) is refused: its actions belong to another
    scene. The second value names the other hashes (``goal_hash``,
    ``config_hash``) that differ from the recorded ones.
    """
    recorded = json.loads((source / "scene.json").read_text())
    try:
        scene = generate_scene(
            recorded["task"],
            recorded["level"],
            recorded["seed"],
            split=recorded["split"],
            variant=recorded["selected_goal"],
        )
    except UnknownGoalVariant:
        setting = (
            recorded["task"]
            if recorded["config"].get("single_setting", False)
            else f"{recorded['task']} L{recorded['level']}"
        )
        raise ValueError(
            f"{setting} no longer has goal variant "
            f"{recorded['selected_goal']}; run the policy again"
        ) from None
    current = scene.to_dict()
    if current["scene_hash"] != recorded_scene_hash(recorded):
        raise ValueError(
            "The physical scene changed (scene_hash "
            f"{str(recorded.get('scene_hash'))[:12]} recorded, "
            f"{current['scene_hash'][:12]} now); run the policy again"
        )
    changed = [
        key for key in ("goal_hash", "config_hash") if current[key] != recorded.get(key)
    ]
    return scene, changed


def provenance_for(source, action_source):
    actions, _ = read_actions(source, action_source)
    with np.load(source / "actions.npz", allow_pickle=False) as packed:
        packed_dtype = str(packed["actions"].dtype)
    return {
        "source_episode": str(source.resolve()),
        "action_source": "trace.jsonl original float64, verified against NPZ"
        if action_source == "trace"
        else "actions.npz values",
        "npz_consistency_check": {
            "passed": True,
            "comparison": "trace cast to NPZ dtype is exactly array_equal to NPZ",
            "npz_dtype": packed_dtype,
            "action_shape": list(actions.shape),
        },
        "source_sha256": {
            name: sha256(source / name)
            for name in [
                "scene.json",
                "program.json",
                "actions.npz",
                "trace.jsonl",
                "summary.json",
            ]
            if (source / name).is_file()
        },
        "initialization": "Fresh PhysicsEnvironment from the scene the current code generates, with the recorded scene_hash; no state restoration",
        "evaluator": "Current level config, goal, task registry and RewardEvaluator",
        "physics_actions": "Only environment 14D action steps; final settling keeps the last command (zero arm deltas for delta_tcp)",
    }


def settling_action(last, mode):
    """The command that holds the arms after ``last``, in action mode ``mode``.

    Absolute modes repeat ``last``; a ``delta_tcp`` delta would keep moving the
    arm, so its settling step has zero arm deltas and the same jaw openings.
    """
    action = np.array(last, dtype=float)
    if mode == "delta_tcp":
        action[0:6] = 0
        action[7:13] = 0
    return action


def replay(
    source,
    output,
    *,
    action_source="trace",
    device="cuda:0",
    hold_s=2.5,
):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output:
        raise ValueError("Replay output must differ from source episode")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Replay output must be empty; the source is never overwritten")
    if not math.isfinite(hold_s) or hold_s < 0 or hold_s > 2.5:
        raise ValueError("Settling must be between 0 and 2.5 seconds")
    with np.load(source / "actions.npz", allow_pickle=False) as packed:
        mode = str(packed["action_mode"]) if "action_mode" in packed else "delta_tcp"
        frequency = float(packed["policy_hz"])
        sample_frequency = (
            float(packed["sample_hz"]) if "sample_hz" in packed else frequency
        )
        arm_gate = (
            float(packed["arm_gate_clearance_m"])
            if "arm_gate_clearance_m" in packed
            else None
        )
        table_gate = (
            float(packed["table_gate_clearance_m"])
            if "table_gate_clearance_m" in packed
            else None
        )
    actions, _ = read_actions(source, action_source)
    scene, changed_hashes = replay_scene(source)
    # Provenance like a run (code, solver, assets), plus the replay audit fields.
    provenance = run_provenance.collect(
        task=scene.task,
        level=scene.level,
        seed=scene.seed,
        variant=scene.selected_goal,
        split=scene.split,
        policy="replay",
        device=device,
        solver=None,
    )
    provenance.update(
        kind="replay",
        command=["python", "-m", "sim_exam", "replay", str(source)],
        source_changed_hashes=changed_hashes,
        **provenance_for(source, action_source),
    )
    with PhysicsEnvironment(scene, device=device) as env:
        episode = PolicyEpisode(
            env,
            output,
            frequency=frequency,
            sample_frequency=sample_frequency,
            policy_id="action-replay",
            action_mode=mode,
            preview_period_s=0,
            arm_gate=arm_gate,
            table_gate=table_gate,
        )
        atomic_json(output / "provenance.json", provenance)
        status, error = "failed", None
        try:
            for action in actions:
                if episode.finished:
                    break
                episode.act(action)
            settle = settling_action(actions[-1], mode) if len(actions) else None
            for _ in range(round(hold_s * frequency)):
                if episode.finished or settle is None:
                    break
                episode.act(settle, source="wait")
            status = "success" if episode.report["SR"] else "failed"
        except KeyboardInterrupt:
            status, error = "interrupted", "Replay interrupted"
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        return episode.save_result(
            status=status,
            error=error,
            execution_mode="physical_action_replay",
            source_provenance=provenance,
            source_action_count=len(actions),
            replayed_source_action_count=min(len(actions), len(episode.actions)),
            settling_action_count=max(0, len(episode.actions) - len(actions)),
        )


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m sim_exam replay", description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--action-source", choices=["trace", "npz"], default="trace")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--hold-s", type=float, default=2.5)
    a = p.parse_args(argv)
    result = replay(
        a.source,
        a.output,
        action_source=a.action_source,
        device=a.device,
        hold_s=a.hold_s,
    )
    print(
        json.dumps(
            {
                k: result[k]
                for k in [
                    "status",
                    "error",
                    "action_count",
                    "settling_action_count",
                    "wall_time_s",
                ]
            }
        ),
        flush=True,
    )
    raise SystemExit(0 if result["status"] == "success" else 1)


if __name__ == "__main__":
    main()
