"""Measure warmed passive env.step throughput without changing scene physics.

Run this same script under the baseline and candidate PYTHONPATH. Output is a
fresh run directory, never evidence of task success. GPU contention should be
controlled externally; repeat the comparison in alternating order.
"""

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
import warp as wp

import solver
from sim_exam import generate_scene
from sim_exam.core.physics import PhysicsEnvironment
from sim_exam.episodes.provenance import repository
from sim_exam.paths import REPO_ROOT, asset_release, asset_root


def throughput(samples, steps):
    """Use measured simulation progress, excluding initialization and warmup."""
    if not samples or any(
        not np.isfinite(s[key]) or s[key] <= 0
        for s in samples
        for key in ("wall_seconds", "simulation_seconds", "physics_frames")
    ):
        raise ValueError("Benchmark samples must have finite, positive progress")
    return {
        "median_step_ms": float(np.median([s["wall_seconds"] for s in samples]))
        * 1000
        / steps,
        "control_steps_per_second": float(
            np.median([steps / s["wall_seconds"] for s in samples])
        ),
        "physics_frames_per_second": float(
            np.median([s["physics_frames"] / s["wall_seconds"] for s in samples])
        ),
        "realtime_factor": float(
            np.median([s["simulation_seconds"] / s["wall_seconds"] for s in samples])
        ),
    }


def simulation_progress(before, after, dt):
    """runtime.frame counts step() calls, not the substeps within each call."""
    elapsed = after["time"] - before["time"]
    substeps = elapsed / dt
    if not np.isfinite(substeps) or not np.isclose(substeps, round(substeps)):
        raise ValueError("Simulation progress is not an integral number of substeps")
    return {
        "simulation_seconds": elapsed,
        "physics_frames": round(substeps),
        "runtime_frames": after["physics_frame"] - before["physics_frame"],
    }


def validate_state(state):
    """Reject invalid rigid states; task success is deliberately not assessed."""
    for label, body in state["bodies"].items():
        for key in ("position", "quaternion", "linear_velocity", "angular_velocity"):
            if not np.isfinite(body[key]).all():
                raise ValueError(f"Non-finite body state: {label}.{key}")
    if not np.isfinite(state["peak_contact_force"]):
        raise ValueError("Non-finite contact force")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="S1")
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.steps, args.warmup, args.repeats) <= 0:
        parser.error("steps, warmup and repeats must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    scene = generate_scene(args.task, args.level, args.seed)
    record = {
        "kind": "passive_runtime_benchmark",
        "scene_hash": scene.scene_hash,
        "config_hash": scene.config_hash,
        "settings": vars(args) | {"output": str(args.output)},
        "code": repository(REPO_ROOT),
        "solver": repository(Path(solver.__file__).resolve().parents[1]),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("warp-lang", "newton", "mujoco-warp", "mujoco", "numpy")
        },
        "python": platform.python_version(),
        "solver_path": str(Path(solver.__file__).resolve()),
        "assets": {"release": asset_release(), "root": str(asset_root().resolve())},
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,driver_version,utilization.gpu",
                "--format=csv",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout,
        "wall_seconds": [],
        "samples": [],
        "status": "running",
    }
    try:
        start = time.perf_counter()
        with PhysicsEnvironment(scene, device=args.device) as env:
            wp.synchronize_device(env.model.device)
            record["initialization_seconds"] = time.perf_counter() - start
            record["backend"] = env.metadata
            record["model"] = {
                name: int(getattr(env.model, name))
                for name in ("body_count", "shape_count", "particle_count")
            }
            start = time.perf_counter()
            for _ in range(args.warmup):
                state = env.step()
            wp.synchronize_device(env.model.device)
            record["warmup_seconds"] = time.perf_counter() - start
            validate_state(state)
            for _ in range(args.repeats):
                initial_state = state
                wp.synchronize_device(env.model.device)
                start = time.perf_counter()
                for _ in range(args.steps):
                    state = env.step()
                wp.synchronize_device(env.model.device)
                elapsed = time.perf_counter() - start
                record["wall_seconds"].append(elapsed)
                record["samples"].append(
                    {"wall_seconds": elapsed}
                    | simulation_progress(initial_state, state, env.dt)
                )
                validate_state(state)
            record["final_state"] = state
        record.update(throughput(record["samples"], args.steps))
        record["status"] = "ok"
    except Exception:
        record["status"] = "failed"
        record["error"] = traceback.format_exc()
        raise
    finally:
        (args.output / "benchmark.json").write_text(json.dumps(record, indent=2) + "\n")
    print(
        json.dumps(
            {k: record[k] for k in ("scene_hash", "wall_seconds", "median_step_ms")}
        )
    )


if __name__ == "__main__":
    main()
