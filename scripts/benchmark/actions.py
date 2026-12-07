"""Record controller knots once, then time simulation without planning or rendering.

This is a diagnostic, not a task-success report. Replay still executes each
recorded 14-D action through env.step from the recorded initial scene. Cached
knots replace IK only; no measured body pose is written into the simulation.
"""

import argparse
import hashlib
import io
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_recording(source):
    """Reject incomplete recordings, changed initial scenes and invalid knots."""
    source = Path(source)
    metadata = json.loads((source / "benchmark.json").read_text())
    if (
        metadata.get("status") != "ok"
        or metadata.get("kind") != "recorded_controller_simulation_diagnostic"
    ):
        raise ValueError("Controller recording did not complete")
    for name, key in [
        ("scene.json", "source_scene_sha256"),
        ("controller.npz", "trajectory_sha256"),
    ]:
        if digest(source / name) != metadata.get(key):
            raise ValueError(f"Controller recording checksum mismatch: {name}")
    with np.load(source / "controller.npz", allow_pickle=False) as archive:
        if archive["format_version"].item() != 1:
            raise ValueError("Unknown controller trajectory version")
        actions = archive["actions"].copy()
        points = archive["knots"].copy()
        joint_names = archive["joint_names"].tolist()
    diagnostics = json.loads((source / "controller.json").read_text())
    if (
        actions.ndim != 2
        or actions.shape[1] != 14
        or not len(actions)
        or points.shape != (len(actions), 21, 16)
        or not np.isfinite(actions).all()
        or not np.isfinite(points).all()
        or len(diagnostics) != len(actions)
    ):
        raise ValueError("Invalid controller recording")
    return actions, points, joint_names, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["record", "replay"])
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--linear-solver", choices=["direct", "block", "pcg"], default="block"
    )
    parser.add_argument("--solver-code", type=Path)
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    if args.steps is not None and args.steps <= 0:
        parser.error("steps must be positive")
    if args.solver_code:
        sys.path.insert(0, str(args.solver_code.resolve()))

    import warp as wp

    import solver
    from sim_exam.core.control import ArmController
    from sim_exam.core.physics import PhysicsEnvironment
    from sim_exam.core.scene import Scene
    from sim_exam.episodes.provenance import repository
    from sim_exam.io import atomic_bytes, atomic_json
    from sim_exam.paths import REPO_ROOT, asset_release

    code = repository(REPO_ROOT)
    solver_code = repository(Path(solver.__file__).resolve().parents[1])
    if any(
        item["dirty"] is not False or not item["commit"] for item in [code, solver_code]
    ):
        parser.error("Run diagnostics from committed, frozen code and solver checkouts")
    args.output.mkdir(parents=True, exist_ok=False)
    scene_source = args.source / "scene.json"
    scene = Scene.from_dict(json.loads(scene_source.read_text()))
    record = {
        "kind": "recorded_controller_simulation_diagnostic",
        "source": str(args.source.resolve()),
        "source_scene_sha256": digest(scene_source),
        "scene_hash": scene.scene_hash,
        "code": code,
        "solver": solver_code,
        "solver_path": solver.__file__,
        "asset_release": asset_release(),
        "status": "running",
        "steps": [],
    }
    contexts = []
    if args.mode == "replay":
        from mujoco_warp._src import solver as native

        create_context = native._create_solver_context

        def keep_context(*arguments, **keywords):
            context = create_context(*arguments, **keywords)
            contexts.append(context)
            return context

        native._create_solver_context = keep_context
        if args.linear_solver == "pcg":
            import solver.solvers.mujoco_block_solve as block
            from solver.solvers.mujoco_sparse_solve import enable_sparse_solve

            block.enable_block_solve = enable_sparse_solve
        scene.config["params"]["mujoco_block_solve"] = args.linear_solver != "direct"
        record["overrides"] = {"linear_solver": args.linear_solver}
        record["trajectory_sha256"] = digest(args.source / "controller.npz")
        actions, points, joint_names, diagnostics = load_recording(args.source)
        source_rows = diagnostics
    else:
        rows = [
            json.loads(line)
            for line in (args.source / "trace.jsonl").read_text().splitlines()
        ]
        source_rows = [row for row in rows if row.get("action") is not None]
        actions = np.asarray([row["action"] for row in source_rows], dtype=float)
        record["source_actions_sha256"] = digest(args.source / "trace.jsonl")
    if args.steps:
        if len(actions) < args.steps:
            raise ValueError("Requested more actions than recorded")
        actions = actions[: args.steps]
    try:
        start = time.perf_counter()
        with PhysicsEnvironment(scene) as env:
            controller = ArmController(env)
            env._controller = controller
            names = [
                f"{side}/joint{n}" for side in ["left", "right"] for n in range(1, 9)
            ]
            record["initialization_s"] = time.perf_counter() - start
            record["gpu_uuid"] = env.model.device.uuid
            record["gpu"] = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv"],
                check=True,
                text=True,
                capture_output=True,
            ).stdout
            if args.mode == "record":
                knots, details = [], []
                for index, action in enumerate(actions):
                    detail = controller.prepare(env, action)
                    knots.append(controller.points.copy())
                    details.append(
                        {"stage": source_rows[index]["stage"], "control": detail}
                    )
                    # Only update actuator targets to prepare the next command.
                    # This does not advance time or modify any body pose.
                    controller.apply(env, 0.1, finished=True)
                    if (index + 1) % 100 == 0:
                        print(
                            f"Recorded {index + 1}/{len(actions)} control intervals",
                            flush=True,
                        )
                stream = io.BytesIO()
                np.savez_compressed(
                    stream,
                    format_version=np.int32(1),
                    actions=actions,
                    knots=np.asarray(knots),
                    joint_names=np.asarray(names),
                )
                atomic_bytes(args.output / "controller.npz", stream.getvalue())
                atomic_json(args.output / "controller.json", details)
                atomic_bytes(args.output / "scene.json", scene_source.read_bytes())
                record["trajectory_sha256"] = digest(args.output / "controller.npz")
                record["recording_s"] = time.perf_counter() - start
            else:
                if joint_names != names:
                    raise ValueError("Controller joint schema does not match the scene")
                cursor = 0

                def prepare_cached(_env, action):
                    nonlocal cursor
                    if not np.array_equal(action, actions[cursor]):
                        raise ValueError(
                            "Action differs from its cached controller knots"
                        )
                    controller.points = points[cursor]
                    controller.last = json.loads(
                        json.dumps(diagnostics[cursor]["control"])
                    )
                    controller.last["time"] = float(_env.runtime.time)
                    cursor += 1

                controller.prepare = prepare_cached
                wp.synchronize_device(env.model.device)
                for index, action in enumerate(actions):
                    start = time.perf_counter()
                    state = env.step(action=action, post_episode=True)
                    elapsed = time.perf_counter() - start
                    values = [
                        value
                        for body in state["bodies"].values()
                        for key in [
                            "position",
                            "quaternion",
                            "linear_velocity",
                            "angular_velocity",
                        ]
                        for value in body[key]
                    ]
                    if not np.isfinite(values).all():
                        raise ValueError("Non-finite simulated rigid state")
                    sample = {
                        "index": index,
                        "time_s": state["time"],
                        "wall_s": elapsed,
                        "source_stage": source_rows[index]["stage"],
                    }
                    record["steps"].append(sample)
                    if (index + 1) % 50 == 0 or index + 1 == len(actions):
                        for context in contexts[-1:]:
                            workspace = getattr(context, "_solver_sparse", None)
                            if workspace is not None:
                                sample.update(
                                    linear_iterations=workspace.iterations.numpy().tolist(),
                                    linear_residual=workspace.residual.numpy().tolist(),
                                    csr_nnz=workspace.offsets.numpy()[:, -1].tolist(),
                                    fallback_done=workspace.fallback_done.numpy().tolist(),
                                    linear_solves=workspace.solves.numpy().tolist(),
                                    linear_fallbacks=workspace.fallbacks.numpy().tolist(),
                                    linear_total_iterations=workspace.total_iterations.numpy().tolist(),
                                )
                        print(json.dumps(sample), flush=True)
                        atomic_json(args.output / "benchmark.json", record)
                atomic_json(args.output / "final-state.json", state)
                record["simulation_s"] = state["time"]
                record["simulation_wall_s"] = sum(s["wall_s"] for s in record["steps"])
                record["backend"] = env.metadata
            record["status"] = "ok"
    except Exception:
        record["status"] = "failed"
        record["error"] = traceback.format_exc()
        raise
    finally:
        atomic_json(args.output / "benchmark.json", record)


if __name__ == "__main__":
    main()
