"""Compare an R-task episode with the recording's accepted object trajectory.

  python -m sim_exam review teleop EPISODE [--json]

EPISODE is a ``python -m sim_exam teleop`` episode (the recorded layout).
Each measured object pose in ``trajectory.json`` is matched with the reference
sample nearest in time (``teleop.npz``: the delivery's accepted replay, or for
R1 the poses fitted on its first and last frames); the report gives, per
object, the median and largest position deviation over the episode and the
position and rotation deviation between the last measured state and the last
reference sample. It is a comparison only: whether the episode succeeded is in
``summary.json``. See docs/real-replay.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.tasks.common.real_replay import teleop


def compare(episode):
    episode = Path(episode)
    scene = json.loads((episode / "scene.json").read_text())
    if not scene["config"].get("recorded_layout", False):
        raise ValueError("Only teleop episodes start from the recorded layout")
    reference = teleop(scene["task"])
    frames = json.loads((episode / "trajectory.json").read_text())["frames"]
    times = np.array([frame["time_s"] for frame in frames])
    reference_times = reference["reference_time_s"]
    poses = reference["reference_poses"]
    within = reference_times <= times[-1] + 1e-9
    nearest = [int(np.argmin(np.abs(times - t))) for t in reference_times[within]]
    objects = {}
    for k, name in enumerate(str(n) for n in reference["reference_bodies"]):
        measured = np.array([frames[i]["bodies"][name][:3] for i in nearest])
        deviation = np.linalg.norm(measured - poses[within][:, k, :3], axis=1)
        final = np.asarray(frames[-1]["bodies"][name])
        turn = Rotation.from_quat(final[3:]).inv() * Rotation.from_quat(
            poses[-1, k, 3:]
        )
        objects[name] = {
            "median_m": float(np.median(deviation)),
            "max_m": float(deviation.max()),
            "final_m": float(np.linalg.norm(final[:3] - poses[-1, k, :3])),
            "final_rad": float(turn.magnitude()),
        }
    summary = json.loads((episode / "summary.json").read_text())
    return {
        "task": scene["task"],
        "scene_hash": scene["scene_hash"],
        "status": summary["status"],
        "termination_reason": summary["report"]["termination_reason"],
        "simulation_time_s": summary["simulation_time_s"],
        "reference_duration_s": float(reference_times[-1]),
        "objects": objects,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m sim_exam review teleop",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("episode", type=Path)
    parser.add_argument("--json", action="store_true", help="print JSON")
    args = parser.parse_args(argv)
    result = compare(args.episode)
    if args.json:
        print(json.dumps(result, indent=1))
        return
    print(
        f"{result['task']} {result['status']} ({result['termination_reason']}) "
        f"at {result['simulation_time_s']:.1f} s of {result['reference_duration_s']:.1f} s "
        f"recorded, scene_hash {result['scene_hash'][:12]}"
    )
    for name, row in result["objects"].items():
        print(
            f"  {name:12s} median {1000 * row['median_m']:6.1f} mm  "
            f"max {1000 * row['max_m']:6.1f} mm  final {1000 * row['final_m']:6.1f} mm "
            f"{np.degrees(row['final_rad']):6.1f} deg"
        )


if __name__ == "__main__":
    main()
