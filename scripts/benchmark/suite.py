"""Run passive runtime benchmarks in isolated processes, preserving every failure."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from sim_exam.paths import REPO_ROOT
from sim_exam.tasks import registry


def run_case(command, output, timeout):
    """Keep crash/timeout logs and return no throughput for incomplete runs."""
    row = {"run": str(output)}
    with output.with_suffix(".log").open("x") as log:
        try:
            result = subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, timeout=timeout
            )
            row["status"] = "ok" if result.returncode == 0 else "failed"
            row["returncode"] = result.returncode
        except subprocess.TimeoutExpired:
            row["status"] = "timeout"
    record_path = output / "benchmark.json"
    if record_path.exists():
        try:
            record = json.loads(record_path.read_text())
        except json.JSONDecodeError:
            row["status"] = "failed" if row["status"] == "ok" else row["status"]
            row["error"] = "Incomplete benchmark.json; inspect the child log"
            return row
        row["scene_hash"] = record["scene_hash"]
        row["backend"] = record.get("backend", {}).get("solver")
        if row["status"] == "ok" and record.get("status") == "ok":
            for key in (
                "median_step_ms",
                "control_steps_per_second",
                "physics_frames_per_second",
                "realtime_factor",
                "initialization_seconds",
                "warmup_seconds",
            ):
                row[key] = record[key]
        else:
            row["status"] = "failed" if row["status"] == "ok" else row["status"]
    elif row["status"] == "ok":
        row["status"] = "failed"
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument(
        "--levels", nargs="+", type=int, choices=(1, 2, 3), default=[1, 2, 3]
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tasks = sorted(k for k, task in registry().items() if task.benchmark)
    if args.tasks:
        if set(args.tasks) - set(tasks):
            parser.error("--tasks must select benchmark task IDs")
        tasks = list(dict.fromkeys(args.tasks))
    if min(args.steps, args.warmup, args.repeats, args.timeout) <= 0:
        parser.error("steps, warmup, repeats and timeout must be positive")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for task in tasks:
        for level in dict.fromkeys(args.levels):
            output = args.output / f"{task}-L{level}-s{args.seed}"
            command = [
                sys.executable,
                str(REPO_ROOT / "scripts" / "benchmark" / "runtime.py"),
                "--task",
                task,
                "--level",
                str(level),
                "--output",
                str(output),
            ]
            for key in ("seed", "steps", "warmup", "repeats", "device"):
                command.extend([f"--{key}", str(getattr(args, key))])
            print(f"Starting {task} L{level}", flush=True)
            row = {"task": task, "level": level, "seed": args.seed}
            row.update(run_case(command, output, args.timeout))
            rows.append(row)
            # Separate checkpoint files preserve partial results after interruption.
            (args.output / f"{output.name}.result.json").write_text(
                json.dumps(row, indent=2) + "\n"
            )
            print(json.dumps(row), flush=True)
    (args.output / "suite.json").write_text(json.dumps(rows, indent=2) + "\n")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (args.output / "suite.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    return 0 if all(row["status"] == "ok" for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
