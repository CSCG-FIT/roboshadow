"""Submit the worker jobs of a batch evaluation to Slurm.

    python3 -m scripts.eval.submit EVAL --workers N --time TIME [--partition P]
        [--slots 2] [--cpus 16] [--mem 120G] [--name eval-<name>] [--exclude a,b]
        [--nice 0] [--exclusive TASK,...]

Submits N jobs with one GPU each, or two when the plan gives the policy
server a GPU of its own (``policy.server.gpu`` ``own``). Every job runs
``scripts/eval/worker.sbatch``, which starts ``python3 -m scripts.eval.worker
EVAL --slots SLOTS [--exclusive TASK,...]`` with the node's own Python in the
checkout this module is in (the driver; the episodes themselves run with the
plan's ``runtime.code``). The command is::

    sbatch --parsable [-p PARTITION] --time=TIME --gpus=GPUS --cpus-per-task=CPUS
        --mem=MEM --nice=NICE -J NAME [--exclude=a,b] -o EVAL/slurm/NAME-%j.out
        --chdir=DRIVER DRIVER/scripts/eval/worker.sbatch EVAL --slots SLOTS
        [--exclusive TASK,...]

Without ``--partition`` the job goes to the cluster's default partition.
``--time`` is required: a worker only claims an episode whose wall limit fits
in the job's remaining time, so a job too short for every remaining episode
is refused before anything is submitted, and one too short for some of them
gets a warning. The CPUs, memory and time must be what the cluster grants;
Slurm refuses a request beyond its limits.

The job ids are printed, one per line, and appended to ``EVAL/slurm/jobs.jsonl``.
Workers can be added at any time: they share the evaluation through its
claims, and a worker that finds nothing to claim ends at once.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from . import state
from .worker import TIME_MARGIN_S, plan_problem

DRIVER = Path(__file__).resolve().parents[2]
_MEMORY = re.compile(r"([0-9]+)([KMGT]?)", re.IGNORECASE)
_MEMORY_MB = {"K": 1 / 1024, "": 1, "M": 1, "G": 1024, "T": 1024 * 1024}
_NAME = re.compile(r"[A-Za-z0-9._-]+")


def parse_time(text):
    """Seconds of a Slurm time limit, else ValueError.

    Slurm's forms: minutes, minutes:seconds, hours:minutes:seconds, days-hours,
    days-hours:minutes and days-hours:minutes:seconds.
    """
    days, dash, clock = text.strip().rpartition("-")
    try:
        numbers = [int(part) for part in clock.split(":")]
        days = int(days) if dash else 0
    except ValueError:
        raise ValueError("{!r} is not a Slurm time".format(text)) from None
    if not 1 <= len(numbers) <= 3 or days < 0 or min(numbers) < 0:
        raise ValueError("{!r} is not a Slurm time".format(text))
    if dash:  # hours[:minutes[:seconds]]
        numbers = numbers + [0] * (3 - len(numbers))
    elif len(numbers) < 3:  # minutes[:seconds]
        numbers = [0] + numbers + [0] * (2 - len(numbers))
    return ((days * 24 + numbers[0]) * 60 + numbers[1]) * 60 + numbers[2]


def format_time(seconds):
    """``D-HH:MM:SS``, or ``HH:MM:SS`` below a day."""
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    days, hours = divmod(hours, 24)
    clock = "{:02d}:{:02d}:{:02d}".format(hours, minutes, seconds)
    return "{}-{}".format(days, clock) if days else clock


def parse_memory(text):
    """Megabytes of a Slurm memory size (``120G``, ``64000``, ``500M``), else ValueError."""
    match = _MEMORY.fullmatch(text.strip())
    if match is None:
        raise ValueError("{!r} is not a memory size like 120G".format(text))
    return int(match.group(1)) * _MEMORY_MB[match.group(2).upper()]


def sbatch_command(
    directory,
    *,
    partition,
    time,
    cpus,
    mem,
    name,
    slots,
    nice=0,
    exclude=None,
    exclusive=None,
    gpus=1,
):
    """The ``sbatch`` call that submits one worker job for ``directory``.

    ``partition`` None leaves the choice to Slurm (its default partition).
    """
    command = ["sbatch", "--parsable"]
    if partition is not None:
        command += ["-p", partition]
    command += ["--time={}".format(time)]
    command += ["--gpus={}".format(gpus), "--cpus-per-task={}".format(cpus)]
    command += ["--mem={}".format(mem), "--nice={}".format(nice), "-J", name]
    if exclude:
        command.append("--exclude={}".format(exclude))
    command += ["-o", str(state.slurm_dir(directory) / (name + "-%j.out"))]
    command += ["--chdir={}".format(DRIVER)]
    command += [str(DRIVER / "scripts" / "eval" / "worker.sbatch"), str(directory)]
    command += ["--slots", str(slots)]
    return command + (["--exclusive", exclusive] if exclusive else [])


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python3 -m scripts.eval.submit",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("eval", type=Path, help="evaluation directory")
    parser.add_argument(
        "--workers", type=int, required=True, metavar="N", help="jobs to submit"
    )
    parser.add_argument(
        "--time",
        required=True,
        help="job time limit in a Slurm format (e.g. 2-00:00:00); it has to hold "
        "the wall limits of the episodes (plan --wall-base, --wall-per-sim)",
    )
    parser.add_argument(
        "--partition", help="Slurm partition (default: the cluster's default)"
    )
    parser.add_argument(
        "--slots",
        type=int,
        help="episodes at a time per GPU (default 2; 1, and at most 1, for a "
        "plan charging the measured wall time of a policy computing next to "
        "the simulation)",
    )
    parser.add_argument(
        "--cpus", type=int, default=16, help="CPUs per job (default 16)"
    )
    parser.add_argument("--mem", default="120G", help="memory per job (default 120G)")
    parser.add_argument("--name", help="job name (default eval-<evaluation name>)")
    parser.add_argument("--exclude", help="nodes not to use, comma separated")
    parser.add_argument(
        "--exclusive",
        metavar="TASK,...",
        help="tasks whose episodes run alone on their GPU (passed to the workers)",
    )
    parser.add_argument(
        "--nice", type=int, default=0, help="lower the jobs' priority (default 0)"
    )
    args = parser.parse_args(argv)
    directory = Path(os.path.abspath(str(args.eval)))
    try:
        spec = state.load_spec(directory)
    except state.EvalError as error:
        parser.error(plan_problem(directory, error))
    limit = state.slot_limit(spec)
    if args.slots is None:
        args.slots = 2 if limit is None else limit
    if args.workers < 1 or args.slots < 1:
        parser.error("--workers and --slots must be at least 1")
    if limit is not None and args.slots > limit:
        parser.error(
            "this plan charges the measured wall time of a policy computing "
            "next to the simulation (inference local): one episode per GPU "
            "(--slots 1)"
        )
    if args.nice < 0:
        parser.error("--nice must not be negative")
    name = args.name or "eval-" + re.sub(r"[^A-Za-z0-9._-]", "_", spec["name"])
    if not _NAME.fullmatch(name):
        parser.error("--name may hold letters, digits, '.', '_' and '-' only")
    try:
        time_s = parse_time(args.time)
        memory_mb = parse_memory(args.mem)
    except ValueError as error:
        parser.error(str(error))
    if time_s <= 0:
        parser.error("--time must be positive")
    if args.cpus < 1:
        parser.error("--cpus must be at least 1")
    if memory_mb <= 0:
        parser.error("--mem must be positive")
    gpus = state.job_gpus(spec)
    policy = spec["policy"]
    if policy["kind"] == "xpolicylab" and policy["server"] is None:
        parser.error(
            "this plan starts no policy server, so its workers need --url and "
            "cannot be submitted as independent jobs; start the worker where the "
            "server is: python3 -m scripts.eval.worker {} --url ws://HOST:PORT".format(
                directory
            )
        )

    status = state.eval_status(directory)
    rows = [row for row in status["episodes"] if row["status"] in state.CLAIMABLE]
    if not rows:
        counts = status["counts"]
        print(
            "nothing is claimable in {} ({} planned: {} valid, {} error, {} "
            "running); no job submitted".format(
                directory,
                counts["planned"],
                counts["valid"],
                counts["error"],
                counts["running"],
            ),
            file=sys.stderr,
        )
        return 1
    budget = time_s - TIME_MARGIN_S
    late = [row for row in rows if state.wall_limit_s(spec, row) > budget]
    if late:
        longest = max(state.wall_limit_s(spec, row) for row in late)
        message = (
            "{} of the {} claimable episodes have a wall limit (up to {}) that "
            "does not fit in a job of {} with {:.0f} s kept free".format(
                len(late),
                len(rows),
                format_time(longest),
                format_time(time_s),
                TIME_MARGIN_S,
            )
        )
        if len(late) == len(rows):
            parser.error(
                message + "; ask for a longer --time or plan a smaller wall limit"
            )
        print("warning: " + message + "; these jobs will leave them", file=sys.stderr)
    if not spec["runtime"]["frozen"]:
        print(
            "warning: the episodes run from {}, which is not a frozen checkout: "
            "the code can change while the jobs run".format(spec["runtime"]["code"]),
            file=sys.stderr,
        )
    if shutil.which("sbatch") is None:
        parser.error("sbatch is not on PATH: submit from a cluster node")

    state.slurm_dir(directory).mkdir(parents=True, exist_ok=True)
    command = sbatch_command(
        directory,
        partition=args.partition,
        time=format_time(time_s),
        cpus=args.cpus,
        mem=args.mem,
        name=name,
        slots=args.slots,
        nice=args.nice,
        exclude=args.exclude,
        exclusive=args.exclusive,
        gpus=gpus,
    )
    for _ in range(args.workers):
        done = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )
        job = done.stdout.strip().split(";")[0]
        if done.returncode != 0 or not re.fullmatch(r"[0-9]+(_[0-9]+)?", job):
            print(
                "sbatch failed with status {}: {}\n  {}".format(
                    done.returncode,
                    (done.stderr.strip() or done.stdout.strip() or "no output"),
                    " ".join(command),
                ),
                file=sys.stderr,
            )
            return 1
        state.append_job(directory, job, args.partition)
        print(job, flush=True)
    print(
        "submitted {} worker job(s) with {} GPU(s) each named {} to {}; their "
        "output goes to {}".format(
            args.workers,
            gpus,
            name,
            args.partition or "the default partition",
            state.slurm_dir(directory),
        ),
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
