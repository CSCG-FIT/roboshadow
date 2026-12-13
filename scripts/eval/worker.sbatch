#!/usr/bin/env bash
# One worker of a batch evaluation (scripts/eval/worker.py): one GPU, or two
# when the plan gives the policy server its own (submit asks for them).
#
#   sbatch [-p PARTITION] --time=HH:MM:SS --chdir=CHECKOUT worker.sbatch EVAL [worker options]
#
# scripts/eval/submit.py submits it with the resources, the partition and the
# working directory spelled out; the #SBATCH lines below are the defaults for a
# submission by hand from the checkout's root. The job runs in the checkout
# that holds scripts/eval (the driver) with the node's own python3: the worker
# needs nothing but the standard library and starts the simulator only through
# the plan's runtime.python, once per episode. Nothing is exported for the job
# as a whole; the worker sets each episode's environment itself.
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
set -euo pipefail
if [[ ! -f scripts/eval/worker.py ]]; then
  echo "worker.sbatch: $PWD does not hold scripts/eval; submit with --chdir=CHECKOUT" >&2
  exit 2
fi
# exec: Slurm's SIGTERM (scancel, time limit) must reach the worker itself.
exec python3 -m scripts.eval.worker "$@"
