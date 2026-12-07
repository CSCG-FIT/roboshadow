#!/usr/bin/env bash
# Start the shared SAM3 service that PyRUA-Lean's batch evaluations ask for masks
# (docs/xpolicylab.md#shared-sam3-service).
#
#   xpolicylab/scripts/serve_sam3.sh DIR [sam3_service options]
#
# Run it on the GPU node that is to hold SAM3 (xpolicylab/scripts/submit_sam3.sh
# submits it as a Slurm job). It loads SAM3 on the node's visible GPU (through
# LAUNCHER when the environment lives in a container image) and listens on the
# address of the network interface named by --interface (see --help; --host
# 127.0.0.1 for a local test). Once the model is loaded and warm it
# writes DIR/<replica>.addr (host:port) and removes the file when it stops (SIGTERM,
# SIGINT), so a policy server given DIR finds the replicas that are up. The process
# replaces this script's, so a signal sent to the script reaches the service.
#
# Further arguments are python -m pyrualean.hosts.sam3_service options
# (--port, --cache-states, --replica, ...); --help lists them.
#
# Environment:
#   SAM3_CHECKPOINT_PATH SAM3's sam3.pt (required)
#   LAUNCHER             command prefix that runs the environment's Python, e.g. a
#                        container wrapper (default empty: run it directly)
#   POLICY_ENV           the PyRUA_Lean environment (default <data root>/envs/PyRUA_Lean)
#   SIM_EXAM_DATA        data root (default <repo>/data)
#   PYRUALEAN_ROOT       the PyRUA-Lean checkout imported (default the submodule)
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
if [[ $# -lt 1 || $1 == -* ]]; then
  echo "usage: serve_sam3.sh DIR [sam3_service options]" >&2
  exit 2
fi
dir=$(realpath -m -- "$1")
shift
data=$(realpath -ms -- "${SIM_EXAM_DATA:-$repo/data}")
env=$(realpath -ms -- "${POLICY_ENV:-$data/envs/PyRUA_Lean}")
pyrualean=${PYRUALEAN_ROOT:-$repo/xpolicylab/PyRUA-Lean}
if [[ ! -f $env/pyvenv.cfg ]]; then
  echo "serve_sam3.sh: no environment at $env; build it with" \
    "'xpolicylab/scripts/build_policy_env.sh PyRUA_Lean' or set POLICY_ENV" >&2
  exit 1
fi
if [[ ! -f $pyrualean/src/pyrualean/__init__.py ]]; then
  echo "serve_sam3.sh: no PyRUA-Lean checkout at $pyrualean; run 'git submodule" \
    "update --init xpolicylab/PyRUA-Lean' or set PYRUALEAN_ROOT" >&2
  exit 1
fi
if [[ ! -f ${SAM3_CHECKPOINT_PATH:-} ]]; then
  echo "serve_sam3.sh: needs SAM3_CHECKPOINT_PATH, SAM3's sam3.pt" >&2
  exit 1
fi
# The caller's PYTHONPATH is not passed on: the service imports from its environment
# and PyRUA-Lean only.
PYTHONPATH=$(cd "$pyrualean" && pwd -P)/src
export PYTHONPATH
export PYTHONUNBUFFERED=1
launcher=${LAUNCHER-}
echo "serve_sam3.sh: registering in $dir, environment $env, PyRUA-Lean $pyrualean"
# shellcheck disable=SC2086
exec $launcher "$env/bin/python" -u -m pyrualean.hosts.sam3_service --register "$dir" "$@"
