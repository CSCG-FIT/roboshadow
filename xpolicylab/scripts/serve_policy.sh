#!/usr/bin/env bash
# Start XPolicyLab's policy server for one policy (docs/xpolicylab.md).
#
#   xpolicylab/scripts/serve_policy.sh POLICY PORT [key=value ...]
#   xpolicylab/scripts/serve_policy.sh ACT 19000 ckpt_dir=/abs/checkpoints/ACT-run
#
# It runs the server with the Python of the environment built by
# build_policy_env.sh, through LAUNCHER when that environment lives in a
# container image. The server serves env_cfg_type piper on
# 127.0.0.1:PORT and replaces this script's process, so a signal sent to the
# script reaches the server. A policy keeps the state of one episode: start
# one server for every episode that runs at the same time.
#
# key=value arguments are deploy.yml overrides. They follow the defaults set
# here (host=127.0.0.1, bench_name, task_name, seed, policy_name,
# action_type=joint) and replace them. The server reads each value as a Python
# literal and falls back to the plain string: write temporal_agg=False, not
# false. Paths must be absolute: the server runs in the XPolicyLab directory.
#
# Environment:
#   LAUNCHER             command prefix that runs the environment's Python, e.g. a
#                        wrapper that executes its arguments in the container image
#                        the environment was built in (default empty: run it directly)
#   POLICY_ENV           the policy's environment (default <data root>/envs/POLICY)
#   SIM_EXAM_DATA        data root (default <repo>/data)
#   SIM_EXAM_XPOLICYLAB  XPolicyLab checkout (default the submodule)
#   TORCH_HOME           torch's download cache (default <data root>/cache/torch)
#
# PyRUA_Lean only (docs/xpolicylab.md#pyrua-lean):
#   PYRUALEAN_ROOT       the PyRUA-Lean checkout imported (default the submodule
#                        xpolicylab/PyRUA-Lean)
#   SAM3_CHECKPOINT_PATH SAM3's sam3.pt: the server loads SAM3 itself (required unless
#                        PYRUALEAN_SAM3_SERVICE is set)
#   PYRUALEAN_SAM3_SERVICE  host:port, or the directory serve_sam3.sh registers in
#                        ({eval}/sam3 in a plan): ask that shared SAM3 service for
#                        masks instead of loading SAM3 (docs/xpolicylab.md); passed to
#                        the server as it is, with PYRUALEAN_SAM3_RETRY_S and
#                        PYRUALEAN_SAM3_WAIT_S, which set how long it waits for one
#   PYRUALEAN_RESULT_DIR where each episode's programs and transcript go
#                        (default <data root>/pyrualean)
#   PYRUALEAN_MODEL, OPENAI_BASE_URL, OPENAI_API_KEY   as the runtime needs them
#
# The data root is SIM_EXAM_DATA when the caller exports it, otherwise the data
# directory of the checkout this script is in, never the working directory.
# Where that is not the directory holding the environment (SIM_EXAM_DATA is a
# scratch directory for the caller's own outputs, or the checkout is a frozen
# copy, which has neither data/ nor the submodule), set POLICY_ENV, TORCH_HOME
# and SIM_EXAM_XPOLICYLAB. The script stops before starting anything when the
# environment is not there; a missing cache only costs a download. The caller's
# PYTHONPATH is not passed on: the server imports from its environment and
# XPolicyLab only.
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
if [[ $# -lt 2 || ! $2 =~ ^[0-9]+$ ]]; then
  echo "usage: serve_policy.sh POLICY PORT [key=value ...]" >&2
  exit 2
fi
policy=$1 port=$2
shift 2
for override in "$@"; do
  # setup_policy_server.py reads anything else as "--key value" pairs.
  if [[ $override != *=* || $override == -* ]]; then
    echo "serve_policy.sh: overrides must be key=value, got '$override'" >&2
    exit 2
  fi
  case ${override%%=*} in
    port | env_cfg_type | protocol)
      echo "serve_policy.sh: ${override%%=*} is fixed by this script" >&2
      exit 2
      ;;
  esac
done

# Absolute, because the server runs in the XPolicyLab directory.
data=$(realpath -ms -- "${SIM_EXAM_DATA:-$repo/data}")
env=$(realpath -ms -- "${POLICY_ENV:-$data/envs/$policy}")
xpolicylab=${SIM_EXAM_XPOLICYLAB:-$repo/xpolicylab/XPolicyLab}
env_cfg_type=piper
# bin/python may link to an interpreter inside a container image, which does not
# resolve outside it.
if [[ ! -f $env/pyvenv.cfg ]]; then
  if [[ -n ${POLICY_ENV:-} ]]; then
    from="POLICY_ENV"
  elif [[ -n ${SIM_EXAM_DATA:-} ]]; then
    from="SIM_EXAM_DATA=$SIM_EXAM_DATA"
  else
    from="the default data root $data"
  fi
  echo "serve_policy.sh: no environment at $env (from $from); build it with" \
    "'xpolicylab/scripts/build_policy_env.sh $policy' or set POLICY_ENV" >&2
  exit 1
fi
if [[ ! -f $xpolicylab/policy/$policy/deploy.yml ]]; then
  echo "serve_policy.sh: no XPolicyLab policy at $xpolicylab/policy/$policy; run" \
    "'git submodule update --init xpolicylab/XPolicyLab' or set SIM_EXAM_XPOLICYLAB" >&2
  exit 1
fi
# XPolicyLab is imported as the package "XPolicyLab" from its parent
# directory and reads the robot from ../env_cfg relative to itself.
xpolicylab=$(cd "$xpolicylab" && pwd -P)
bench=$(dirname "$xpolicylab")
if [[ $(basename "$xpolicylab") != XPolicyLab || ! -f $bench/env_cfg/$env_cfg_type.yml ]]; then
  echo "serve_policy.sh: $xpolicylab must be a directory named XPolicyLab next to" \
    "env_cfg/$env_cfg_type.yml (docs/xpolicylab.md)" >&2
  exit 1
fi

export PYTHONPATH=$bench:$xpolicylab
export PYTHONUNBUFFERED=1
TORCH_HOME=$(realpath -ms -- "${TORCH_HOME:-$data/cache/torch}")
export TORCH_HOME
# LAUNCHER may be a command with arguments, or empty: expanded unquoted below.
launcher=${LAUNCHER-}
python=$env/bin/python
cd "$xpolicylab"

extra=()
case $policy in
  ACT)
    # The model is built for ACT_ACTION_DIM and the adapter reads action_dim;
    # both are the robot's, which XPolicyLab looks up from the env_cfg.
    # shellcheck disable=SC2086
    action_dim=$($launcher "$python" -c 'import sys
from XPolicyLab.utils.process_data import get_action_dim
print(get_action_dim(sys.argv[1]))' "$env_cfg_type" | tail -n 1)
    if [[ ! $action_dim =~ ^[0-9]+$ ]]; then
      echo "serve_policy.sh: no action dimension for env_cfg_type $env_cfg_type" >&2
      exit 1
    fi
    export ACT_ACTION_DIM=$action_dim
    extra+=("action_dim=$action_dim")
    ;;
  PyRUA_Lean)
    # The library is imported from its checkout, the adapter's own repository,
    # not installed into the environment.
    pyrualean=${PYRUALEAN_ROOT:-$repo/xpolicylab/PyRUA-Lean}
    if [[ ! -f $pyrualean/src/pyrualean/__init__.py ]]; then
      echo "serve_policy.sh: no PyRUA-Lean checkout at $pyrualean; run 'git submodule" \
        "update --init xpolicylab/PyRUA-Lean' or set PYRUALEAN_ROOT" >&2
      exit 1
    fi
    if [[ -z ${PYRUALEAN_SAM3_SERVICE:-} && ! -f ${SAM3_CHECKPOINT_PATH:-} ]]; then
      echo "serve_policy.sh: PyRUA_Lean needs SAM3_CHECKPOINT_PATH, SAM3's sam3.pt," \
        "or PYRUALEAN_SAM3_SERVICE, a running SAM3 service (serve_sam3.sh)" >&2
      exit 1
    fi
    export PYTHONPATH=$PYTHONPATH:$(cd "$pyrualean" && pwd -P)/src
    # The server runs in the XPolicyLab checkout: the adapter's default
    # ./results would land inside the submodule.
    PYRUALEAN_RESULT_DIR=$(realpath -m -- "${PYRUALEAN_RESULT_DIR:-$data/pyrualean}")
    export PYRUALEAN_RESULT_DIR
    # RoboShadow's robot: absolute end-effector targets. The verdict's
    # acknowledgement waits for the agent to wrap up (it may think for
    # minutes after the episode ends), below the 900 s request timeout of
    # PyRUA_Lean's deploy.yml.
    extra+=("robot=sim_exam" "action_type=ee" "wrap_up_s=600")
    ;;
esac

echo "serve_policy.sh: $policy, port $port, environment $env, XPolicyLab $xpolicylab," \
  "TORCH_HOME $TORCH_HOME"
# shellcheck disable=SC2086
exec $launcher "$python" -u setup_policy_server.py \
  --config_path "policy/$policy/deploy.yml" --overrides \
  port="$port" host=127.0.0.1 bench_name=sim-exam task_name=all \
  env_cfg_type="$env_cfg_type" seed=0 policy_name="$policy" action_type=joint \
  "${extra[@]}" "$@"
