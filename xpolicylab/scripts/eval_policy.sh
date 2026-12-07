#!/usr/bin/env bash
# XPolicyLab's simulator-client hook for RoboShadow (docs/xpolicylab.md).
#
# XPolicyLab/utils/run_sim_env_client.sh, started by a policy's eval.sh or
# setup_eval_env_client.sh, calls
#
#   bash <bench root>/scripts/eval_policy.sh --task_name P3-L1 --seed 0 \
#     --policy_name NAME --host HOST --port PORT [XPolicyLab's other options]
#
# and this script runs `python -m sim_exam xpolicylab` for that episode.
# --task_name is TASK[-v<variant>] for one setting, or
# TASK-L<level>[-v<variant>] for graded tasks, e.g. P3-L1 or S4-L2-v1.
# The action type (joint or ee) is read from action_type=... in
# --additional_info, where XPolicyLab's eval scripts put it; default joint.
# Options this script does not know are passed on to sim_exam.
#
# Environment: PYTHON (default "python"; a command with arguments, such as a
# container wrapper followed by "python", works too), SIM_EXAM_DATA (run
# outputs, default <repo>/data).
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
task_name="" policy_name="" host=localhost port="" seed=0 device_id="" additional_info=""
extra=()
while [[ $# -gt 0 ]]; do
  case $1 in
    --task_name) task_name=$2; shift 2 ;;
    --policy_name) policy_name=$2; shift 2 ;;
    --host) host=$2; shift 2 ;;
    --port) port=$2; shift 2 ;;
    --seed) seed=$2; shift 2 ;;
    --device_id) device_id=$2; shift 2 ;;
    --additional_info) additional_info=$2; shift 2 ;;
    # Fixed by RoboShadow: one environment, the piper robot, websocket transport.
    --bench_name | --env_cfg_type | --eval_batch | --root_dir | --protocol) shift 2 ;;
    *) extra+=("$1"); shift ;;
  esac
done
if [[ ! $task_name =~ ^([A-Za-z0-9_]+)(-L([123]))?(-v([0-9]+))?$ ]]; then
  echo "eval_policy.sh: --task_name must be TASK[-v<variant>] or TASK-L<level>[-v<variant>], got '$task_name'" >&2
  exit 2
fi
task=${BASH_REMATCH[1]} level=${BASH_REMATCH[3]} variant=${BASH_REMATCH[5]:-0}
level_args=()
case_name=$task
if [[ -n $level ]]; then
  level_args=(--level "$level")
  case_name=$task-L$level
fi
[[ -n $policy_name && -n $port ]] || { echo "eval_policy.sh: --policy_name and --port are required" >&2; exit 2; }
[[ -z $device_id ]] || export CUDA_VISIBLE_DEVICES=$device_id
action_type=joint
if [[ ,$additional_info, =~ ,action_type=([a-z]+), ]]; then
  action_type=${BASH_REMATCH[1]}
fi

output=${SIM_EXAM_DATA:-$repo/data}/xpolicylab/$policy_name/$case_name-s$seed-v$variant-$(date -u +%Y%m%dT%H%M%SZ)
cd "$repo"
# PYTHON may be a command with arguments ("<container wrapper> python").
# shellcheck disable=SC2086
exec ${PYTHON:-python} -m sim_exam xpolicylab "$task" \
  "${level_args[@]}" --variant "$variant" --seed "$seed" \
  --policy-name "$policy_name" --host "$host" --port "$port" \
  --action-type "$action_type" \
  --additional-info "$additional_info" --output "$output" "${extra[@]}"
