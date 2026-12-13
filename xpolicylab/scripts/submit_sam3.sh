#!/usr/bin/env bash
# Submit the shared SAM3 service as Slurm jobs (docs/xpolicylab.md#shared-sam3-service).
#
#   xpolicylab/scripts/submit_sam3.sh DIR [--replicas 1] [--partition P] [--time 2-00:00:00]
#       [--cpus 4] [--mem 32G] [--exclude a,b] [-- serve_sam3.sh options]
#
# Every replica is one job with one GPU running serve_sam3.sh; it registers itself in
# DIR/<job id>.addr when SAM3 is loaded and warm, and takes the file away when it ends.
# Put DIR where the evaluation's policy servers can read it ({eval}/sam3 for the
# evaluation EVAL, which they get as PYRUALEAN_SAM3_SERVICE={eval}/sam3 in the plan's
# --server-command) and plan the evaluation before or after: a policy server waits for
# the first replica when an episode starts. A replica lives as long as its time limit
# (--time; without --partition the job goes to the cluster's default partition): start
# another before it ends, and the clients find it in DIR; two replicas stay up for each
# other, and clients spread the pictures over them. Output goes to
# DIR/slurm/sam3-<job id>.out. SAM3_CHECKPOINT_PATH is required; it and POLICY_ENV,
# SIM_EXAM_DATA, PYRUALEAN_ROOT, LAUNCHER and SIM_EXAM_SIF, when set in this shell, are
# handed to serve_sam3.sh in the job's command line (whether sbatch passes the
# environment on or not). Run it from a cluster node, with the working directory on
# shared storage.
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
if [[ $# -lt 1 || $1 == -* ]]; then
  echo "usage: submit_sam3.sh DIR [--replicas N] [--partition P] [--time T] [--cpus N]" \
    "[--mem M] [--exclude NODES] [-- serve_sam3.sh options]" >&2
  exit 2
fi
dir=$(realpath -m -- "$1")
shift
replicas=1 partition="" time=2-00:00:00 cpus=4 mem=32G exclude=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --replicas) replicas=${2:?--replicas needs a number}; shift 2 ;;
    --partition) partition=${2:?}; shift 2 ;;
    --time) time=${2:?}; shift 2 ;;
    --cpus) cpus=${2:?}; shift 2 ;;
    --mem) mem=${2:?}; shift 2 ;;
    --exclude) exclude=${2:?}; shift 2 ;;
    --) shift; break ;;
    *) echo "submit_sam3.sh: unknown option $1 (serve_sam3.sh options come after --)" >&2; exit 2 ;;
  esac
done
if [[ ! $replicas =~ ^[1-9][0-9]*$ ]]; then
  echo "submit_sam3.sh: --replicas must be a positive number" >&2
  exit 2
fi
if [[ ! -f ${SAM3_CHECKPOINT_PATH:-} ]]; then
  echo "submit_sam3.sh: needs SAM3_CHECKPOINT_PATH, SAM3's sam3.pt" >&2
  exit 1
fi
mkdir -p "$dir/slurm"
carried=()
for name in SAM3_CHECKPOINT_PATH POLICY_ENV SIM_EXAM_DATA PYRUALEAN_ROOT LAUNCHER SIM_EXAM_SIF; do
  [[ -z ${!name+x} ]] || carried+=("$name=${!name}")
done
command=$(printf '%q ' env "${carried[@]}" "$repo/xpolicylab/scripts/serve_sam3.sh" "$dir" "$@")
for ((i = 0; i < replicas; i++)); do
  job=$(sbatch --parsable ${partition:+-p "$partition"} --time="$time" --gpus=1 --cpus-per-task="$cpus" \
    --mem="$mem" -J sam3-service ${exclude:+--exclude="$exclude"} \
    -o "$dir/slurm/sam3-%j.out" --chdir="$repo" --wrap="exec $command")
  echo "${job%%;*}"
done
echo "submitted $replicas SAM3 service job(s) to ${partition:-the default partition};" \
  "each writes $dir/<job id>.addr" \
  "once it is up (output: $dir/slurm/)" >&2
