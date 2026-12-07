#!/usr/bin/env bash
# Build the Python environment one policy's XPolicyLab server runs in
# (docs/xpolicylab.md).
#
#   xpolicylab/scripts/build_policy_env.sh POLICY [DEST]
#   xpolicylab/scripts/build_policy_env.sh ACT
#
# Creates a venv with uv at DEST (default <data root>/envs/POLICY), installs
# xpolicylab/envs/POLICY.txt into it and prints what was installed. The venv
# is based on the `python` on PATH, so it only works where that interpreter
# exists: when the simulator runs in a container image, run this script
# inside the image and start serve_policy.sh with LAUNCHER set to enter it.
# An existing DEST is never overwritten; remove it to rebuild.
#
# Environment: SIM_EXAM_DATA (data root, default <repo>/data); whatever the
# requirements file expands (PyRUA_Lean.txt needs SAM3_ARCHIVE).
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: build_policy_env.sh POLICY [DEST]" >&2
  exit 2
fi
policy=$1
requirements=$repo/xpolicylab/envs/$policy.txt
dest=$(realpath -m -- "${2:-${SIM_EXAM_DATA:-$repo/data}/envs/$policy}")
[[ -f $requirements ]] || { echo "build_policy_env.sh: no requirements file $requirements" >&2; exit 2; }
[[ ! -e $dest ]] || { echo "build_policy_env.sh: $dest exists; remove it to rebuild" >&2; exit 1; }
command -v uv > /dev/null || { echo "build_policy_env.sh: uv not found; install uv or run where it is" >&2; exit 1; }

# A half-built environment would be refused as "existing" the next time.
built=0
trap '[[ $built == 1 ]] || rm -rf "$dest"' EXIT
mkdir -p "$(dirname "$dest")"
uv venv --python "$(command -v python)" "$dest"
uv pip install --python "$dest/bin/python" -r "$requirements"
built=1

echo "== $policy environment: $dest ($("$dest/bin/python" -V), $(du -sh "$dest" | cut -f1))"
uv pip freeze --python "$dest/bin/python"
