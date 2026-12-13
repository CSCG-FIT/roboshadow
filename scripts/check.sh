#!/usr/bin/env bash
# Checks to run before opening a PR (the repository has no CI).
#
#   scripts/check.sh            lint, formatting, CPU tests and whitespace (about 5 minutes on 16 CPUs)
#   scripts/check.sh --gpu      also the tests that need a GPU
#   scripts/check.sh --render   also the tests that need the offline renderer
#   scripts/check.sh --all      everything (about 14 minutes on two GPUs and 16 CPUs)
#
# Tests whose GPU, renderer or data is missing are skipped, not failed; the
# pytest summary counts them. PYTHON overrides the interpreter (.venv/bin/python),
# CHECK_JOBS the number of CPU test workers (all CPUs this process may use).
#
# pytest-xdist runs the CPU tests on CHECK_JOBS workers, then the GPU and
# renderer tests on one worker per visible device: each such worker sees only
# its own device (tests/conftest.py), so no two of them share a GPU. Tests that
# need two devices (gpu(count=2)) run last in one process that sees them all.
set -euo pipefail
cd "$(dirname "$0")/.."
python=${PYTHON:-.venv/bin/python}

gpu=0
render=0
for arg in "$@"; do
  case $arg in
    --gpu) gpu=1 ;;
    --render) render=1 ;;
    --all) gpu=1 render=1 ;;
    -h | --help) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option $arg (see --help)" >&2; exit 2 ;;
  esac
done
if ! "$python" -c 'import xdist' 2>/dev/null; then
  echo "pytest-xdist (uv.lock's dev group) is missing from $python: use an image built" \
    "from the current uv.lock, or uv sync --locked (docs/environment.md)" >&2
  exit 2
fi
# The groups this run leaves out, as in pyproject's markers.
skip=""
[ "$gpu" = 1 ] || skip="not gpu"
[ "$render" = 1 ] || skip="${skip:+$skip and }not render"

failed=()
pytest() {
  local name=$1
  shift
  echo "== pytest $name"
  # Exit status 5: the selection is empty (no test of that group exists).
  "$python" -m pytest tests -q -rs --durations=20 "$@" || [ $? = 5 ] || failed+=("$name")
}

echo "== ruff"
"$python" -m ruff check sim_exam tests scripts
"$python" -m ruff format --check sim_exam tests scripts
echo "== release hygiene"
"$python" scripts/check_release_hygiene.py

pytest "CPU tests" -n "${CHECK_JOBS:-$(nproc)}" --dist worksteal -m "not gpu and not render"
if [ "$gpu" = 1 ] || [ "$render" = 1 ]; then
  devices=$("$python" -c 'import sys; sys.path.insert(0, "tests"); import conftest; print(conftest.cuda_devices())')
  device_tests="(gpu or render) and not gpu(count=2)${skip:+ and $skip}"
  if [ "$devices" -gt 0 ]; then
    visible=${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((devices - 1)))}
    SIM_EXAM_TEST_DEVICES=$visible pytest "GPU and renderer tests, one worker per device ($visible)" \
      -n "$devices" --dist worksteal -m "$device_tests"
  else
    pytest "GPU and renderer tests (no CUDA device: skipped)" -m "$device_tests"
  fi
  [ "$gpu" = 0 ] || pytest "two-GPU tests" -m "gpu(count=2)${skip:+ and $skip}"
fi

echo "== git diff --check"
base=$(git merge-base HEAD origin/main 2>/dev/null || git rev-parse HEAD)
git diff --check "$base"
if [ ${#failed[@]} -gt 0 ]; then
  printf 'Failed: %s\n' "${failed[@]}" >&2
  exit 1
fi
echo "All checks passed."
