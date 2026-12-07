#!/usr/bin/env bash
# Freeze one commit's code into a directory for long-running jobs.
#
#   scripts/freeze-code.sh REV DEST
#
# DEST becomes a shallow, standalone checkout of REV (about 10 MB, its own
# .git, not a worktree of this repository): later edits, branch switches or
# worktree removals here cannot change what a running job imports. Tracked
# files are made read-only. Put DEST inside the evaluation or validation output
# directory so the code is kept and deleted together with its results.
#
# third_party/solver is a symlink to a shared checkout of the pinned solver
# commit under $SIM_EXAM_SOLVER_CACHE (default ~/.cache/sim-exam/solver/<sha>),
# created on first use from this repository's submodule objects. The renderer
# build (_bin) is copied from any worktree that has built the same renderer
# commit; otherwise the script prints the build command. `assets` links the
# release named in DEST's assets.lock.json. Runs from DEST record REV as a
# clean commit in provenance.json, so they trace back to REV.
#
# Run jobs from DEST: `cd DEST && python -m sim_exam ...`.
# Environment: SIM_EXAM_SOLVER_CACHE, SIM_EXAM_STORE. See docs/environment.md.
set -euo pipefail

if [[ $# -ne 2 || $1 == -h || $1 == --help ]]; then
  sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
fi
REV=$1
DEST=$(realpath -m -- "$2")
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
GITDIR=$(cd "$REPO" && realpath "$(git rev-parse --git-common-dir)")
SOLVER_GITDIR=$(git -C "$REPO" rev-parse --path-format=absolute --git-path modules/third_party/solver)
CACHE_ROOT=${SIM_EXAM_SOLVER_CACHE:-$HOME/.cache/sim-exam/solver}
STORE=${SIM_EXAM_STORE:-$HOME/.local/share/roboshadow}

die() { echo "freeze-code: $*" >&2; exit 1; }

SHA=$(git -C "$REPO" rev-parse --verify --quiet "$REV^{commit}") || die "unknown revision $REV"
SOLVER_SHA=$(git -C "$REPO" rev-parse "$SHA:third_party/solver")
[[ -e $DEST && -n $(ls -A "$DEST" 2>/dev/null) ]] && die "$DEST exists and is not empty"
case $DEST/ in "$REPO"/*) die "DEST must be outside the source checkout $REPO" ;; esac

# Code: a one-commit clone. Its gitlink path holds a symlink, which git status
# rejects unless the submodule is ignored; the solver's own state is recorded
# separately by provenance.
mkdir -p "$DEST"
git -C "$DEST" init -q
git -C "$DEST" fetch -q --depth 1 --no-tags "file://$GITDIR" "$SHA"
git -C "$DEST" -c advice.detachedHead=false checkout -q --detach FETCH_HEAD
git -C "$DEST" config submodule.third_party/solver.ignore all

# Solver: initialise nested submodules from the local module git dirs (no network).
init_submodules() {
  local dir=$1 src=$2 key path name
  [[ -f $dir/.gitmodules ]] || return 0
  while read -r key path; do
    name=${key#submodule.}
    name=${name%.path}
    [[ -d $src/modules/$name ]] || die "no local objects for submodule $name in $src/modules"
    git -C "$dir" config "submodule.$name.url" "$src/modules/$name"
    git -C "$dir" -c protocol.file.allow=always submodule --quiet update --init -- "$path"
    init_submodules "$dir/$path" "$src/modules/$name"
  done < <(git -C "$dir" config -f .gitmodules --get-regexp '^submodule\..*\.path$')
}

SOLVER=$CACHE_ROOT/$SOLVER_SHA
if [[ ! -d $SOLVER ]]; then
  echo "creating shared solver checkout $SOLVER"
  mkdir -p "$CACHE_ROOT"
  tmp=$(mktemp -d "$CACHE_ROOT/.tmp-$SOLVER_SHA-XXXXXX")
  trap 'rm -rf "$tmp"' EXIT
  git clone -q --no-checkout "$SOLVER_GITDIR" "$tmp"
  git -C "$tmp" -c advice.detachedHead=false checkout -q --detach "$SOLVER_SHA"
  init_submodules "$tmp" "$SOLVER_GITDIR"
  mv "$tmp" "$SOLVER"
  trap - EXIT
fi

# Renderer build: reuse one made for the same renderer commit.
RENDERER=$SOLVER/Renderer_offline
RENDERER_SHA=$(git -C "$RENDERER" rev-parse HEAD)
if ! compgen -G "$RENDERER/_bin/Release/vibot_renderer*.so" > /dev/null; then
  while read -r key worktree; do
    [[ $key == worktree ]] || continue
    candidate=$worktree/third_party/solver/Renderer_offline
    compgen -G "$candidate/_bin/Release/vibot_renderer*.so" > /dev/null || continue
    [[ $(git -C "$candidate" rev-parse HEAD 2>/dev/null) == "$RENDERER_SHA" ]] || continue
    echo "copying renderer build from $candidate"
    cp -a "$candidate/_bin" "$RENDERER/"
    generated=3rdparty/vrdx/src/generated
    [[ -d $candidate/$generated ]] && cp -a "$candidate/$generated" "$RENDERER/$generated"
    break
  done < <(git -C "$REPO" worktree list --porcelain)
fi

rmdir "$DEST/third_party/solver"
ln -s "$SOLVER" "$DEST/third_party/solver"

RELEASE=$(sed -n 's/.*"release": *"\([^"]*\)".*/\1/p' "$DEST/assets.lock.json")
[[ -d $STORE/assets/releases/$RELEASE ]] \
  || die "asset release $RELEASE not found in $STORE"
ln -s "$STORE/assets/releases/$RELEASE" "$DEST/assets"

git -C "$DEST" ls-files -z | (cd "$DEST" && xargs -0 chmod a-w)
cat > "$DEST/FROZEN.json" <<EOF
{
  "commit": "$SHA",
  "requested": "$REV",
  "source": "$REPO",
  "solver": "$SOLVER_SHA",
  "renderer": "$RENDERER_SHA",
  "assets": "$RELEASE",
  "created_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF

echo "frozen ${SHA:0:12} -> $DEST (solver ${SOLVER_SHA:0:12}, assets $RELEASE)"
if ! compgen -G "$RENDERER/_bin/Release/vibot_renderer*.so" > /dev/null; then
  echo "renderer ${RENDERER_SHA:0:12} is not built yet; cameras and rendering need it once:"
  echo "  cd $DEST && scripts/build-renderer.sh   (on a machine with a GPU)"
fi
echo "run jobs from it:  cd $DEST && python -m sim_exam ..."
