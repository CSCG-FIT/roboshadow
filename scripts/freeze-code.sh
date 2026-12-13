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
# third_party/simphysica and third_party/simoptica are symlinks to shared
# checkouts of the pinned commits under $SIM_EXAM_CHECKOUT_CACHE (default
# ~/.cache/roboshadow/<name>/<sha>), created on first use from this repository's
# submodule objects, or from the submodule URL when there are none. The
# SimOptica build (_bin) is copied from any worktree that has built the same
# SimOptica commit; otherwise the script prints the build command. `assets`
# links the release named in DEST's assets.lock.json. Runs from DEST record
# REV as a clean commit in provenance.json, so they trace back to REV.
#
# Run jobs from DEST: `cd DEST && python -m sim_exam ...`.
# Environment: SIM_EXAM_CHECKOUT_CACHE, SIM_EXAM_STORE. See docs/environment.md.
set -euo pipefail

if [[ $# -ne 2 || $1 == -h || $1 == --help ]]; then
  sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
fi
REV=$1
DEST=$(realpath -m -- "$2")
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
GITDIR=$(cd "$REPO" && realpath "$(git rev-parse --git-common-dir)")
CACHE_ROOT=${SIM_EXAM_CHECKOUT_CACHE:-$HOME/.cache/roboshadow}
STORE=${SIM_EXAM_STORE:-$HOME/.local/share/roboshadow}
SUBMODULES=(simphysica simoptica)

die() { echo "freeze-code: $*" >&2; exit 1; }

SHA=$(git -C "$REPO" rev-parse --verify --quiet "$REV^{commit}") || die "unknown revision $REV"
[[ -e $DEST && -n $(ls -A "$DEST" 2>/dev/null) ]] && die "$DEST exists and is not empty"
case $DEST/ in "$REPO"/*) die "DEST must be outside the source checkout $REPO" ;; esac

# Code: a one-commit clone. Its gitlink paths hold symlinks, which git status
# rejects unless the submodules are ignored; their own state is recorded
# separately by provenance.
mkdir -p "$DEST"
git -C "$DEST" init -q
git -C "$DEST" fetch -q --depth 1 --no-tags "file://$GITDIR" "$SHA"
git -C "$DEST" -c advice.detachedHead=false checkout -q --detach FETCH_HEAD
for name in "${SUBMODULES[@]}"; do
  git -C "$DEST" config "submodule.third_party/$name.ignore" all
done

# Nested submodules come from the local module git dirs (no network).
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

# shared_checkout NAME prints the shared checkout of the commit REV pins at
# third_party/NAME, creating it first if needed.
shared_checkout() {
  local name=$1 sha gitdir source dir tmp
  sha=$(git -C "$REPO" rev-parse "$SHA:third_party/$name")
  dir=$CACHE_ROOT/$name/$sha
  if [[ ! -d $dir ]]; then
    gitdir=$(git -C "$REPO" rev-parse --path-format=absolute --git-path "modules/third_party/$name")
    if [[ -d $gitdir ]]; then
      source=$gitdir
    else
      source=$(git -C "$DEST" config -f .gitmodules "submodule.third_party/$name.url") \
        || die "no URL for third_party/$name in .gitmodules"
    fi
    echo "creating shared $name checkout $dir" >&2
    mkdir -p "$CACHE_ROOT/$name"
    tmp=$(mktemp -d "$CACHE_ROOT/$name/.tmp-$sha-XXXXXX")
    if ! git clone -q --no-checkout "$source" "$tmp" \
      || ! git -C "$tmp" -c advice.detachedHead=false checkout -q --detach "$sha"; then
      rm -rf "$tmp"
      die "cannot check out $name $sha from $source"
    fi
    [[ -d $gitdir ]] && init_submodules "$tmp" "$gitdir"
    mv "$tmp" "$dir"
  fi
  echo "$dir"
}

PHYSICS=$(shared_checkout simphysica)
RENDERER=$(shared_checkout simoptica)
PHYSICS_SHA=$(git -C "$PHYSICS" rev-parse HEAD)
RENDERER_SHA=$(git -C "$RENDERER" rev-parse HEAD)

# Renderer build: reuse one made for the same SimOptica commit.
if ! compgen -G "$RENDERER/_bin/Release/simoptica*.so" > /dev/null; then
  candidates=()
  [[ -n "${SIM_EXAM_RENDERER:-}" ]] && candidates+=("$SIM_EXAM_RENDERER")
  while read -r key worktree; do
    [[ $key == worktree ]] || continue
    candidates+=("$worktree/third_party/simoptica")
  done < <(git -C "$REPO" worktree list --porcelain)
  for candidate in "${candidates[@]}"; do
    compgen -G "$candidate/_bin/Release/simoptica*.so" > /dev/null || continue
    [[ $(git -C "$candidate" rev-parse HEAD 2>/dev/null) == "$RENDERER_SHA" ]] || continue
    echo "copying SimOptica build from $candidate"
    cp -a "$candidate/_bin" "$RENDERER/"
    break
  done
fi

rmdir "$DEST/third_party/simphysica" "$DEST/third_party/simoptica"
ln -s "$PHYSICS" "$DEST/third_party/simphysica"
ln -s "$RENDERER" "$DEST/third_party/simoptica"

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
  "solver": "$PHYSICS_SHA",
  "renderer": "$RENDERER_SHA",
  "assets": "$RELEASE",
  "created_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF

echo "frozen ${SHA:0:12} -> $DEST (simphysica ${PHYSICS_SHA:0:12}, simoptica ${RENDERER_SHA:0:12}, assets $RELEASE)"
if ! compgen -G "$RENDERER/_bin/Release/simoptica*.so" > /dev/null; then
  echo "renderer ${RENDERER_SHA:0:12} is not built yet; cameras and rendering need it once:"
  echo "  cd $DEST && scripts/build-renderer.sh   (on a machine with a GPU)"
fi
echo "run jobs from it:  cd $DEST && python -m sim_exam ..."
