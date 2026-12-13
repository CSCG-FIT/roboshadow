"""Where an episode came from: ``provenance.json`` next to its files.

``run``, ``xpolicylab`` and ``hold`` write it before physics starts, and
``replay`` writes its own; ``kind`` names the command. It records the commits
of the checkout and the solver submodule and whether they had uncommitted
changes, the asset release, the device, any solver override and the main
dependency versions.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from sim_exam import paths

SCHEMA = "sim_exam.provenance.v1"


def _git(path, *args):
    try:
        return subprocess.run(
            ["git", "-C", str(path), *args], check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def repository(path):
    """Commit and whether tracked files differ from it (untracked files ignored)."""
    commit = _git(path, "rev-parse", "HEAD")
    status = _git(path, "status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def _versions():
    versions = {"python": platform.python_version()}
    for name in ("newton", "warp", "numpy", "scipy"):
        try:
            module = importlib.import_module(name)
            versions[name] = getattr(module, "__version__", None)
        except ImportError:
            versions[name] = None
    for name in ("nvidia-curobo", "torch", "cuda-core"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _image():
    image = paths.runtime_image_path()
    return None if image is None else str(image)


def collect(
    *,
    task,
    level,
    seed,
    variant,
    split,
    policy,
    device,
    solver,
    argv=None,
    command="run",
):
    """Provenance of a run about to start (``command`` is the sim_exam subcommand)."""
    record = {
        "schema": SCHEMA,
        "kind": command,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": ["python", "-m", "sim_exam", command, *(argv or sys.argv[1:])],
        "scene": {
            "task": task,
            "level": level,
            "seed": seed,
            "variant": variant,
            "split": split,
        },
        "policy": {"module": policy},
        "code": repository(paths.REPO_ROOT),
        "solver": repository(paths.REPO_ROOT / "third_party" / "simphysica"),
        "renderer": repository(paths.renderer_root()),
        "assets": {
            "release": paths.asset_release(),
            "root": str(paths.asset_root().resolve()),
        },
        "image": _image(),
        "device": device,
        "solver_override": solver,
        "versions": _versions(),
    }
    module = sys.modules.get(policy)
    source = getattr(module, "__file__", None)
    if source and not Path(source).resolve().is_relative_to(paths.REPO_ROOT):
        data = Path(source).read_bytes()
        record["policy"].update(
            file=str(Path(source).resolve()), sha256=hashlib.sha256(data).hexdigest()
        )
    return record
