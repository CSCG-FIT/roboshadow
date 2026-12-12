"""Filesystem locations used by the ``sim_exam`` package.

Every file the package reads or writes resolves through this module:

    asset_root()     the asset release this checkout uses (SIM_EXAM_ASSETS,
                     default <repo>/assets, a symlink to the locked release)
    data_root()      run outputs (SIM_EXAM_DATA, default <repo>/data)
    cache_root()     regenerable caches inside the data root
    store_root()     asset releases and sources (SIM_EXAM_STORE)
    sources_root()   raw inputs of the asset generators (SIM_EXAM_SOURCES)
    renderer_root()  the STARR checkout (SIM_EXAM_RENDERER, default
                     third_party/solver/STARR with third_party/STARR fallback)
    xpolicylab_root()  the XPolicyLab submodule (SIM_EXAM_XPOLICYLAB)

Asset references inside scenes are paths relative to the asset root, e.g.
``tasks/b3/b3-abs-v1/manifest.json``.
"""

import json
import os
import posixpath
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
# Default asset store; set SIM_EXAM_STORE to use another (docs/environment.md).
STORE = Path.home() / ".local" / "share" / "roboshadow"


def lock() -> dict:
    """The asset release this commit expects (``assets.lock.json``)."""
    return json.loads((REPO_ROOT / "assets.lock.json").read_text())


def camera_calibration_path() -> Path:
    """The workstation's measured camera calibration, versioned with code."""
    return REPO_ROOT / "sim_exam" / "core" / "camera-calibration.json"


def real_rig_path() -> Path:
    """The real rig's robots, cameras and tabletop (scripts/assets/export-real-rig.py)."""
    return REPO_ROOT / "sim_exam" / "core" / "real-rig.json"


def station_layout_path() -> Path:
    """Shared workstation dimensions and the provenance of their estimates."""
    return REPO_ROOT / "sim_exam" / "core" / "station-layout.json"


def asset_root() -> Path:
    root = Path(os.environ.get("SIM_EXAM_ASSETS", REPO_ROOT / "assets"))
    if not root.exists():
        raise FileNotFoundError(
            f"Asset root {root} is missing; run `python -m sim_exam assets link`"
        )
    return root


def _relative(relative) -> str:
    text = os.fspath(relative)
    if text.startswith(("/", "public/")) or "\\" in text:
        raise ValueError(f"{text!r} is not a relative asset path")
    normal = posixpath.normpath(text)
    if normal == ".." or normal.startswith("../"):
        raise ValueError(f"{text!r} escapes its root")
    return normal


def asset_path(relative) -> Path:
    """Absolute path of an asset given relative to the asset root."""
    return asset_root() / _relative(relative)


def asset_release() -> str | None:
    """Release id of the asset root, or None for a development tree."""
    marker = asset_root() / "RELEASE"
    return marker.read_text().strip() if marker.is_file() else None


def data_root() -> Path:
    return Path(os.environ.get("SIM_EXAM_DATA", REPO_ROOT / "data"))


def cache_root() -> Path:
    return data_root() / "cache"


def image_recipe_cache(digest: str) -> Path:
    return cache_root() / "image-recipes" / f"{digest}.png"


def motion_urdf_cache(digest: str) -> Path:
    return cache_root() / "motion" / "urdf" / f"{digest}.urdf"


def store_root() -> Path:
    """The store with asset releases and sources (SIM_EXAM_STORE: a shared
    mount, or a local directory filled by ``assets pull``; default
    ``~/.local/share/roboshadow``)."""
    return Path(os.environ.get("SIM_EXAM_STORE", STORE))


def runtime_image_path() -> Path | None:
    """The explicit image, or the actual image containing this process.

    Resolve mutable aliases before a batch plan records its runtime. A local
    interpreter without an image reports None instead of guessing a cluster
    installation.
    """
    value = os.environ.get("SIM_EXAM_SIF") or os.environ.get("APPTAINER_CONTAINER")
    return Path(value).expanduser().resolve() if value else None


def sources_root() -> Path:
    return Path(os.environ.get("SIM_EXAM_SOURCES", store_root() / "sources"))


def source_path(relative) -> Path:
    """Absolute path of a generator input, laid out like the asset root."""
    return sources_root() / _relative(relative)


def renderer_root() -> Path:
    if env := os.environ.get("SIM_EXAM_RENDERER"):
        return Path(env)
    solver_starr = REPO_ROOT / "third_party" / "solver" / "STARR"
    if solver_starr.exists():
        return solver_starr
    standalone = REPO_ROOT / "third_party" / "STARR"
    if standalone.exists():
        return standalone
    return solver_starr


def xpolicylab_root() -> Path:
    """The XPolicyLab submodule; its parent directory is the XPolicyLab bench root."""
    return Path(
        os.environ.get("SIM_EXAM_XPOLICYLAB", REPO_ROOT / "xpolicylab" / "XPolicyLab")
    )
