"""Content digests of the asset files a scene references (``Scene.asset_files``).

Every string in a scene that names a file under the asset root is recorded
with its sha256, together with the meshes of referenced URDFs, and
``scene_hash`` covers the record: a scene whose assets changed content gets a
new hash even when no path changed. Files named only inside other files (the
parts listed by a manifest) are covered through that file's own digest, since
asset manifests record the files they list.

Metadata ``source`` entries are provenance and are not scanned. They say
where copied data came from: the recordings the real rig was exported from
(``core/real-rig.json``), the recording R1's robots were copied from. The
scene hashes what it took from them where it uses it (robots, bodies, the
URDF and its meshes), so a new release of such a recording alone leaves the
scene unchanged.

Digests of a published release come from its MANIFEST.json. Files of a
development tree (``python -m sim_exam assets dev``) are hashed, once per
process and file version.
"""

from __future__ import annotations

import hashlib
import json
import posixpath
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

from sim_exam import paths


@lru_cache(maxsize=4)
def _release_digests(root: str) -> dict[str, str]:
    manifest = Path(root) / "MANIFEST.json"
    if not manifest.is_file():
        return {}
    return {
        entry["path"]: entry["sha256"]
        for entry in json.loads(manifest.read_text())["files"]
    }


@lru_cache(maxsize=None)
def _file_digest(path: str, size: int, mtime_ns: int) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def file_sha256(relative: str) -> str | None:
    """sha256 of an asset file, or None if ``relative`` names no asset file."""
    relative = posixpath.normpath(relative)
    root = paths.asset_root()
    known = _release_digests(str(root.resolve()))
    if relative in known:
        return known[relative]
    if known:
        return None  # a release lists every file it has
    try:
        path = paths.asset_path(relative)
    except ValueError:
        return None
    try:
        if not path.is_file():
            return None
    except OSError:  # prose with a slash, e.g. a name too long for the file system
        return None
    status = path.stat()
    return _file_digest(str(path.resolve()), status.st_size, status.st_mtime_ns)


@lru_cache(maxsize=64)
def _urdf_meshes(relative: str, digest: str) -> tuple[str, ...]:
    base = posixpath.dirname(relative)
    meshes = set()
    for mesh in ET.parse(paths.asset_path(relative)).getroot().iter("mesh"):
        name = mesh.get("filename", "")
        if name and "://" not in name and not name.startswith("/"):
            meshes.add(posixpath.normpath(posixpath.join(base, name)))
    return tuple(sorted(meshes))


PROVENANCE = "source"
"""Metadata key whose entries record provenance and are not scanned."""


def _strings(value, found, skip=frozenset()):
    if isinstance(value, dict):
        for key, item in value.items():
            if key not in skip:
                _strings(item, found, skip)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _strings(item, found, skip)
    elif isinstance(value, str) and "/" in value and len(value) < 512:
        found.add(value)
    return found


def _digests(candidates) -> dict[str, str]:
    files = {}
    for text in sorted(candidates):
        digest = file_sha256(text)
        if digest is None:
            continue
        files[text] = digest
        if text.endswith(".urdf"):
            for mesh in _urdf_meshes(text, digest):
                mesh_digest = file_sha256(mesh)
                if mesh_digest is None:
                    raise FileNotFoundError(f"{text} names missing mesh {mesh}")
                files[mesh] = mesh_digest
    return dict(sorted(files.items()))


def referenced_asset_files(value) -> dict[str, str]:
    """Content digests of files referenced by a scene or an individual visual."""
    return _digests(_strings(value, set()))


def _scanned(scene) -> set[str]:
    found = _strings(
        [
            scene.assets,
            scene.bodies,
            scene.robots,
            scene.regions,
            scene.mechanisms,
            scene.goals,
            scene.cameras,
        ],
        set(),
    )
    return _strings(scene.metadata, found, skip={PROVENANCE})


def scene_asset_files(scene) -> dict[str, str]:
    """``{relative path: sha256}`` of every asset file the scene references.

    Metadata ``source`` entries are left out (see the module docstring).
    """
    return _digests(_scanned(scene))


def provenance_only_files(scene) -> set[str]:
    """Paths the scene names only inside metadata ``source`` entries.

    Scenes recorded before those entries counted as provenance list these files
    in ``asset_files`` too (``scene.recorded_scene_hash`` leaves them out).
    """
    return _strings(scene.metadata, set()) - _scanned(scene)
