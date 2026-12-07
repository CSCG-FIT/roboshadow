"""Versioned, read-only asset releases on shared storage.

    python -m sim_exam assets link      # point <repo>/assets at the locked release
    python -m sim_exam assets verify    # check every file against MANIFEST.json
    python -m sim_exam assets dev [--writable PREFIX ...]
    python -m sim_exam assets status    # files a development tree adds or changes
    python -m sim_exam assets publish RELEASE_ID
    python -m sim_exam assets pull HOST # copy the locked release over ssh from HOST

A release is a directory ``<store>/assets/releases/<id>/`` holding the files,
``MANIFEST.json`` (path, sha256, size of every file) and ``RELEASE``. It is
made read-only after publishing and never edited again. ``assets.lock.json``
in the repository names the release a commit uses.

A development tree ``.assets-dev/`` mirrors the release and the generator
sources with symlinks; prefixes passed to ``--writable`` are real copies that
asset scripts may overwrite. Publishing copies files that are no longer
symlinks, hard-links (or copies) the rest from the base release, and never
includes source files.

Machines without the shared store keep releases in a local store
(``SIM_EXAM_STORE``); ``pull`` copies the locked release there over ssh from
a host that has it.
"""

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from sim_exam import paths

MANIFEST = "MANIFEST.json"
MARKER = "RELEASE"
RESERVED = {MANIFEST, MARKER}


def sha256(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def release_dir(release, store=None):
    return Path(store or paths.store_root()) / "assets" / "releases" / release


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, indent=1) + "\n"


def read_manifest(root):
    return json.loads((Path(root) / MANIFEST).read_text())


def iter_files(root):
    root = Path(root)
    for path in sorted(root.rglob("*")):
        if path.is_file() or path.is_symlink():
            relative = path.relative_to(root).as_posix()
            if relative not in RESERVED:
                yield relative, path


def link(force=False):
    lock = paths.lock()
    target = release_dir(lock["release"])
    manifest_file = target / MANIFEST
    if sha256(manifest_file) != lock["manifest_sha256"]:
        raise SystemExit(f"{manifest_file} does not match assets.lock.json")
    destination = paths.REPO_ROOT / "assets"
    if destination.is_symlink() or destination.exists():
        if not destination.is_symlink():
            raise SystemExit(f"{destination} exists and is not a symlink")
        if Path(os.readlink(destination)) == target and not force:
            print(f"assets -> {target}")
            return
        destination.unlink()
    destination.symlink_to(target, target_is_directory=True)
    print(f"assets -> {target}")


def verify(root=None, quick=False):
    root = Path(root or paths.asset_root())
    manifest = read_manifest(root)
    expected = {entry["path"]: entry for entry in manifest["files"]}
    actual = {relative for relative, _ in iter_files(root)}
    problems = [f"missing {p}" for p in sorted(set(expected) - actual)]
    problems += [f"unlisted {p}" for p in sorted(actual - set(expected))]
    for relative in sorted(set(expected) & actual):
        path, entry = root / relative, expected[relative]
        if path.stat().st_size != entry["size"]:
            problems.append(f"size {relative}")
        elif not quick and sha256(path) != entry["sha256"]:
            problems.append(f"sha256 {relative}")
    for problem in problems:
        print(problem)
    print(f"{len(expected)} files, {len(problems)} problems ({root})")
    return not problems


def dev(writable=(), destination=None):
    """Symlink farm of release + sources; ``writable`` prefixes are copied."""
    lock = paths.lock()
    base = release_dir(lock["release"])
    destination = Path(destination or paths.REPO_ROOT / ".assets-dev")
    if destination.exists():
        raise SystemExit(f"{destination} exists; remove it or pass another path")
    sources = paths.sources_root()
    layers = [(sources, "source"), (base, "release")]  # release wins on overlap
    entries = {}
    for root, kind in layers:
        if root.exists():
            for relative, path in iter_files(root):
                entries[relative] = (path, kind)
    for relative, (path, kind) in entries.items():
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if any(
            relative == p or relative.startswith(p.rstrip("/") + "/") for p in writable
        ):
            shutil.copy2(path, target)
            target.chmod(0o664)
        else:
            target.symlink_to(path)
    (destination / "BASE").write_text(lock["release"] + "\n")
    print(f"export SIM_EXAM_ASSETS={destination}")


def status(root=None):
    """Files of a development tree that are not symlinks (new or regenerated)."""
    root = Path(root or paths.asset_root())
    changed = [
        relative
        for relative, path in iter_files(root)
        if relative != "BASE" and not path.is_symlink()
    ]
    for relative in changed:
        print(relative)
    return changed


def publish(release, root=None, note=""):
    root = Path(root or paths.asset_root())
    base_id = (root / "BASE").read_text().strip()
    base = release_dir(base_id)
    base_manifest = {e["path"]: e for e in read_manifest(base)["files"]}
    sources = paths.sources_root().resolve()
    target = release_dir(release)
    staging = target.with_name(f".staging-{release}")
    if target.exists() or staging.exists():
        raise SystemExit(f"Release {release} already exists")
    files = []
    for relative, path in iter_files(root):
        if relative == "BASE":
            continue
        if path.is_symlink():
            resolved = path.resolve()
            if resolved.is_relative_to(sources):
                continue  # generator inputs are never released
            source = resolved
        else:
            source = path
        destination = staging / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        entry = base_manifest.get(relative)
        digest = sha256(source)
        if entry and entry["sha256"] == digest and (base / relative).exists():
            try:
                os.link(base / relative, destination)
            except OSError:  # fs.protected_hardlinks: only the owner may link
                shutil.copy2(base / relative, destination)
        else:
            shutil.copy2(source, destination)
            if entry:
                print(f"changed {relative}")
        files.append(
            {"path": relative, "sha256": digest, "size": destination.stat().st_size}
        )
    manifest = {
        "schema": "sim_exam.asset-manifest.v1",
        "release": release,
        "previous": base_id,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": note,
        "files": files,
    }
    (staging / MANIFEST).write_text(canonical(manifest))
    (staging / MARKER).write_text(release + "\n")
    for relative, _ in iter_files(staging):
        (staging / relative).chmod(0o444)
    for directory in sorted(staging.rglob("*"), reverse=True):
        if directory.is_dir():
            directory.chmod(0o2555)
    (staging / MANIFEST).chmod(0o444)
    (staging / MARKER).chmod(0o444)
    staging.rename(target)
    target.chmod(0o2555)
    lock_path = paths.REPO_ROOT / "assets.lock.json"
    lock_path.write_text(
        canonical(
            {
                "schema": "sim_exam.assets-lock.v1",
                "release": release,
                "manifest_sha256": sha256(target / MANIFEST),
                "file_count": len(files),
                "total_bytes": sum(f["size"] for f in files),
            }
        )
    )
    print(f"published {target} ({len(files)} files); assets.lock.json updated")


def _on(host, *command):
    """``command`` run on ``host`` over ssh; host "." runs it here (tests)."""
    if host == ".":
        return list(command)
    return ["ssh", "-o", "BatchMode=yes", host, shlex.join(command)]


def _seal(root):
    for path in sorted(root.rglob("*"), reverse=True):
        path.chmod(0o555 if path.is_dir() else 0o444)
    root.chmod(0o555)


def _unseal(root):
    root.chmod(0o755)
    for path in root.rglob("*"):
        path.chmod(0o755 if path.is_dir() else 0o644)


def fetch(host, lock, remote, target):
    """Copy release ``remote`` on ``host`` to ``target`` and verify it.

    Files that a release already in the local store has (same sha256) are
    hard-linked; the others come as one tar stream.
    """
    manifest_bytes = subprocess.run(
        _on(host, "cat", f"{remote}/{MANIFEST}"), check=True, capture_output=True
    ).stdout
    if hashlib.sha256(manifest_bytes).hexdigest() != lock["manifest_sha256"]:
        raise SystemExit(f"{host}:{remote} does not match assets.lock.json")
    entries = json.loads(manifest_bytes)["files"]
    local = {}
    for other in sorted(target.parent.glob("*")):
        if other.name.startswith(".") or not (other / MANIFEST).is_file():
            continue
        for entry in read_manifest(other)["files"]:
            local.setdefault(entry["sha256"], other / entry["path"])
    staging = target.with_name(f".pull-{target.name}")
    if staging.exists():
        _unseal(staging)
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    needed = []
    for entry in entries:
        destination = staging / entry["path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        source = local.get(entry["sha256"])
        if source is None or not source.is_file():
            needed.append(entry["path"])
            continue
        try:
            os.link(source, destination)
        except OSError:
            shutil.copy2(source, destination)
    print(
        f"{len(entries) - len(needed)} files from local releases, {len(needed)} to copy"
    )
    if needed:
        sender = subprocess.Popen(
            _on(host, "tar", "-C", str(remote), "-cf", "-", "-T", "-"),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        receiver = subprocess.Popen(
            ["tar", "-C", str(staging), "-xf", "-"], stdin=sender.stdout
        )
        sender.stdout.close()
        sender.stdin.write("".join(p + "\n" for p in needed).encode())
        sender.stdin.close()
        if receiver.wait() or sender.wait():
            raise SystemExit(f"Copying from {host}:{remote} failed")
    (staging / MANIFEST).write_bytes(manifest_bytes)
    (staging / MARKER).write_text(target.name + "\n")
    if not verify(staging):
        raise SystemExit(f"{staging} does not match its manifest")
    _seal(staging)
    staging.rename(target)


def pull(host, remote_store=None):
    """Make the locked release available in the local store, then link it."""
    lock = paths.lock()
    target = release_dir(lock["release"])
    if not target.exists():
        remote = release_dir(lock["release"], remote_store or paths.STORE)
        fetch(host, lock, remote, target)
    link()


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(
        prog="sim_exam assets", description=__doc__.split("\n")[0]
    )
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("link").add_argument("--force", action="store_true")
    v = commands.add_parser("verify")
    v.add_argument("--quick", action="store_true", help="sizes only")
    d = commands.add_parser("dev")
    d.add_argument("--writable", nargs="*", default=[])
    commands.add_parser("status")
    pub = commands.add_parser("publish")
    pub.add_argument("release")
    pl = commands.add_parser("pull")
    pl.add_argument("host", help="ssh host that has the store")
    pl.add_argument(
        "--remote-store",
        type=Path,
        help=f"store path on the host (default {paths.STORE})",
    )
    pub.add_argument("--note", default="")
    args = p.parse_args(argv)
    if args.command == "link":
        link(args.force)
    elif args.command == "verify":
        sys.exit(0 if verify(quick=args.quick) else 1)
    elif args.command == "dev":
        dev(args.writable)
    elif args.command == "status":
        status()
    elif args.command == "pull":
        pull(args.host, args.remote_store)
    else:
        publish(args.release, note=args.note)
