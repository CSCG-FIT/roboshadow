"""Versioned, read-only asset releases.

    python -m sim_exam assets download  # fetch the locked release from Hugging Face
    python -m sim_exam assets link      # point <repo>/assets at the locked release
    python -m sim_exam assets verify    # check every file against MANIFEST.json
    python -m sim_exam assets dev [--writable PREFIX ...]
    python -m sim_exam assets status    # files a development tree adds or changes
    python -m sim_exam assets publish RELEASE_ID
    python -m sim_exam assets pack OUTPUT  # lay a release out for a download host
    python -m sim_exam assets pull HOST # copy the locked release over ssh from HOST

A release is a directory ``<store>/assets/releases/<id>/`` holding the files,
``MANIFEST.json`` (path, sha256, size of every file) and ``RELEASE``. It is
made read-only after publishing and never edited again. ``assets.lock.json``
in the repository names the release a commit uses and the SHA-256 of its
``MANIFEST.json``.

A development tree ``.assets-dev/`` mirrors the release and the generator
sources with symlinks; prefixes passed to ``--writable`` are real copies that
asset scripts may overwrite. Publishing copies files that are no longer
symlinks, hard-links (or copies) the rest from the base release, and never
includes source files.

The store defaults to ``~/.local/share/roboshadow`` (``SIM_EXAM_STORE``).
``download`` fills it from the Hugging Face dataset ``ASSET_REPO`` (or any
host or directory with the same layout), where ``pack`` puts each release as
``releases/<id>/`` with the unchanged ``MANIFEST.json``, ``RELEASE``,
``ARCHIVES.json`` and a few tar archives. ``pull`` copies the locked release
over ssh from a host that has it.
"""

import hashlib
import json
import os
import posixpath
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, urlsplit

from sim_exam import paths

MANIFEST = "MANIFEST.json"
MARKER = "RELEASE"
RESERVED = {MANIFEST, MARKER}
ARCHIVES = "ARCHIVES.json"
# Hugging Face dataset repository with the published releases (docs/assets.md).
ASSET_REPO = "CSCG-FIT/roboshadow-assets"
ARCHIVE_BYTES = 1 << 30  # archives are split at about this size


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


def problems(root, quick=False):
    """``(kind, path)`` for every file of ``root`` that disagrees with its manifest."""
    expected = {entry["path"]: entry for entry in read_manifest(root)["files"]}
    actual = {relative for relative, _ in iter_files(root)}
    found = [("missing", p) for p in sorted(set(expected) - actual)]
    found += [("unlisted", p) for p in sorted(actual - set(expected))]
    for relative in sorted(set(expected) & actual):
        path, entry = root / relative, expected[relative]
        if path.stat().st_size != entry["size"]:
            found.append(("size", relative))
        elif not quick and sha256(path) != entry["sha256"]:
            found.append(("sha256", relative))
    return found


def verify(root=None, quick=False):
    root = Path(root or paths.asset_root())
    found = problems(root, quick)
    for kind, relative in found:
        print(kind, relative)
    print(f"{len(read_manifest(root)['files'])} files, {len(found)} problems ({root})")
    return not found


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


def _reuse(staging, entries, releases):
    """Fill ``staging`` from what is already here; return the paths still needed.

    Files already in ``staging`` with the listed size stay (an interrupted
    download resumes; the final check hashes them), files a release in
    ``releases`` has with the same sha256 are hard-linked, anything else in
    ``staging`` is removed.
    """
    listed = {entry["path"] for entry in entries}
    for relative, path in list(iter_files(staging)):
        if relative not in listed:
            path.unlink()
    local = {}
    for other in sorted(releases.glob("*")):
        if other.name.startswith(".") or not (other / MANIFEST).is_file():
            continue
        for entry in read_manifest(other)["files"]:
            local.setdefault(entry["sha256"], other / entry["path"])
    needed = []
    for entry in entries:
        destination = staging / entry["path"]
        if destination.is_file() and destination.stat().st_size == entry["size"]:
            continue
        destination.unlink(missing_ok=True)
        destination.parent.mkdir(parents=True, exist_ok=True)
        source = local.get(entry["sha256"])
        if source is None or not source.is_file():
            needed.append(entry["path"])
            continue
        try:
            os.link(source, destination)
        except OSError:
            shutil.copy2(source, destination)
    return needed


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
    staging = target.with_name(f".pull-{target.name}")
    if staging.exists():
        _unseal(staging)
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    needed = _reuse(staging, entries, target.parent)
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


def archive_group(relative):
    """Archive a release path goes into: ``tasks/<id>``, else its top directory."""
    parts = relative.split("/")
    if len(parts) == 1:
        return "root"
    return "/".join(parts[:2]) if parts[0] == "tasks" else parts[0]


class _Hashing:
    """File reader that hashes what passes through it."""

    def __init__(self, stream):
        self.stream, self.digest = stream, hashlib.sha256()

    def read(self, size=-1):
        block = self.stream.read(size)
        self.digest.update(block)
        return block


def _write_archive(path, root, entries):
    """Uncompressed tar of ``entries``, byte-identical for identical files."""
    with tarfile.open(path, "w", format=tarfile.PAX_FORMAT) as archive:
        for entry in entries:
            info = tarfile.TarInfo(entry["path"])  # mtime, owner 0
            info.size, info.mode = entry["size"], 0o444
            with open(root / entry["path"], "rb") as stream:
                reader = _Hashing(stream)
                archive.addfile(info, reader)
            if reader.digest.hexdigest() != entry["sha256"]:
                raise SystemExit(f"{root / entry['path']} does not match {MANIFEST}")


def pack(source, output, max_bytes=ARCHIVE_BYTES):
    """Lay release ``source`` out as ``<output>/releases/<id>/`` for a download host.

    ``MANIFEST.json`` and ``RELEASE`` are copied unchanged; the files go into
    tar archives, one per ``archive_group`` (split at ``max_bytes``), so a new
    release changes only the archives of the groups it changes.
    ``ARCHIVES.json`` lists every archive's sha256, size and files.
    """
    source = Path(source)
    release = source.name
    manifest_bytes = (source / MANIFEST).read_bytes()
    entries = sorted(json.loads(manifest_bytes)["files"], key=lambda e: e["path"])
    target = Path(output) / "releases" / release
    if target.exists():
        raise SystemExit(f"{target} exists")
    staging = target.with_name(f".pack-{release}")
    if staging.exists():
        shutil.rmtree(staging)
    (staging / "archives").mkdir(parents=True)
    chunks = {}
    for entry in entries:
        group = chunks.setdefault(archive_group(entry["path"]), [[]])
        if group[-1] and sum(e["size"] for e in group[-1]) + entry["size"] > max_bytes:
            group.append([])
        group[-1].append(entry)
    archives = []
    for group, parts in chunks.items():
        for index, part in enumerate(parts):
            name = f"{group.replace('/', '-')}-{index:02d}.tar"
            path = staging / "archives" / name
            _write_archive(path, source, part)
            size = path.stat().st_size
            print(f"{name} {len(part)} files {size / 1e6:.0f} MB")
            archives.append(
                {
                    "name": name,
                    "sha256": sha256(path),
                    "size": size,
                    "files": [e["path"] for e in part],
                }
            )
    (staging / MANIFEST).write_bytes(manifest_bytes)
    (staging / MARKER).write_text(release + "\n")
    index = {
        "schema": "sim_exam.asset-archives.v1",
        "release": release,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "archives": archives,
    }
    (staging / ARCHIVES).write_text(canonical(index))
    staging.rename(target)
    print(f"packed {target} ({len(entries)} files in {len(archives)} archives)")
    return target


def hub_url(repo=ASSET_REPO, revision="main"):
    """Base URL of a Hugging Face dataset revision (``HF_ENDPOINT`` for mirrors)."""
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    return f"{endpoint}/datasets/{repo}/resolve/{quote(revision, safe='')}"


def hub_token():
    """``HF_TOKEN``, or the token ``hf auth login`` stored; None if neither.

    The stored token is looked up as ``huggingface_hub`` does: ``HF_TOKEN_PATH``,
    else ``$HF_HOME/token`` (``HF_HOME`` defaults to ``~/.cache/huggingface``).
    """
    if token := os.environ.get("HF_TOKEN"):
        return token
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    stored = Path(os.environ.get("HF_TOKEN_PATH", home / "token"))
    return stored.read_text().strip() or None if stored.is_file() else None


class _SameHostAuth(urllib.request.HTTPRedirectHandler):
    """Keep the token on redirects within one host only; CDN URLs are signed."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        token = req.unredirected_hdrs.get("Authorization")
        if (
            new
            and token
            and urlsplit(newurl).hostname == urlsplit(req.full_url).hostname
        ):
            new.add_unredirected_header("Authorization", token)
        return new


def _open(url, token=None, start=0):
    request = urllib.request.Request(url, headers={"User-Agent": "roboshadow-assets"})
    if start:
        request.add_header("Range", f"bytes={start}-")
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    return urllib.request.build_opener(_SameHostAuth).open(request, timeout=60)


RETRY_STATUS = {408, 429, 500, 502, 503, 504}


def _get(url, token, destination=None, attempts=5):
    """Bytes at ``url``, or saved to ``destination`` (resuming a ``.part`` file)."""
    part = destination and destination.with_name(destination.name + ".part")
    for attempt in range(attempts):
        start = part.stat().st_size if part and part.exists() else 0
        try:
            with _open(url, token, start) as response:
                if destination is None:
                    return response.read()
                resumed = start and response.status == 206
                with open(part, "ab" if resumed else "wb") as stream:
                    shutil.copyfileobj(response, stream, 1 << 20)
            part.replace(destination)
            return destination
        except urllib.error.HTTPError as error:
            if error.code == 416 and part:  # .part already complete or stale
                part.unlink(missing_ok=True)
            elif error.code not in RETRY_STATUS or attempt == attempts - 1:
                raise SystemExit(f"{url}: HTTP {error.code} {error.reason}") from None
        except OSError as error:  # URLError, timeouts, resets
            if attempt == attempts - 1:
                raise SystemExit(f"{url}: {error}") from None
        time.sleep(2**attempt)
    raise SystemExit(f"{url}: no complete response after {attempts} attempts")


def _base(location):
    """A base URL as given, or a local directory as a ``file://`` URL."""
    if "://" in location:
        return location.rstrip("/")
    return Path(location).expanduser().resolve().as_uri()


def _extract(archive, staging, sizes, wanted):
    """Write the ``wanted`` files of ``archive`` into ``staging``; ignore the rest."""
    wanted = set(wanted)
    with tarfile.open(archive, "r:") as tar:
        for member in tar:
            if member.name not in wanted:
                continue
            if not member.isfile() or member.size != sizes[member.name]:
                raise SystemExit(
                    f"{archive.name}: {member.name} is not the listed file"
                )
            destination = staging / member.name
            part = destination.with_name(destination.name + ".part")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as stream, open(part, "wb") as out:
                shutil.copyfileobj(stream, out, 1 << 20)
            part.replace(destination)
            wanted.discard(member.name)
    if wanted:
        raise SystemExit(
            f"{archive.name} lacks {len(wanted)} files, e.g. {min(wanted)}"
        )


def fetch_archives(base, lock, target, token=None):
    """Download the release ``lock`` names from ``base`` into ``target``.

    ``base`` holds ``releases/<id>/`` as ``pack`` writes it. The manifest must
    match the lock; files a local release already has are hard-linked, and
    only archives with missing files are downloaded, checked against
    ``ARCHIVES.json``, unpacked and deleted one at a time. An interrupted run
    resumes where it stopped. Every file is then checked against the
    manifest before the release is sealed and moved into place.
    """
    release = lock["release"]
    remote = f"{base}/releases/{quote(release)}"
    manifest_bytes = _get(f"{remote}/{MANIFEST}", token)
    if hashlib.sha256(manifest_bytes).hexdigest() != lock["manifest_sha256"]:
        raise SystemExit(f"{remote}/{MANIFEST} does not match assets.lock.json")
    entries = json.loads(manifest_bytes)["files"]
    for entry in entries:
        path = entry["path"]
        if posixpath.normpath(path) != path or path.startswith(("/", "../")):
            raise SystemExit(f"{MANIFEST} lists an unsafe path {path!r}")
    sizes = {entry["path"]: entry["size"] for entry in entries}
    index = json.loads(_get(f"{remote}/{ARCHIVES}", token))
    staging = target.with_name(f".download-{release}")
    staging.mkdir(parents=True, exist_ok=True)  # kept across runs to resume
    needed = set(_reuse(staging, entries, target.parent))
    archived = {path for archive in index["archives"] for path in archive["files"]}
    if needed - archived:
        raise SystemExit(f"{ARCHIVES} lacks {len(needed - archived)} listed files")
    todo = [a for a in index["archives"] if needed.intersection(a["files"])]
    print(
        f"{len(entries) - len(needed)} files present, {len(needed)} to download "
        f"in {len(todo)} archives ({sum(a['size'] for a in todo) / 1e9:.2f} GB)"
    )
    downloads = target.with_name(f".download-{release}-archives")
    downloads.mkdir(exist_ok=True)
    for number, archive in enumerate(todo, 1):
        print(
            f"[{number}/{len(todo)}] {archive['name']} {archive['size'] / 1e6:.0f} MB"
        )
        path = _get(
            f"{remote}/archives/{quote(archive['name'])}",
            token,
            downloads / archive["name"],
        )
        if sha256(path) != archive["sha256"]:
            path.unlink()
            raise SystemExit(f"{archive['name']} does not match {ARCHIVES}; run again")
        _extract(path, staging, sizes, needed.intersection(archive["files"]))
        path.unlink()
    shutil.rmtree(downloads)
    (staging / MANIFEST).write_bytes(manifest_bytes)
    (staging / MARKER).write_text(release + "\n")
    bad = problems(staging)
    if bad:
        for kind, relative in bad:
            print(kind, relative)
            if kind != "missing":
                (staging / relative).unlink()
        raise SystemExit(
            f"{len(bad)} files failed the check and were removed; run again"
        )
    _seal(staging)
    staging.rename(target)
    print(f"{target}: {len(entries)} files verified")


def download(url=None, repo=ASSET_REPO, revision="main"):
    """Make the locked release available in the local store, then link it.

    Downloads from the Hugging Face dataset ``repo`` at ``revision``, or from
    ``url`` (a mirror or a local directory with the same layout).
    """
    lock = paths.lock()
    target = release_dir(lock["release"])
    if not target.exists():
        if url:
            fetch_archives(_base(url), lock, target)
        else:
            fetch_archives(hub_url(repo, revision), lock, target, hub_token())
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
    dl = commands.add_parser(
        "download", help="fetch the locked release from Hugging Face and link it"
    )
    dl.add_argument("--repo", default=ASSET_REPO, help="Hugging Face dataset repo")
    dl.add_argument("--revision", default="main", help="branch, tag or commit")
    dl.add_argument(
        "--url", help="base URL or directory with the same layout, instead of the Hub"
    )
    pk = commands.add_parser("pack", help="lay a release out for a download host")
    pk.add_argument("output", type=Path, help="gets releases/<release>/")
    pk.add_argument("--release", help="release in the store (default: the locked one)")
    pk.add_argument("--max-archive-bytes", type=int, default=ARCHIVE_BYTES)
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
    elif args.command == "download":
        download(args.url, args.repo, args.revision)
    elif args.command == "pack":
        lock = paths.lock()
        source = release_dir(args.release or lock["release"])
        if source.name == lock["release"] and (
            sha256(source / MANIFEST) != lock["manifest_sha256"]
        ):
            raise SystemExit(f"{source / MANIFEST} does not match assets.lock.json")
        pack(source, args.output, args.max_archive_bytes)
    else:
        publish(args.release, note=args.note)
