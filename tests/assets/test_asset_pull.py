"""assets pull and download: copy a release, reuse identical local files,
verify every file against the locked manifest and seal the result."""

import hashlib
import json
import os

import pytest

from sim_exam import asset_store


def make_release(store, release, files):
    root = store / "assets" / "releases" / release
    entries = []
    for relative, data in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        entries.append(
            {
                "path": relative,
                "sha256": hashlib.sha256(data).hexdigest(),
                "size": len(data),
            }
        )
    manifest = asset_store.canonical({"release": release, "files": entries})
    (root / "MANIFEST.json").write_text(manifest)
    (root / "RELEASE").write_text(release + "\n")
    return root, hashlib.sha256(manifest.encode()).hexdigest()


def test_fetch_links_known_files_and_copies_the_rest(tmp_path):
    remote, digest = make_release(
        tmp_path / "remote", "r2", {"a/same.json": b"{}", "b/new.bin": b"\x00new"}
    )
    old, _ = make_release(tmp_path / "local", "r1", {"a/same.json": b"{}"})
    target = old.with_name("r2")
    asset_store.fetch(".", {"manifest_sha256": digest}, remote, target)
    assert (target / "b" / "new.bin").read_bytes() == b"\x00new"
    assert (target / "a" / "same.json").stat().st_ino == (
        old / "a" / "same.json"
    ).stat().st_ino
    assert (target / "RELEASE").read_text() == "r2\n"
    assert asset_store.verify(target)
    assert not os.access(target / "b" / "new.bin", os.W_OK)


def test_fetch_rejects_a_release_that_does_not_match_the_lock(tmp_path):
    remote, _ = make_release(tmp_path / "remote", "r2", {"x.json": b"1"})
    target = tmp_path / "local" / "assets" / "releases" / "r2"
    with pytest.raises(SystemExit, match="does not match"):
        asset_store.fetch(".", {"manifest_sha256": "0" * 64}, remote, target)
    assert not target.exists()


FILES = {
    "MIGRATION.json": b"{}",
    "robot/piper.urdf": b"<robot/>",
    "tasks/a1/big.bin": b"\x01" * 300,
    "tasks/a1/small.bin": b"\x02" * 10,
    "tasks/r1/scene.json": b'{"r": 1}',
}


def packed(tmp_path, files=FILES):
    release, digest = make_release(tmp_path / "maintainer", "r2", files)
    host = tmp_path / "host"
    asset_store.pack(release, host, max_bytes=256)
    return host, host / "releases" / "r2", {"release": "r2", "manifest_sha256": digest}


def test_pack_then_download_from_a_directory_verifies_and_seals(tmp_path):
    host, remote, lock = packed(tmp_path)
    assert (remote / "MANIFEST.json").read_bytes() == (
        tmp_path / "maintainer/assets/releases/r2/MANIFEST.json"
    ).read_bytes()
    index = json.loads((remote / "ARCHIVES.json").read_text())
    names = sorted(a["name"] for a in index["archives"])
    # one archive per task or top directory, split at max_bytes
    assert names == [
        "robot-00.tar",
        "root-00.tar",
        "tasks-a1-00.tar",
        "tasks-a1-01.tar",
        "tasks-r1-00.tar",
    ]
    # packing is deterministic: an unchanged group gives the same archive bytes
    again = asset_store.pack(
        tmp_path / "maintainer/assets/releases/r2", tmp_path / "again", max_bytes=256
    )
    assert (again / "archives/robot-00.tar").read_bytes() == (
        remote / "archives/robot-00.tar"
    ).read_bytes()

    # a local release already has robot/: its archive is never fetched
    old, _ = make_release(
        tmp_path / "store", "r1", {"robot/piper.urdf": FILES["robot/piper.urdf"]}
    )
    (remote / "archives/robot-00.tar").unlink()
    target = old.with_name("r2")
    asset_store.fetch_archives(asset_store._base(str(host)), lock, target)
    assert asset_store.verify(target)
    assert (target / "RELEASE").read_text() == "r2\n"
    assert (target / "robot/piper.urdf").stat().st_ino == (
        old / "robot/piper.urdf"
    ).stat().st_ino
    assert not os.access(target / "tasks/a1/big.bin", os.W_OK)
    leftovers = [p.name for p in target.parent.iterdir()]
    assert sorted(leftovers) == ["r1", "r2"]


def test_download_rejects_a_manifest_that_does_not_match_the_lock(tmp_path):
    host, _, lock = packed(tmp_path)
    target = tmp_path / "store" / "assets" / "releases" / "r2"
    with pytest.raises(SystemExit, match="does not match assets.lock.json"):
        asset_store.fetch_archives(
            asset_store._base(str(host)), {**lock, "manifest_sha256": "0" * 64}, target
        )
    assert not target.exists()


def test_download_rejects_a_changed_archive_and_resumes_after_it(tmp_path):
    host, remote, lock = packed(tmp_path)
    archive = remote / "archives" / "tasks-r1-00.tar"
    good = archive.read_bytes()
    archive.write_bytes(good.replace(b'{"r": 1}', b'{"r": 2}'))
    target = tmp_path / "store" / "assets" / "releases" / "r2"
    base = asset_store._base(str(host))
    with pytest.raises(SystemExit, match="does not match ARCHIVES.json"):
        asset_store.fetch_archives(base, lock, target)
    assert not target.exists()
    archive.write_bytes(good)
    for other in (remote / "archives").glob("*.tar"):  # unpacked by the first run
        if other != archive:
            other.unlink()
    asset_store.fetch_archives(base, lock, target)
    assert asset_store.verify(target)
