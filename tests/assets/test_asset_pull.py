"""assets pull: copy a release, reuse identical local files, verify and seal."""

import hashlib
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
