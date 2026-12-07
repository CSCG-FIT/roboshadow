"""Scenes record the content digest of every asset file they reference."""

import hashlib
import json

from sim_exam.core import asset_files
from sim_exam.core.scene import Scene
from sim_exam.paths import asset_path
from sim_exam.tasks import generate_scene


def test_generated_scene_records_referenced_files_and_urdf_meshes():
    scene = generate_scene("P3", 1, 0)
    files = scene.asset_files
    urdf = scene.robots[0]["urdf"]
    assert urdf in files
    meshes = [
        p for p in files if p.startswith(urdf.rsplit("/", 1)[0]) and p.endswith(".obj")
    ]
    assert meshes, "URDF meshes are recorded"
    for relative in list(files)[:5]:
        data = asset_path(relative).read_bytes()
        assert files[relative] == hashlib.sha256(data).hexdigest()
    restored = Scene.from_dict(json.loads(json.dumps(scene.to_dict())))
    assert restored.scene_hash == scene.scene_hash
    assert restored.config_hash == scene.config_hash


def test_scene_hash_follows_asset_content(tmp_path, monkeypatch):
    (tmp_path / "tasks/x").mkdir(parents=True)
    part = tmp_path / "tasks/x/part.json"
    part.write_text("{}")
    monkeypatch.setenv("SIM_EXAM_ASSETS", str(tmp_path))
    scene = Scene("X", 1, 0, "test", "x", {})
    scene.assets = {"part": {"visual": [{"path": "tasks/x/part.json"}], "id": "part"}}
    scene.metadata = {"note": "not/a/file"}
    scene.asset_files = asset_files.scene_asset_files(scene)
    assert list(scene.asset_files) == ["tasks/x/part.json"]
    before = scene.scene_hash
    part.write_text('{"changed": true}')
    scene.asset_files = asset_files.scene_asset_files(scene)
    assert scene.scene_hash != before


def test_metadata_sources_are_provenance_and_not_hashed(tmp_path, monkeypatch):
    (tmp_path / "tasks/x").mkdir(parents=True)
    recording = tmp_path / "tasks/x/recording.json"
    recording.write_text("{}")
    monkeypatch.setenv("SIM_EXAM_ASSETS", str(tmp_path))
    scene = Scene("X", 1, 0, "test", "x", {})
    scene.metadata = {"rig": {"source": {"recordings": ["tasks/x/recording.json"]}}}
    assert asset_files.scene_asset_files(scene) == {}
    scene.metadata["layout"] = "tasks/x/recording.json"
    assert list(asset_files.scene_asset_files(scene)) == ["tasks/x/recording.json"]


def test_benchmark_scenes_do_not_hash_the_recordings_the_rig_came_from():
    from sim_exam.core.station import real_rig

    source = real_rig()["source"]
    files = generate_scene("P3", 1, 0).asset_files
    assert not {source["recording"], *source["same_rig"]} & set(files)
    assert {robot["urdf"] for robot in real_rig()["robots"].values()} <= set(files)
