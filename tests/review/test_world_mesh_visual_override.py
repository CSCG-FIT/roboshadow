"""Static rendering meshes may change without changing recorded physics."""

import copy
import json

import pytest

from sim_exam.core.asset_files import scene_asset_files
from sim_exam.core.scene import Scene
from sim_exam.review.episode_render import visual_scene_override


@pytest.mark.parametrize("protected_change", [None, "shared_collision", "digest"])
def test_world_mesh_overlay_verifies_current_and_physical_files(
    tmp_path, monkeypatch, protected_change
):
    monkeypatch.setenv("SIM_EXAM_ASSETS", str(tmp_path))
    directory = tmp_path / "station/lights"
    directory.mkdir(parents=True)
    old_path, new_path = "station/lights/old.glb", "station/lights/new.glb"
    (tmp_path / old_path).write_bytes(b"original-emitter")
    (tmp_path / new_path).write_bytes(b"new-emitter")
    original = Scene("fixture", 1, 0, "test", "world-mesh-overlay", {})
    original.goals = [{}]
    original.metadata["offline_world_meshes"] = [old_path]
    if protected_change == "shared_collision":
        original.assets["part"] = {
            "mass": 1.0,
            "collision": [{"shape": "mesh", "path": old_path}],
        }
    original.asset_files = scene_asset_files(original)
    before = original.to_dict()
    updated = Scene.from_dict(copy.deepcopy(before))
    updated.metadata["offline_world_meshes"] = [new_path]
    if protected_change == "shared_collision":
        (tmp_path / old_path).write_bytes(b"changed-physical-mesh")
    updated.asset_files = scene_asset_files(updated)
    if protected_change == "digest":
        updated.asset_files[new_path] = "0" * 64
    path = tmp_path / "target.json"
    path.write_text(json.dumps(updated.to_dict()))
    if protected_change:
        with pytest.raises(ValueError, match="Visual scene changes .*asset files"):
            visual_scene_override(original, path)
    else:
        result, provenance = visual_scene_override(original, path)
        assert result.to_dict() == updated.to_dict()
        assert result.metadata["offline_world_meshes"] == [new_path]
        assert old_path not in result.asset_files
        assert provenance["physical_scene_unchanged"]
    assert original.to_dict() == before
