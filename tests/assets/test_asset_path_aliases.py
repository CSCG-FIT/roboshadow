"""A released asset must retain the digest of paths containing parent segments."""

import hashlib
import json

from sim_exam.core.asset_files import _release_digests, referenced_asset_files
from sim_exam.tasks import generate_scene


def test_development_and_release_record_the_same_digest_for_a_parent_path(
    tmp_path, monkeypatch
):
    root = tmp_path / "assets"
    (root / "models/v1").mkdir(parents=True)
    (root / "models/v2").mkdir()
    (root / "models/v1/item.glb").write_bytes(b"asset fixture")
    digest = hashlib.sha256(b"asset fixture").hexdigest()
    monkeypatch.setenv("SIM_EXAM_ASSETS", str(root))
    path = "models/v2/../v1/item.glb"
    before = referenced_asset_files({"path": path})
    assert before == {path: digest}
    (root / "MANIFEST.json").write_text(
        json.dumps({"files": [{"path": "models/v1/item.glb", "sha256": digest}]})
    )
    _release_digests.cache_clear()
    assert referenced_asset_files({"path": path}) == before


def test_every_d2_product_model_is_covered_by_the_scene_asset_digest():
    scene = generate_scene("S4", 1, 0, variant=0)
    for asset in scene.assets.values():
        if "sku" not in asset:
            continue
        for part in asset["visual"]:
            if part["shape"] == "mesh":
                assert scene.asset_files[part["path"]] == part["sha256"]
