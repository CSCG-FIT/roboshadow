"""S3 appearance changes must not move or replace the physical task."""

import copy

import numpy as np
import pytest

from sim_exam.paths import asset_root
from sim_exam.tasks import generate_scene
from sim_exam.tasks.s3.visuals import pool_manifest


@pytest.mark.parametrize("level", [1, 2, 3])
@pytest.mark.parametrize("variant", [0, 1])
def test_s3_visuals_preserve_physical_scene(monkeypatch, level, variant):
    import sim_exam.tasks.s3 as d1

    # Audit the visual-only layer independently from the later contact revision.
    monkeypatch.setattr(d1, "apply_mesh_contacts", lambda scene: None)
    rendered = generate_scene("S3", level, seed=0, variant=variant)
    monkeypatch.setattr(d1, "apply_visuals", lambda scene: None)
    physical = generate_scene("S3", level, seed=0, variant=variant)
    for field in ["bodies", "regions", "goals", "robots", "mechanisms", "config"]:
        assert getattr(rendered, field) == getattr(physical, field)
    appearance = {
        "visual",
        "preserve_material",
        "provenance",
        "visual_collision_alignment",
    }
    for name, asset in rendered.assets.items():
        assert {k: v for k, v in asset.items() if k not in appearance} == {
            k: v for k, v in physical.assets[name].items() if k not in appearance
        }
        if not asset.get("preserve_material") or not asset["visual"][0].get(
            "path", ""
        ).startswith("tasks/d1/"):
            continue
        part = asset["visual"][0]
        assert (asset_root() / part["path"]).is_file()
        if "item" in next(b["tags"] for b in rendered.bodies if b["asset_id"] == name):
            info = pool_manifest()["models"][asset["model"]]
            bounds = (
                np.array(copy.deepcopy(info["visual_bounds"])) * part["scale"]
                + part["position"]
            )
            half = np.asarray(asset["size"]) / 2
            assert part["scale"] == [info["scale"]] * 3
            assert bounds[0, 2] == pytest.approx(-half[2])
