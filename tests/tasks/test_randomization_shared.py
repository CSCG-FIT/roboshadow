"""Independent random streams and portable drawing recipes are scene contracts."""

import copy
import json
import shutil

import numpy as np
from PIL import Image

from sim_exam import paths
from sim_exam.core.image_recipe import recipe_image
from sim_exam.core.scene import canonical_hash
from sim_exam.tasks.common.randomization import assign_slots, stream


def test_random_streams_do_not_shift_other_dimensions():
    expected = stream(17, "fixture", 2, "layout").random(8)
    stream(17, "fixture", 2, "appearance").random(10000)
    np.testing.assert_array_equal(
        expected, stream(17, "fixture", 2, "layout").random(8)
    )
    assert not np.array_equal(expected, stream(18, "fixture", 2, "layout").random(8))
    assert not np.array_equal(expected, stream(17, "fixture", 3, "layout").random(8))


def test_assignment_backtracks_instead_of_reusing_a_slot():
    candidates = {"a": [0, 1], "b": [1, 2], "c": [0, 2]}
    for seed in range(8):
        assigned = assign_slots(stream(seed, "fixture", 1, "layout"), candidates)
        assert len(set(assigned.values())) == 3
        assert all(slot in candidates[name] for name, slot in assigned.items())


def test_recipe_rebuild_and_source_change(tmp_path, monkeypatch):
    source = paths.asset_path("fonts/DejaVuSans.ttf")
    root = tmp_path / "assets"
    (root / "fonts").mkdir(parents=True)
    shutil.copyfile(source, root / "fonts/DejaVuSans.ttf")
    (root / "icons").mkdir()
    Image.new("RGB", (16, 16), "red").save(root / "icons/item.png")
    monkeypatch.setenv("SIM_EXAM_ASSETS", str(root))
    monkeypatch.setenv("SIM_EXAM_DATA", str(tmp_path / "data"))
    recipe = {
        "size": [128, 96],
        "layers": [
            {
                "kind": "image",
                "image": "icons/item.png",
                "size": [16, 16],
                "xy": [4, 4],
            },
            {
                "kind": "text",
                "font": "fonts/DejaVuSans.ttf",
                "text": "2",
                "size": 24,
                "xy": [70, 30],
            },
            {
                "kind": "polygon",
                "points": [[5, 70], [20, 50], [35, 70]],
                "color": "blue",
            },
        ],
    }
    original = copy.deepcopy(recipe)
    first = recipe_image(recipe)
    restored = json.loads(json.dumps(recipe))
    # Move the cache namespace to emulate replay on a fresh machine.
    monkeypatch.setenv("SIM_EXAM_DATA", str(tmp_path / "other-data"))
    np.testing.assert_array_equal(first, recipe_image(restored))
    assert recipe == original and canonical_hash(recipe) == canonical_hash(restored)
    Image.new("RGB", (16, 16), "green").save(root / "icons/item.png")
    changed = recipe_image(restored)
    assert first.getpixel((8, 8)) != changed.getpixel((8, 8))
    assert first.getpixel((100, 80)) == changed.getpixel((100, 80))
