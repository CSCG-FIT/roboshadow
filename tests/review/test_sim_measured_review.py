"""Appearance changes must never substitute goal poses for recorded motion."""

import copy

import pytest

from sim_exam.core.scene import add_body, primitive_asset
from sim_exam.review.measured_render import visual_variant
from tests.scene_cache import generate_scene


def test_visual_variant_preserves_all_recorded_poses_and_allows_static_background():
    scene = generate_scene("example", variant=0)
    other = copy.deepcopy(scene)
    other.assets["cube"]["color"] = "#123456"
    asset = primitive_asset("wall", [1, 1, 0.01], "#eeeeee", collision=[])
    add_body(other, "wall", asset, [1, 1, 1], static=True)
    frames = [(0, {"cube": [0.3, 0, 0.5, 0, 0, 0, 1]})]
    visual_variant(scene, other, frames)
    assert frames[0][1]["cube"] == [0.3, 0, 0.5, 0, 0, 0, 1]
    assert frames[0][1]["wall"] == [1, 1, 1, 0, 0, 0, 1]


@pytest.mark.parametrize("change", ["position", "collision", "mass"])
def test_visual_variant_rejects_physical_scene_changes(change):
    scene = generate_scene("example", variant=0)
    other = copy.deepcopy(scene)
    if change == "position":
        other.bodies[-1]["position"][0] += 0.1
    elif change == "collision":
        other.assets["cube"]["collision"] = []
    else:
        other.assets["cube"]["mass"] *= 2
    with pytest.raises(ValueError):
        visual_variant(scene, other, [])
