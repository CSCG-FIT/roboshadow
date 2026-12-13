"""Material transport through both M2 browser and offline exports."""

import json
import struct
from types import SimpleNamespace

import pytest

from sim_exam.core.assets import visual_mesh
from sim_exam.core.station import TABLE_TOP_Z
from sim_exam.core.vulkan import lighting_project, shaded_glb
from sim_exam.tasks.m2 import in_bowl
from tests.scene_cache import generate_scene


def test_glass_transmission_survives_export():
    scene = generate_scene("M2", 1, 0)
    data = shaded_glb(visual_mesh(scene.assets["e4_receiving_bowl"]))
    length = struct.unpack_from("<I", data, 12)[0]
    document = json.loads(data[20 : 20 + length])
    material = document["materials"][0]
    assert (
        material["extensions"]["KHR_materials_transmission"]["transmissionFactor"]
        == 0.95
    )
    assert material["extensions"]["KHR_materials_ior"]["ior"] == 1.45
    assert material["pbrMetallicRoughness"]["metallicFactor"] == 0
    assert "KHR_materials_transmission" in document["extensionsUsed"]


@pytest.mark.parametrize("level", [1, 2, 3])
def test_glass_bowl_project_can_reach_the_surface_behind_both_walls(level):
    scene = generate_scene("M2", level, 0)
    project = lighting_project(scene.metadata["offline_project"])
    # The two glass interfaces and the opaque receiver cannot be reached
    # under the default single-bounce project, regardless of transmission.
    assert project["renderer"]["rtxMaxBounces"] >= 4


@pytest.mark.parametrize(
    "offset,height,stable,expected",
    [
        (0.045, 0.017, True, True),
        (0.060, 0.017, True, False),
        (0.0, 0.045, True, False),
        (0.0, 0.017, False, False),
    ],
)
def test_larger_bowl_requires_ball_clear_of_rim_and_stable(
    offset, height, stable, expected
):
    scene = generate_scene("M2", 1, 0)
    evaluator = SimpleNamespace(scene=scene, stable=lambda *args, **kwargs: stable)
    state = {
        "bodies": {"ball": {"position": [0.23 + offset, 0.24, TABLE_TOP_Z + height]}}
    }
    assert in_bowl(evaluator, state) is expected
