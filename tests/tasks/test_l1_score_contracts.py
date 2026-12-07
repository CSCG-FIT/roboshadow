"""L1 success and grading inputs must survive history and scene serialization."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from sim_exam.core.reward import RewardEvaluator
from sim_exam.core.scene import canonical_hash
from sim_exam.core.state import initial_state
from sim_exam.tasks import d3, generate_scene
from sim_exam.tasks.s2.brush import Brush
from sim_exam.tasks.s2.objects import paper_surface_z


@pytest.mark.parametrize(
    "violation", ["displaced", "knocked_over", "returned_after_moving"]
)
def test_s1_l1_rechecks_other_pieces_after_the_checkpoint_was_earned(violation):
    scene = generate_scene("S1", 1, 0, variant=0)
    evaluator = RewardEvaluator(scene)
    # These two checkpoints can legitimately be earned at the first grasp.
    evaluator.first_achieved = {"grasp_piece": 0.0, "others_undisturbed": 0.1}
    state = initial_state(scene)
    target = scene.goal["targets"][0]
    state["bodies"][target["body"]].update(
        position=target["position"], quaternion=target["quaternion"]
    )
    if violation == "displaced":
        state["bodies"]["context_red"]["position"][0] += 0.08
    elif violation == "knocked_over":
        state["mechanisms"] = {"chess": {"maximum_tilt_rad": {"context_red": 1.2}}}
    else:
        state["mechanisms"] = {
            "chess": {"maximum_initial_offset_m": {"context_red": 0.08}}
        }
    for index in range(12):
        measured = copy.deepcopy(state)
        measured["time"] = index * 0.1
        report = evaluator.observe(measured)
    assert report["P"] == 1 and report["SR"] == 0


def test_d3_l1_reference_time_changes_config_hash_and_quality(monkeypatch):
    original = generate_scene("D3", 1, 0, variant=0)
    monkeypatch.setitem(d3.CONFIG["levels"][1]["layout"], "reference_time_s", 60)
    changed = generate_scene("D3", 1, 0, variant=0)
    assert original.scene_hash == changed.scene_hash
    assert original.config_hash != changed.config_hash

    def quality(scene):
        evaluator = SimpleNamespace(scene=scene, first_achieved={"path_4": 1})
        return d3.time_quality(evaluator, {"time": 75.0})[0]

    assert quality(original) < 1 and quality(changed) == 1


def test_d3_l1_ignores_unhashed_route_width_and_time_annotations():
    scene = generate_scene("D3", 1, 0, variant=0)
    route = np.asarray(scene.config["randomization"]["route_xy"])
    outward = route[-1] / np.linalg.norm(route[-1])
    tangent = np.array([-outward[1], outward[0]])

    def measured(time, radius, height):
        return {
            "time": time,
            "bodies": {
                "maze_disk": {"position": [0, 0, 0], "quaternion": [0, 0, 0, 1]},
                "ball": {"position": [*(radius * outward + 0.008 * tangent), height]},
            },
        }

    previous, after = measured(1.0, 0.129, 0.003), measured(1.1, 0.16, -0.07)
    evaluator = SimpleNamespace(
        scene=scene, history=[previous, after], first_achieved={"path_4": 1}
    )
    assert d3.section(evaluator, after, 4)
    quality = d3.time_quality(evaluator, {"time": 75.0})
    original_hash = scene.config_hash
    scene.metadata.update(
        route_xy=(-route).tolist(), corridor_width_m=0.001, reference_time_s=1000
    )
    assert scene.config_hash == original_hash
    assert d3.section(evaluator, after, 4)
    assert d3.time_quality(evaluator, {"time": 75.0}) == quality
    scene.config["randomization"]["route_xy"][0][0] += 0.05
    assert scene.config_hash != original_hash


def test_s2_l1_brush_uses_the_hashed_paper_geometry():
    scene = generate_scene("S2", 1, 0, variant=0)
    surface = paper_surface_z(scene)
    signature = scene.scene_hash, canonical_hash(scene.goal), scene.config_hash
    scene.metadata["paper_z"] += 0.01
    assert Brush(scene).paper_z == surface
    assert (
        scene.scene_hash,
        canonical_hash(scene.goal),
        scene.config_hash,
    ) == signature
    paper = next(body for body in scene.bodies if body["id"] == "paper")
    paper["position"][2] += 0.007
    assert scene.scene_hash != signature[0]
    assert Brush(scene).paper_z == pytest.approx(surface + 0.007)
