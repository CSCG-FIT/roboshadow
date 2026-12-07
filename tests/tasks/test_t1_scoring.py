"""T1 scores the share swept in by tiers; 80% earns full credit and success."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim_exam.core.reward import RewardEvaluator
from sim_exam.core.state import initial_state
from sim_exam.tasks import generate_scene


def final_state(first=16, second=12, gap=0.003, variant=0):
    scene = generate_scene("T1", 1, 0, variant=variant)
    state = initial_state(scene)
    state["time"] = 1.0
    state["mechanisms"] = {
        "sweep": {
            "both_tools_held": True,
            "continuous_sweeping_grip": True,
            "max_sweeping_gap_m": gap,
            "hand_touched_debris": [],
        }
    }
    pan = np.array(state["bodies"]["pan"]["position"])
    for i in [*range(first), *range(20, 20 + second)]:
        state["bodies"][f"debris_{i:02}"]["position"] = (pan + [0, 0, 0.006]).tolist()
    return scene, state


def test_eighty_percent_of_each_pile_earns_full_marks():
    scene, state = final_state()
    report = RewardEvaluator(scene).observe(state)
    assert report["SR"] == 1 and report["P"] == pytest.approx(1)
    assert report["Q"] == 1 and report["Score"] == pytest.approx(100)
    assert report["extra_metrics"]["collected_ratio"] == pytest.approx(28 / 35)


def test_credit_grows_with_the_share_swept_in():
    # 12 of 20 beans and 9 of 15 mixed items: 60% each, twelve of the
    # sixteen 5% tiers in both piles and in the held-level check.
    scene, state = final_state(12, 9)
    report = RewardEvaluator(scene).observe(state)
    assert report["SR"] == 0
    assert report["P"] == pytest.approx(12 / 16)
    assert report["Score"] == pytest.approx(100 * 12 / 16)
    achieved = {c["id"] for c in report["checkpoints"] if c["achieved_at"]}
    assert {"pile_0_collected_60", "pile_1_collected_60", "pan_level_60"} <= achieved
    assert not achieved & {"pile_0_collected_65", "pile_1_collected_65"}


def test_second_pile_cannot_score_ahead_of_the_first():
    scene, state = final_state(4, 15)
    report = RewardEvaluator(scene).observe(state)
    assert report["P"] == pytest.approx(4 / 16)
    assert report["stage_scores"]["pile_1"] == pytest.approx(4 / 16)


def test_spilled_debris_lowers_quality_only():
    from sim_exam.core.station import TABLE_TOP_Z

    scene, state = final_state()
    # Five of the items left out of the pan fall off the table.
    for i in [16, 17, 18, 19, 32]:
        state["bodies"][f"debris_{i:02}"]["position"][2] = TABLE_TOP_Z - 0.1
    report = RewardEvaluator(scene).observe(state)
    assert report["SR"] == 1 and report["Q"] == pytest.approx(30 / 35)
    assert report["Score"] == pytest.approx(100 * (0.5 + 0.5 * 30 / 35))


def test_untouched_episode_has_zero_quality():
    scene, state = final_state(0, 0)
    report = RewardEvaluator(scene).observe(state)
    assert report["P"] == 0 and report["Q"] == 0


def test_opening_the_lid_alone_leaves_quality_at_zero():
    scene = generate_scene("T1", 3, 0)
    state = initial_state(scene)
    state["time"] = 1.0
    state["mechanisms"] = {"sweep": {"max_lid_deg": 90, "lid_deg": 90}}
    report = RewardEvaluator(scene).observe(state)
    lid = next(c for c in report["checkpoints"] if c["id"] == "lid_opened")
    assert lid["achieved_at"] is not None and report["Q"] == 0


def test_explanatory_metadata_cannot_remove_missed_debris_from_scoring():
    scene, state = final_state()
    before = scene.scene_hash
    scene.metadata["debris"] = [f"debris_{i:02}" for i in range(16)]
    assert scene.scene_hash == before
    report = RewardEvaluator(scene).observe(state)
    assert report["extra_metrics"]["collected_ratio"] == pytest.approx(28 / 35)


def lifted_state(count=28, height=0.20, tilt_deg=0.0):
    from sim_exam.core.station import TABLE_TOP_Z

    scene = generate_scene("T1", 2, 0)
    state = initial_state(scene)
    state["time"] = 1.0
    pan = state["bodies"]["pan"]
    pan["position"][2] = TABLE_TOP_Z + height
    rotation = Rotation.from_quat(pan["quaternion"]) * Rotation.from_euler(
        "y", tilt_deg, degrees=True
    )
    pan["quaternion"] = rotation.as_quat().tolist()
    for name in scene.metadata["debris"][:count]:
        state["bodies"][name]["position"] = (
            np.array(pan["position"]) + rotation.apply([0, 0, 0.006])
        ).tolist()
    return scene, state


@pytest.mark.parametrize(
    "count,height,tilt_deg,achieved",
    [
        (28, 0.20, 0, True),
        (27, 0.20, 0, False),
        (35, 0.18, 0, False),
        (35, 0.20, 12, False),
        (28, 0.20, 10, True),
    ],
)
def test_l2_full_lift_requires_eighty_percent_height_and_level(
    count, height, tilt_deg, achieved
):
    scene, state = lifted_state(count, height, tilt_deg)
    report = RewardEvaluator(scene).observe(state)
    lifted = next(c for c in report["checkpoints"] if c["id"] == "lifted_level")
    assert (lifted["achieved_at"] is not None) == achieved


@pytest.mark.parametrize("rejected", ["moving", "hand_grabbed"])
def test_l2_lift_still_excludes_moving_or_hand_grabbed_debris(rejected):
    scene, state = lifted_state()
    if rejected == "moving":
        state["bodies"]["debris_00"]["linear_velocity"] = [0.03, 0, 0]
    else:
        state["mechanisms"] = {"sweep": {"hand_grabbed_debris": ["debris_00"]}}
    report = RewardEvaluator(scene).observe(state)
    lifted = next(c for c in report["checkpoints"] if c["id"] == "lifted_level")
    assert lifted["achieved_at"] is None


def test_l2_can_complete_with_seven_items_left_on_the_table():
    scene, state = lifted_state()
    evaluator = RewardEvaluator(scene)
    assert evaluator.observe(state)["P"] == pytest.approx(0.5)
    state["time"] = 2.0
    destination = np.array(state["bodies"]["bin"]["position"]) + [0, 0, 0.05]
    for name in scene.metadata["debris"][:28]:
        state["bodies"][name]["position"] = destination.tolist()
    report = evaluator.observe(state)
    assert report["SR"] == 1 and report["P"] == pytest.approx(1)
    assert report["Q"] == 1


def test_l2_partial_bin_scores_its_share():
    # 20 of 35 items binned (57%, eleven of sixteen tiers) after a full lift.
    scene, state = lifted_state()
    evaluator = RewardEvaluator(scene)
    evaluator.observe(state)
    state["time"] = 2.0
    destination = np.array(state["bodies"]["bin"]["position"]) + [0, 0, 0.05]
    for name in scene.metadata["debris"][:20]:
        state["bodies"][name]["position"] = destination.tolist()
    report = evaluator.observe(state)
    assert report["SR"] == 0
    assert report["P"] == pytest.approx(0.5 + 0.5 * 11 / 16)


@pytest.mark.parametrize(
    "first,second,gap", [(15, 12, 0.003), (20, 11, 0.003), (16, 12, 0.0031)]
)
def test_each_pile_and_maximum_gap_remain_required(first, second, gap):
    scene, state = final_state(first, second, gap)
    assert RewardEvaluator(scene).observe(state)["SR"] == 0


def test_hand_grabbed_debris_does_not_count_toward_collection():
    scene, state = final_state()
    state["mechanisms"]["sweep"]["hand_grabbed_debris"] = ["debris_00"]
    assert RewardEvaluator(scene).observe(state)["SR"] == 0


def test_glancing_finger_contact_is_not_a_direct_grasp_shortcut():
    scene, state = final_state()
    state["mechanisms"]["sweep"].update(
        hand_touched_debris=["debris_00"], hand_grabbed_debris=[]
    )
    assert RewardEvaluator(scene).observe(state)["SR"] == 1


def test_historical_dual_grasp_cannot_replace_current_grip():
    scene, state = final_state()
    state["mechanisms"]["sweep"].update(
        ever_both_tools_held=True, both_tools_held=False
    )
    assert RewardEvaluator(scene).observe(state)["SR"] == 0


def test_momentary_grip_chatter_during_sweeping_no_longer_gates_success():
    scene, state = final_state()
    state["mechanisms"]["sweep"].update(
        both_tools_held=True, continuous_sweeping_grip=False
    )
    assert RewardEvaluator(scene).observe(state)["SR"] == 1


def mechanism_fixture(monkeypatch):
    import importlib
    from types import SimpleNamespace

    module = importlib.import_module("sim_exam.tasks.t1.mechanisms")

    scene = generate_scene("T1", 1, 0)
    tracking = module.Sweep(scene)
    labels = [b["id"] for b in scene.bodies]
    tracking.tool = labels.index("broom")
    positions = np.array([b["position"] for b in scene.bodies])
    rotations = np.array([b["quaternion"] for b in scene.bodies])
    native = SimpleNamespace(
        position=positions[None],
        orientation=rotations[None],
        linear_velocity=np.zeros((1, len(labels), 3)),
        angular_velocity=np.zeros((1, len(labels), 3)),
    )
    contacts = []
    env = SimpleNamespace(
        body_labels=labels,
        body_ids={n: i for i, n in enumerate(labels)},
        runtime=SimpleNamespace(get_body_state=lambda: native),
        _contact_pairs=lambda: contacts,
        _grippers=lambda *args: {},
    )
    held = {"broom": "left", "pan": "right"}
    monkeypatch.setattr(module, "held_by", lambda body, state: held.get(body))
    return tracking, env, held, contacts, native


def test_mechanism_clears_current_grip_after_physical_contact_is_lost(monkeypatch):
    tracking, env, held, _, _ = mechanism_fixture(monkeypatch)
    tracking.after_step(env, 0)
    assert tracking.snapshot()["both_tools_held"]
    held.pop("broom")
    tracking.after_step(env, 0.1)
    assert not tracking.snapshot()["both_tools_held"]
    assert tracking.snapshot()["ever_both_tools_held"]


def test_continuous_grip_starts_at_real_bristle_contact_not_mere_approach(
    monkeypatch,
):
    tracking, env, held, contacts, _ = mechanism_fixture(monkeypatch)
    held.pop("broom")
    tracking.after_step(env, 0)
    assert not tracking.snapshot()["sweeping"]
    assert tracking.snapshot()["continuous_sweeping_grip"]
    held["broom"] = "left"
    contacts.append({"a": "broom", "b": "debris_00", "force": [0.02, 0, 0]})
    tracking.after_step(env, 0.1)
    assert tracking.snapshot()["sweeping"]
    assert tracking.snapshot()["broom_contacted_debris"] == ["debris_00"]
    assert tracking.snapshot()["continuous_sweeping_grip"]
    held.pop("broom")
    tracking.after_step(env, 0.2)
    assert not tracking.snapshot()["continuous_sweeping_grip"]
    held["broom"] = "left"
    tracking.after_step(env, 0.3)
    assert tracking.snapshot()["both_tools_held"]
    assert not tracking.snapshot()["continuous_sweeping_grip"]


def test_lifting_the_broom_clear_ends_the_sweeping_interval(monkeypatch):
    from sim_exam.core.station import TABLE_TOP_Z

    tracking, env, _, contacts, native = mechanism_fixture(monkeypatch)
    contacts.append({"a": "broom", "b": "debris_00", "force": [0.02, 0, 0]})
    tracking.after_step(env, 0)
    assert tracking.snapshot()["sweeping"]
    contacts.clear()
    native.position[0, tracking.tool, 2] = TABLE_TOP_Z + 0.02
    tracking.after_step(env, 0.1)
    assert not tracking.snapshot()["sweeping"]


def test_rigid_broom_bristles_rest_on_the_table():
    from sim_exam.core.station import TABLE_TOP_Z

    scene = generate_scene("T1", 1, 0)
    broom = next(b for b in scene.bodies if b["id"] == "broom")
    asset = scene.assets[broom["asset_id"]]
    assert "soft_pad" not in asset
    bristles = asset["collision"][0]
    bottom = broom["position"][2] + bristles["position"][2] - bristles["size"][2] / 2
    assert 0 <= bottom - TABLE_TOP_Z < 0.0005
    assert scene.config["params"]["physics_solver"] == "mujoco"


def test_broom_visual_matches_support_and_has_a_closed_grip():
    import trimesh

    from sim_exam.paths import asset_path
    from sim_exam.tasks.t1.assets import broom_asset

    asset = broom_asset()
    visual = trimesh.load(
        asset_path(asset["visual"][0]["path"]), force="scene", process=False
    )
    grip = next(
        mesh
        for mesh in visual.geometry.values()
        if mesh.visual.material.name == "C3 broom rubber grip"
    )
    merged = grip.copy()
    merged.merge_vertices()
    assert merged.is_watertight and merged.is_winding_consistent
    assert np.isfinite(grip.vertex_normals).all()
    assert np.allclose(np.abs(grip.vertex_normals).max(axis=1), 1)
    assert grip.visual.material.baseColorFactor[3] == 255

    tuft = next(
        mesh
        for mesh in visual.geometry.values()
        if mesh.visual.material.name == "C3 nylon broom bristles"
    )
    merged = tuft.copy()
    merged.merge_vertices(merge_tex=True, merge_norm=True)
    assert merged.is_watertight and merged.is_winding_consistent
    tips = tuft.vertices[tuft.vertices[:, 2] < 0.001]
    contact = asset["collision"][0]
    center, half = np.array(contact["position"]), np.array(contact["size"]) / 2
    assert np.allclose(tips[:, :2].min(axis=0), (center - half)[:2], atol=1e-6)
    assert np.allclose(tips[:, :2].max(axis=0), (center + half)[:2], atol=1e-6)
    # Separated round fibres intentionally leave air gaps. Guard volumetric
    # coverage while keeping the bundle visibly porous rather than solid.
    assert 0.1 < merged.volume / np.prod(contact["size"]) < 0.6
    assert tuft.visual.material.metallicFactor == 0
    assert tuft.visual.material.metallicRoughnessTexture is not None
    stock = next(
        mesh
        for mesh in visual.geometry.values()
        if mesh is not grip and mesh is not tuft
    )
    # No second surface may share the sleeve's top cap.
    assert stock.bounds[1, 2] < grip.bounds[1, 2] - 0.001


def test_l3_lid_is_a_free_hinge_without_a_scripted_button():
    scene = generate_scene("T1", 3, 0)
    ids = {b["id"] for b in scene.bodies}
    assert "button" not in ids
    lid = next(b for b in scene.bodies if b["id"] == "lid")
    assert lid["joint"]["type"] == "revolute"
    assert lid["joint"]["upper"] > np.pi / 2


def test_wider_l1_requires_gathering_and_l2_l3_keep_their_disposal_work():
    # L1 now broadens independent tool and debris layouts. The higher-level
    # difficulty comes from measured transport, pouring and lid operation;
    # their rectangular spill envelopes need not contain every L1 layout.
    scene = generate_scene("T1", 1, 0, variant=0)
    points = np.array(
        [b["position"][:2] for b in scene.bodies if "debris" in b["tags"]]
    )
    assert np.all(np.ptp(points, axis=0) > [0.24, 0.20])
    pan = next(b for b in scene.bodies if b["id"] == "pan")
    outside_mouth = np.count_nonzero(abs(points[:, 0] - pan["position"][0]) > 0.09)
    assert outside_mouth > len(points) * 0.2
    assert {c["predicate"] for c in generate_scene("T1", 2, 0).goal["checkpoints"]} == {
        "sweep_collected",
        "sweep_lifted",
        "sweep_in_bin",
    }
    assert {c["predicate"] for c in generate_scene("T1", 3, 0).goal["checkpoints"]} == {
        "sweep_collected",
        "sweep_lid",
        "sweep_in_bin",
    }
