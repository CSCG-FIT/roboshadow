"""L2 keeps L1's spatial diversity and ties goals/cameras to sampled roles."""

import importlib
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim_exam.tasks import config, generate_scene


def test_l2_spatial_domains_are_at_least_as_wide_as_l1():
    for task in ["B2", "P3", "S2", "D1", "T1", "D2", "D4", "M2", "T2", "T3"]:
        definition = importlib.import_module(f"sim_exam.tasks.{task.lower()}").CONFIG
        low, high = [config.level_layout(definition, level) for level in (1, 2)]
        if task == "B2":
            assert np.all(
                np.asarray(high["racks"]["row_jitter_m"])
                >= low["racks"]["row_jitter_m"]
            )
            assert high["racks"]["jitter_m"] >= low["racks"]["jitter_m"]
        elif task in {"P3", "S2", "T2"}:
            key = {
                "P3": "staging_jitter_m",
                "S2": "center_jitter_m",
                "T2": "position_jitter_m",
            }[task]
            assert high[key] >= low[key]
            if task == "P3":
                assert high["shuffle_staging"]
        elif task in {"D1", "D2", "T3"}:
            key = "pad_ranges_m" if task == "D2" else "position_ranges_m"
            if task == "T3":
                for a, b in (
                    ("bottle_xy_m", "plug_xy_m"),
                    ("coaster_xy_m", "switch_xy_m"),
                ):
                    for side in ("left", "right"):
                        assert np.all(
                            np.ptp(high[key][b][side], axis=1)
                            >= np.ptp(low[key][a][side], axis=1) - 1e-12
                        )
            else:
                assert high[key] == low[key]
        elif task == "T1":
            for key in ("pan_area_m", "broom_area_m"):
                assert high[key] == low[key]
            assert high["spill"]["area_m"] == low["spill"]["area_m"]
            assert high["spill"]["uniform_fraction"] >= low["spill"]["uniform_fraction"]
        if "side_choices" in low:
            assert set(high["side_choices"]) >= set(low["side_choices"])


@pytest.mark.parametrize(
    "task,key,body",
    [
        ("D1", "pour_side", "source"),
        ("D2", "landing_side", "landing"),
        ("D4", "serving_side", "tray"),
        ("M2", "bowl_side", "bowl"),
        ("T2", "tag_side", "teabag"),
        ("T3", "donor_side", "plug"),
    ],
)
def test_l2_uses_both_actual_sides_with_matching_goals(task, key, body):
    sides = set()
    positions = []
    # Rejection for pad separation narrows a small sample of D1 positions;
    # use enough deterministic seeds to inspect the domain's actual spread.
    # D2 and M2 have one scene-decided goal (goal_mode: scene_objective).
    variants = 1 if task in {"D2", "M2"} else 2
    for seed in range(64 if task == "D1" else 12):
        scene = generate_scene(task, 2, seed, variant=seed % variants)
        roles = scene.config["randomization"]
        side = roles[key]
        sides.add(side)
        bodies = {b["id"]: b for b in scene.bodies}
        assert (bodies[body]["position"][1] > 0) == (side == "left")
        positions.append(bodies[body]["position"][:2])
        if task == "D1":
            observer = roles["observation_side"]
            assert observer != side
            for vessel in ("source", "receiver"):
                np.testing.assert_array_equal(
                    bodies[vessel]["position"][:2],
                    bodies[f"{vessel}_pad"]["position"][:2],
                )
            receiver = bodies["receiver"]
            heading = scene.assets[receiver["asset_id"]]["label_heading_rad"]
            normal = Rotation.from_quat(receiver["quaternion"]).apply(
                [np.cos(heading), np.sin(heading), 0]
            )
            np.testing.assert_allclose(
                normal, [0, 1 if observer == "left" else -1, 0], atol=1e-12
            )
        elif task == "T3":
            checks = {c["id"]: c for c in scene.goal["checkpoints"]}
            assert checks["plug_picked"]["args"]["side"] == side
            assert checks["socket_picked"]["args"]["side"] == roles["receiver_side"]
            assert (
                f"RJ45 plug with your {side} hand and the switch standing on its "
                f"edge with your {roles['receiver_side']} hand"
            ) in " ".join(scene.goal["instruction"].split())
    assert sides == {"left", "right"}
    assert (
        np.ptp(np.asarray(positions)[:, 0])
        > {
            "D1": 0.08,
            "D2": 0.08,
            "D4": 0.03,
            "M2": 0.025,
            "T2": 0.015,
            "T3": 0.10,
        }[task]
    )


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("angle", [0.0, 4.0, 85.0])
def test_mirrored_cabinet_measures_opening_in_its_authored_hinge_frame(seed, angle):
    from sim_exam.tasks.t2.mechanisms import TeaCabinet

    scene = generate_scene("T2", 2, seed, variant=0)
    door = next(b for b in scene.bodies if b["id"] == "tea_door")
    turn = Rotation.from_rotvec(np.asarray(door["joint"]["axis"]) * np.deg2rad(angle))
    quaternion = (Rotation.from_quat(door["quaternion"]) * turn).as_quat()
    measured = SimpleNamespace(orientation=np.array([[quaternion]]))
    env = SimpleNamespace(
        runtime=SimpleNamespace(get_body_state=lambda: measured),
        body_ids={"tea_door": 0},
    )
    cabinet = TeaCabinet(scene)
    cabinet.after_step(env, 0)
    assert cabinet.angle == pytest.approx(angle)
    assert cabinet.maximum == pytest.approx(angle)
    bodies = {b["id"]: b for b in scene.bodies}
    door = bodies["tea_door"]
    closed = Rotation.from_quat(door["quaternion"])
    for site in scene.assets[door["asset_id"]]["grasp_sites"]:
        if site["name"].startswith("leaf_top"):
            assert closed.apply(site["position"])[2] > 0
    if angle == 85:
        leaf = np.asarray(bodies["tea_door"]["position"]) + Rotation.from_quat(
            quaternion
        ).apply([0, -0.165, 0])
        assert leaf[1] * bodies["teabag"]["position"][1] < 0


@pytest.mark.gpu
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("angle", [0.0, 4.0, 85.0])
def test_cabinet_latch_applies_closing_torque_in_both_real_hinge_frames(seed, angle):
    import warp as wp

    from sim_exam.tasks.t2.mechanisms import latch

    scene = generate_scene("T2", 2, seed, variant=0)
    door = next(b for b in scene.bodies if b["id"] == "tea_door")
    closed = Rotation.from_quat(door["quaternion"])
    quaternion = (closed * Rotation.from_euler("z", -angle, degrees=True)).as_quat()
    poses = wp.array(
        [wp.transform(wp.vec3(), wp.quat(*quaternion))],
        dtype=wp.transform,
        device="cuda:0",
    )
    forces = wp.zeros(1, dtype=wp.spatial_vector, device="cuda:0")
    wp.launch(
        latch, 1, inputs=[poses, forces, 0, wp.quat(*closed.as_quat())], device="cuda:0"
    )
    actual = forces.numpy()[0]
    np.testing.assert_array_equal(actual[:3], [0, 0, 0])
    np.testing.assert_allclose(
        actual[3:], closed.apply([0, 0, 0.15]) if angle == 4 else [0, 0, 0], atol=1e-7
    )
