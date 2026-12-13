"""The widened sweep remains bounded and free of whole-item overlap."""

import itertools

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim_exam.core.scene import scene_bounds
from sim_exam.tasks import generate_scene
from sim_exam.tasks.t1 import LEVEL_LAYOUTS, SPILL, footprint, overlaps
from sim_exam.tasks.t1.assets import catalog


@pytest.mark.parametrize("level", [1, 2, 3])
@pytest.mark.parametrize("split", ["train", "test"])
def test_scatter_seeds_preserve_valid_layouts(level, split):
    layouts, centres = set(), set()
    for seed in range(8):
        scene = generate_scene("T1", level, seed, split=split, variant=0)
        debris = [b for b in scene.bodies if "debris" in b.get("tags", ())]
        assert len(debris) == 35
        shapes = []
        for body in debris:
            kind = next(t[7:] for t in body["tags"] if t.startswith("debris_"))
            yaw = Rotation.from_quat(body["quaternion"]).as_euler("xyz")[2]
            shape = footprint(kind, body["position"][:2], yaw)
            assert np.all(shape[0] >= SPILL[level]["area"][0])
            assert np.all(shape[0] <= SPILL[level]["area"][1])
            shapes.append(shape)
        assert not any(overlaps(a, b) for a, b in itertools.combinations(shapes, 2))
        layouts.add(tuple(tuple(b["position"]) for b in debris))
        centres.add(str(scene.config["randomization"]["pile_centers"]))
    assert len(layouts) == len(centres) == 8


def test_l1_tools_and_piles_vary_independently_over_the_wider_safe_corridor():
    pan_xy, broom_xy, centers = [], [], []
    spec = LEVEL_LAYOUTS[1]
    for seed in range(32):
        scene = generate_scene("T1", 1, seed, variant=0)
        bodies = {body["id"]: body for body in scene.bodies}
        pan, broom, rack = [bodies[name] for name in ("pan", "broom", "rack")]
        pan_xy.append(pan["position"][:2])
        broom_xy.append(broom["position"][:2])
        np.testing.assert_allclose(rack["position"][:2], broom["position"][:2])
        for name, domain in (
            ("pan", spec["pan_area_m"]),
            ("broom", spec["broom_area_m"]),
        ):
            xy = bodies[name]["position"][:2]
            assert np.all(np.asarray(xy) >= domain[0]) and np.all(
                np.asarray(xy) <= domain[1]
            )
        table_lo, table_hi = scene_bounds(
            bodies["table"], scene.assets[bodies["table"]["asset_id"]]
        )
        for body in (pan, broom, rack):
            lo, hi = scene_bounds(body, scene.assets[body["asset_id"]])
            assert np.all(lo[:2] > table_lo[:2]) and np.all(hi[:2] < table_hi[:2])
        assert scene.goal["targets"][0]["position"] == pan["position"]
        area = np.asarray(scene.config["randomization"]["scatter_area_m"])
        lip_y = (
            pan["position"][1]
            + Rotation.from_quat(pan["quaternion"]).apply(
                [catalog()["dustpan"]["mouth_x_m"], 0, 0]
            )[1]
        )
        front = rack["position"][1] + catalog()["rack"]["bounds_m"][0][1]
        assert area[0, 1] >= lip_y + spec["spill"]["lip_clearance_m"] - 1e-12
        assert area[1, 1] <= front - spec["spill"]["rack_clearance_m"] + 1e-12
        assert area[1, 1] - area[0, 1] > 0.20
        for center in scene.config["randomization"]["pile_centers"].values():
            assert np.all(center >= area[0]) and np.all(center <= area[1])
            centers.append(center)
        for body in scene.bodies:
            if "debris" not in body["tags"]:
                continue
            kind = next(t[7:] for t in body["tags"] if t.startswith("debris_"))
            yaw = Rotation.from_quat(body["quaternion"]).as_euler("xyz")[2]
            bounds = footprint(kind, body["position"][:2], yaw)[0]
            assert np.all(bounds >= area[0]) and np.all(bounds <= area[1])
    # Distinguish the wider independent domains from the original 40x20 mm
    # pan and 70x50 mm broom jitters, or translating the whole arrangement.
    assert np.all(np.ptp(pan_xy, axis=0) > [0.08, 0.05])
    assert np.all(np.ptp(broom_xy, axis=0) > [0.14, 0.12])
    assert np.all(np.ptp(np.asarray(broom_xy) - pan_xy, axis=0) > [0.18, 0.14])
    assert np.all(np.ptp(centers, axis=0) > [0.18, 0.14])
