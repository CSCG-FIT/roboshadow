"""The tabletop cart must support its load without filling the open tray."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from sim_exam.core.assets import visual_mesh
from sim_exam.core.station import TABLE_TOP_Z
from sim_exam.tasks import generate_scene
from sim_exam.tasks.d2 import lift


def test_cart_contacts_leave_the_tray_open_and_wheels_on_the_table():
    scene = generate_scene("D2", 1, 0)
    cart = next(b for b in scene.bodies if b["id"] == "carrier")
    toy = next(b for b in scene.bodies if b["id"] == "toy")
    asset = scene.assets[cart["asset_id"]]
    mesh = visual_mesh(asset)
    np.testing.assert_allclose(mesh.bounds, asset["bounds"], atol=1e-8)
    assert cart["position"][2] + mesh.bounds[0, 2] == pytest.approx(TABLE_TOP_Z)
    assert mesh.extents[2] < mesh.extents[1]
    assert mesh.visual.kind == "texture"
    hulls = [ConvexHull(part["vertices"]).equations for part in asset["collision"]]
    support = TABLE_TOP_Z + scene.metadata["cart_support_above_table_m"]

    def inside(point):
        return any(np.max(hull @ np.r_[point, 1]) <= 1e-8 for hull in hulls)

    for x in [-0.06, 0, 0.06]:
        for y in [-0.035, 0, 0.035]:
            assert inside([x, y, support - cart["position"][2] - 0.0005])
            assert not inside([x, y, support - cart["position"][2] + 0.003])
    toy_bottom = toy["position"][2] - scene.assets[toy["asset_id"]]["size"][2] / 2
    assert toy_bottom - support == pytest.approx(0.001)


@pytest.mark.parametrize("level", [1, 2, 3])
def test_lift_requires_fifty_millimetres_above_the_new_cart_rest_height(
    level, monkeypatch
):
    scene = generate_scene("D2", level, 0)
    initial = {b["id"]: b for b in scene.bodies}
    ev = SimpleNamespace(scene=scene, stable=lambda *args: True)
    monkeypatch.setattr("sim_exam.core.contacts.held_by", lambda *args: "left")
    state = {
        "bodies": {
            name: {"position": body["position"].copy()}
            for name, body in initial.items()
        }
    }
    # Moving both bodies upwards must not count as lifting the load off its tray.
    state["bodies"]["carrier"]["position"][2] += 0.02
    state["bodies"]["toy"]["position"][2] += 0.02 + 0.049
    assert not lift(ev, state)
    state["bodies"]["toy"]["position"][2] += 0.002
    assert lift(ev, state)
