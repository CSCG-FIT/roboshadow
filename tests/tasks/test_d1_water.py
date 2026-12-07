"""Water-scene, printed-volume and irreversible scoring contracts."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim_exam.core.state import initial_state
from sim_exam.tasks.d1 import amount_ok, quality, volumes
from sim_exam.tasks.d1.glassware import catalog, fill_height, inside, sample_water
from tests.scene_cache import generate_scene


@pytest.mark.gpu
def test_cuda_native_ccd_has_the_configured_candidate_buffer():
    import warp as wp
    from mujoco_warp._src.collision_core import create_collision_context

    from sim_exam.core.physics import PhysicsEnvironment

    scene = generate_scene("D1", 1, 0)
    # Retain both physical hands, including their pads and mounted cameras.
    with PhysicsEnvironment(scene, device="cuda:0") as env:
        native = env.runtime._world.solver.rigid_solver.mjw_data
        with wp.ScopedDevice(native.ncollision.device):
            context = create_collision_context(native.naconmax)
        assert context.collision_pair.shape == (8192,)
        assert context.collision_pairid.shape == context.collision_pair.shape
        assert context.collision_worldid.shape == context.collision_pair.shape
        assert env.runtime._world.contacts.rigid_contact_max >= native.naconmax
        assert native.njmax == 8192  # The separate constraint budget is unchanged.


@pytest.mark.parametrize("level", [1, 2, 3])
def test_water_scene_has_imported_open_glassware_and_no_rigid_granules(level):
    scene = generate_scene("D1", level, 0, variant=0)
    assert scene.metadata["material_model"] == "water_sph_v1"
    assert not any(b["id"].startswith("granule_") for b in scene.bodies)
    assert "target_particles" not in scene.goal
    bodies = {b["id"]: b for b in scene.bodies}
    source, receiver = [
        scene.assets[bodies[n]["asset_id"]] for n in ["source", "receiver"]
    ]
    assert "laboratory-glassware-set.zip" == source["provenance"]["source"]
    assert (
        receiver["cavity"]["radius_m"] > source["cavity"]["radius_m"] * 2
        if level < 3
        else receiver["cavity"]["radius_m"] == source["cavity"]["radius_m"]
    )
    for asset in [source, receiver]:
        fluid = [p for p in asset["collision"] if p.get("collision_mode") == "fluid"]
        assert len(fluid) == 1 and fluid[0]["triangle_mesh"]
    points, cell_volume = sample_water(
        source["cavity_profile"], scene.metadata["water"]["initial_volume_ml"]
    )
    assert inside(points, source["cavity_profile"]).all()
    assert len(points) * cell_volume * 1e6 == pytest.approx(
        scene.metadata["water"]["initial_volume_ml"]
    )


def test_imported_print_lines_are_calibrated_in_millilitres():
    for asset in catalog()["vessels"].values():
        for mark, height in asset["marks_ml"].items():
            assert fill_height(asset["profile"], float(mark)) == pytest.approx(
                height, abs=2e-6
            )
            assert asset["calibrated_mark_volumes_ml"][mark] == pytest.approx(
                float(mark), abs=0.1
            )


@pytest.mark.parametrize("level", [1, 2, 3])
def test_each_vessel_and_every_return_goal_fit_their_own_support(level):

    scene = generate_scene("D1", level, 0, variant=0)
    bodies = {b["id"]: b for b in scene.bodies}
    for name in ["source", "receiver"]:
        vessel, pad = bodies[name], bodies[f"{name}_pad"]
        asset, support = scene.assets[vessel["asset_id"]], scene.assets[pad["asset_id"]]
        top = pad["position"][2] + support["size"][2] / 2
        assert top <= vessel["position"][2] <= top + 0.0005 + 1e-10
        radius = max(row[2] for row in asset["cavity_profile"])
        positions = [vessel["position"]]
        if name == "source":
            positions.extend(g["targets"][0]["position"] for g in scene.goals)
        for position in positions:
            offset = np.linalg.norm(np.subtract(position[:2], pad["position"][:2]))
            assert offset + radius < support["size"][0] / 2
    receiver = bodies["receiver"]
    heading = scene.assets[receiver["asset_id"]]["label_heading_rad"]
    facing = Rotation.from_quat(receiver["quaternion"]).apply(
        [np.cos(heading), np.sin(heading), 0]
    )
    side = scene.metadata["scale_observation"]["preferred_camera"]
    np.testing.assert_allclose(facing, [0, 1 if side == "left" else -1, 0], atol=1e-12)
    assert all("return_pad_" not in body for body in bodies)


@pytest.mark.parametrize("level,tolerance", [(2, 0.15), (3, 0.1)])
def test_quantity_variants_use_disjoint_printed_marks(level, tolerance):
    a, b = [generate_scene("D1", level, 0, variant=i) for i in [0, 1]]
    assert a.goal["target_volume_ml"] * (1 + tolerance) < b.goal["target_volume_ml"] * (
        1 - tolerance
    )
    assert a.bodies == b.bodies


def fixture(level, received, spilled=0.0, peak=None):
    scene = generate_scene("D1", level, 0, variant=0)
    state = initial_state(scene)
    total = scene.metadata["water"]["initial_volume_ml"]
    state["time"] = 1.0
    state["mechanisms"] = {
        "water": {
            "source_ml": total - received - spilled,
            "receiver_ml": received,
            "total_ml": total,
            "spilled_ml": spilled,
            "receiver_peak_ml": received if peak is None else peak,
        }
    }
    return SimpleNamespace(scene=scene, goal=scene.goal), state


def test_l1_volume_boundary_preserves_spill_penalty():
    ev, state = fixture(1, 180.0, spilled=20.0)
    assert amount_ok(ev, state)
    assert quality(ev, state)[0] == pytest.approx(0.81)
    state["mechanisms"]["water"]["receiver_ml"] = 179.9
    assert not amount_ok(ev, state)


def test_overpour_cannot_be_undone_and_runtime_requires_measurements():
    ev, state = fixture(2, 100.0, peak=116.0)
    assert not amount_ok(ev, state)
    del state["mechanisms"]
    with pytest.raises(ValueError, match="measured fluid"):
        volumes(ev, state)


@pytest.mark.gpu
def test_cuda_water_retention_density_and_mass_without_granular_bodies():
    from sim_exam.core.physics import PhysicsEnvironment

    scene = generate_scene("D1", 1, 0, variant=0)
    scene.robots = []
    with PhysicsEnvironment(
        scene,
        device="cuda:0",
        robots=False,
    ) as env:
        initial_mass = float(env.model.particle_mass.numpy().sum())
        state = env.step(duration=0.2)
        water = state["mechanisms"]["water"]
        # A static 200 mL load must remain in its open flask. Allow 1% for
        # boundary quadrature, and 3% weak-compressibility density error.
        assert water["source_ml"] >= 198
        assert water["spilled_ml"] == 0
        assert water["fluid_diagnostics"]["density_kg_m3"]["maximum"] < 998 * 1.03
        assert initial_mass == pytest.approx(0.2 * 0.998, rel=1e-6)
        assert env.model.particle_mass.numpy().sum() == pytest.approx(initial_mass)
        assert np.isfinite(env.runtime.get_particle_state().position).all()
        loads = env.runtime.get_coupling_wrenches()
        assert np.isfinite(loads).all()
        assert np.linalg.norm(loads[env.body_ids["source"], :3]) > 0.1
