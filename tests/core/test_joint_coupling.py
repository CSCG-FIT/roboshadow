"""Authored joint equality compliance survives native export before capture."""

from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest

from sim_exam.core.contact_filters import apply_native_joint_couplings


def coupling():
    return {
        "id": "hand",
        "joint_mimic": {
            "joint8": {
                "joint": "joint7",
                "offset": 0.0,
                "multiplier": -1.0,
                "solref": [0.002, 1.0],
                "solimp": [0.9, 0.95, 0.001, 0.5, 2.0],
            }
        },
    }


def native_runtime(mapped):
    import mujoco
    import mujoco_warp
    import warp as wp

    names = (
        ["native_leader", "native_follower", "other"]
        if mapped
        else ["hand_model_joint7", "hand_model_joint8", "other"]
    )
    xml = "<mujoco><worldbody>"
    for name in names:
        xml += (
            f'<body><joint name="{name}" type="slide" axis="0 1 0"/>'
            '<geom type="box" size=".01 .01 .01" mass=".025"/></body>'
        )
    xml += (
        f'</worldbody><equality><joint joint1="{names[1]}" joint2="{names[0]}" '
        'polycoef="0 -1 0 0 0"/>'
        f'<joint joint1="{names[2]}" joint2="{names[0]}"/></equality></mujoco>'
    )
    native = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(native)
    data.qpos[:] = [0.02, -0.02, 0.01]
    with wp.ScopedDevice("cpu"):
        device = mujoco_warp.put_model(native)
        mapping = wp.array(native.jnt_qposadr.astype(np.int32), device="cpu")
    backend = SimpleNamespace(mj_model=native, mjw_model=device, mj_data=data)
    if mapped:
        backend.mj_q_start = mapping
    return SimpleNamespace(
        backend_solver=backend,
        model=SimpleNamespace(
            joint_label=["hand/model/joint7", "hand/model/joint8", "other"]
        ),
        cuda_graph_enabled=False,
    )


@pytest.mark.parametrize("mapped", [True, False])
def test_native_joint_coupling_updates_both_models_without_changing_state(mapped):
    runtime = native_runtime(mapped)
    native = runtime.backend_solver.mj_model
    device = runtime.backend_solver.mjw_model
    state = runtime.backend_solver.mj_data
    qpos, coefficients = state.qpos.copy(), native.eq_data.copy()
    other_ref, other_imp = native.eq_solref[1].copy(), native.eq_solimp[1].copy()
    original_arrays = device.eq_solref, device.eq_solimp

    result = apply_native_joint_couplings(runtime, [coupling()])

    assert len(result["authored_joint_couplings"]) == 1
    np.testing.assert_allclose(native.eq_solref[0], [0.002, 1])
    np.testing.assert_allclose(device.eq_solref.numpy()[0, 0], [0.002, 1])
    np.testing.assert_allclose(device.eq_solimp.numpy()[0, 0], native.eq_solimp[0])
    np.testing.assert_array_equal(native.eq_solref[1], other_ref)
    np.testing.assert_array_equal(native.eq_solimp[1], other_imp)
    np.testing.assert_array_equal(native.eq_data, coefficients)
    np.testing.assert_array_equal(state.qpos, qpos)
    assert native.neq == 2
    assert device.eq_solref is original_arrays[0]
    assert device.eq_solimp is original_arrays[1]


@pytest.mark.gpu
def test_single_motor_keeps_the_passive_finger_coupled_under_load(record_property):
    import newton
    import warp as wp
    from newton.solvers import SolverMuJoCo

    from solver.runtime import (
        NewtonPhysicsConfig,
        RigidSimulation,
        RigidSimulationConfig,
    )

    builder = newton.ModelBuilder()
    SolverMuJoCo.register_custom_attributes(builder)
    joints = []
    for number, initial, active in [(7, 0.02, True), (8, -0.02, False)]:
        body = builder.add_link(
            mass=0.025,
            inertia=wp.mat33(np.eye(3) * 1e-5),
            label=f"hand/link{number}",
        )
        joint = builder.add_joint_prismatic(
            parent=-1,
            child=body,
            axis=(0, 1, 0),
            target_pos=initial,
            target_ke=2000 if active else 0,
            target_kd=0,
            damping=15,
            armature=0.01,
            effort_limit=15,
            limit_lower=0 if active else -0.05,
            limit_upper=0.05 if active else 0,
            label=f"hand/joint{number}",
        )
        builder.joint_q[builder.joint_q_start[joint]] = initial
        builder.add_articulation([joint])
        joints.append(joint)
    builder.add_constraint_mimic(joints[1], joints[0], coef1=-1)
    model = builder.finalize(device="cuda:0")
    model.gravity.zero_()
    config = RigidSimulationConfig(
        physics=NewtonPhysicsConfig(
            solver="mujoco",
            mujoco_native_contacts=True,
            dt=0.001,
            iterations=100,
            mujoco_impratio=10,
            use_cuda_graph=False,
            mujoco_nconmax=64,
            mujoco_njmax=64,
        )
    )
    with closing(RigidSimulation(model, config=config)) as runtime:
        apply_native_joint_couplings(runtime, [coupling()])
        force = np.zeros((model.body_count, 6), dtype=np.float32)
        force[1, 1] = -5.0

        def load(_):
            runtime.state.body_f.assign(force)

        runtime.step(500, before_substep=load)
        coordinates = runtime.get_joint_state().position[0]
        error = abs(float(coordinates[0] + coordinates[1]))
        assert error < 0.0005
        assert (
            model.joint_target_ke.numpy()[model.joint_qd_start.numpy()[joints[1]]] == 0
        )
        record_property("passive_finger_load_n", 5.0)
        record_property("loaded_coupling_error_m", error)


@pytest.mark.gpu
def test_robotless_environment_does_not_configure_missing_mimic_joints():
    from sim_exam.core.physics import PhysicsEnvironment
    from sim_exam.tasks import generate_scene

    with PhysicsEnvironment(
        generate_scene("R1", 1), device="cuda:0", robots=False
    ) as env:
        state = env.step(0.02)
        assert state["metadata"]["robot_count"] == 0
        assert "authored_joint_couplings" not in state["metadata"]
        assert not state["grippers"]
        assert state["time"] == pytest.approx(0.02)
        assert all(
            np.isfinite(body["position"]).all() for body in state["bodies"].values()
        )
