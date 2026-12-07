"""Preserve authored geom masks after Newton's native MuJoCo export.

Newton's collision graph coloring preserves fully excluded body pairs, but
cannot represent every filter between parts of compound bodies. Rebuild only
MuJoCo-Warp's collision lookup tables before the runtime captures its graph.
Authored joint-coupling compliance is restored on existing equality rows too.
The simulator state remains in place.
"""

import numpy as np


def native_solver(runtime):
    """The MuJoCo solver: the backend itself, or a coupled backend's rigid part.

    The MuJoCo+XPBD backends (T2's tea bag) solve every rigid body and joint,
    including the V100's mimic finger, in their MuJoCo ``rigid_solver``.
    """
    backend = runtime.backend_solver
    return getattr(backend, "rigid_solver", None) or backend


def apply_native_collision_filters(runtime, collision_masks):
    """Apply ``Newton shape -> (contype, conaffinity)`` to a native runtime.

    Undeclared shapes retain their existing mutual filters and can contact
    declared shapes, subject to the backend's existing body exclusions. This
    uses the runtime's documented backend escape hatch; no physics is stepped.
    """
    if not collision_masks:
        return None
    if runtime.cuda_graph_enabled:
        raise ValueError("Native collision masks must be set before graph capture")

    import mujoco
    import mujoco_warp
    import warp as wp

    backend = native_solver(runtime)
    native = backend.mj_model
    device_model = backend.mjw_model
    forward = backend.mjc_geom_to_newton_shape.numpy()
    masks = {}
    for row in forward:
        for geom, shape in enumerate(row):
            if int(shape) not in collision_masks:
                continue
            value = tuple(collision_masks[int(shape)])
            if len(value) != 2 or any(
                isinstance(v, bool)
                or not isinstance(v, (int, np.integer))
                or not 0 <= v < 2**31
                for v in value
            ):
                raise ValueError("Native collision masks must be two 31-bit integers")
            if geom in masks and masks[geom] != value:
                raise ValueError(
                    "Shared MuJoCo geoms require identical collision masks"
                )
            masks[geom] = value

    if not masks:
        return None
    used = int(np.bitwise_or.reduce(native.geom_contype, initial=0))
    for contype, affinity in masks.values():
        used |= int(contype) | int(affinity)
    reserved = next(
        (1 << bit for bit in range(30, -1, -1) if not used & (1 << bit)), None
    )
    if reserved is None:
        raise ValueError("No unused collision mask bit for undeclared geometry")

    # Give undeclared shapes a private type bit. Declared affinity accepts it;
    # undeclared affinity excludes it, preserving their existing mutual masks.
    contype = native.geom_contype.copy()
    affinity = native.geom_conaffinity.copy()
    colliding = (contype != 0) | (affinity != 0)
    contype[colliding] |= reserved
    affinity[colliding] &= ~reserved
    for geom, (source_type, source_affinity) in masks.items():
        contype[geom] = source_type
        affinity[geom] = source_affinity | reserved
    native.geom_contype[:] = contype
    native.geom_conaffinity[:] = affinity
    for attribute, values in (
        ("body_contype", contype),
        ("body_conaffinity", affinity),
    ):
        combined = np.zeros(native.nbody, dtype=np.int32)
        np.bitwise_or.at(combined, native.geom_bodyid, values)
        getattr(native, attribute)[:] = combined

    # MuJoCo-Warp filters all candidate pairs when put_model runs. Updating
    # geom masks alone leaves those cached pairs active during every substep.
    before_pairs = device_model.nxn_geom_pair_filtered.shape[0]
    disableflags = native.opt.disableflags
    try:
        # The CPU reference adapter disables MIDPHASE after creating its Warp
        # mirror. Warp cannot import that CPU-only flag; its pair tables do not
        # depend on the flag, and the CPU model keeps its original setting.
        native.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)
        with wp.ScopedDevice(device_model.geom_contype.device):
            rebuilt = mujoco_warp.put_model(native)
    finally:
        native.opt.disableflags = disableflags
    for name in (
        "geom_contype",
        "geom_conaffinity",
        "body_contype",
        "body_conaffinity",
        "nxn_geom_pair",
        "nxn_geom_pair_filtered",
        "nxn_pairid",
        "nxn_pairid_filtered",
        "geom_pair_type_count",
    ):
        setattr(device_model, name, getattr(rebuilt, name))
    device_model.opt.broadphase = rebuilt.opt.broadphase
    return {
        "authored_geom_count": len(masks),
        "reserved_undeclared_type": reserved,
        "candidate_pairs_before": before_pairs,
        "candidate_pairs_after": device_model.nxn_geom_pair_filtered.shape[0],
    }


def apply_native_joint_couplings(runtime, robots):
    """Restore authored compliance on existing native JOINT equality rows.

    Newton exports URDF mimic coefficients but leaves MuJoCo's default equality
    compliance. Match each declared follower/leader to its existing row and update
    the CPU model and the same Warp arrays before graph capture. No constraint,
    actuator, contact, or simulator state is added or changed.
    """
    declared = [robot for robot in robots if robot.get("joint_mimic")]
    if not declared:
        return None
    if runtime.cuda_graph_enabled:
        raise ValueError("Native joint couplings must be set before graph capture")

    import mujoco

    backend = native_solver(runtime)
    native = backend.mj_model
    device_model = backend.mjw_model
    labels = list(getattr(backend, "model", runtime.model).joint_label)
    mapping = getattr(backend, "mj_q_start", None)
    starts = None if mapping is None else np.asarray(mapping.numpy()).reshape(-1)

    def native_joint(robot_id, joint):
        candidates = [
            index
            for index, label in enumerate(labels)
            if label.startswith(f"{robot_id}/") and label.rsplit("/", 1)[-1] == joint
        ]
        if len(candidates) != 1:
            raise ValueError(f"Joint coupling requires one joint {robot_id}/{joint}")
        index = candidates[0]
        if starts is not None and len(starts) == len(labels) and starts[index] >= 0:
            found = np.flatnonzero(native.jnt_qposadr == starts[index])
            if len(found) == 1:
                return int(found[0])
        identity = labels[index].replace("/", "_")
        found = mujoco.mj_name2id(native, mujoco.mjtObj.mjOBJ_JOINT, identity)
        if found < 0:
            raise ValueError(f"Native joint coupling cannot resolve {robot_id}/{joint}")
        return found

    updates = {}
    metadata = []
    for robot in declared:
        for follower, definition in robot["joint_mimic"].items():
            leader = definition["joint"]
            solref = np.asarray(definition["solref"], dtype=float)
            solimp = np.asarray(definition["solimp"], dtype=float)
            coefficients = np.asarray(
                [definition["offset"], definition["multiplier"]], dtype=float
            )
            if (
                solref.shape != (2,)
                or solimp.shape != (5,)
                or not np.isfinite(solref).all()
                or not np.isfinite(solimp).all()
                or not np.isfinite(coefficients).all()
            ):
                raise ValueError("Joint coupling needs finite solref[2] and solimp[5]")
            first = native_joint(robot["id"], follower)
            second = native_joint(robot["id"], leader)
            rows = np.flatnonzero(
                (native.eq_type == mujoco.mjtEq.mjEQ_JOINT)
                & (native.eq_obj1id == first)
                & (native.eq_obj2id == second)
            )
            if len(rows) != 1:
                raise ValueError("Joint coupling requires one existing native equality")
            row = int(rows[0])
            if not np.allclose(
                native.eq_data[row, :2], coefficients, atol=1e-12, rtol=0
            ):
                raise ValueError(
                    "Joint coupling coefficients disagree with native equality"
                )
            values = (solref, solimp)
            if row in updates and any(
                not np.array_equal(a, b) for a, b in zip(updates[row], values)
            ):
                raise ValueError(
                    "Shared native equalities need identical coupling compliance"
                )
            updates[row] = values
            metadata.append(
                {
                    "robot": robot["id"],
                    "follower": follower,
                    "leader": leader,
                    "native_equality": row,
                    "solref": solref.tolist(),
                    "solimp": solimp.tolist(),
                }
            )

    # Validate every declaration before changing either model. assign keeps
    # device-array identities intact for the runtime's later graph capture.
    device_ref = device_model.eq_solref.numpy().copy()
    device_imp = device_model.eq_solimp.numpy().copy()
    if device_ref.ndim != 3 or device_imp.ndim != 3:
        raise ValueError(
            "Native equality compliance must have world/equality/value axes"
        )
    for row, (solref, solimp) in updates.items():
        device_ref[:, row] = solref
        device_imp[:, row] = solimp
    for row, (solref, solimp) in updates.items():
        native.eq_solref[row] = solref
        native.eq_solimp[row] = solimp
    device_model.eq_solref.assign(device_ref)
    device_model.eq_solimp.assign(device_imp)
    return {"authored_joint_couplings": metadata}
