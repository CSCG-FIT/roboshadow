"""The policy observation boundary.

Policies see camera frames, the task instruction and their own arm state (TCP
poses, joint angles, jaw openings). Goal poses, checkpoints, reference renders
and reward internals never leave the simulator: a task that shows its target as
a picture prints it in the scene, where the work cameras see it.
"""

import numpy as np
from scipy.spatial.transform import Rotation


def proprioception(state):
    """Per arm: TCP xyz, wrist xyz-Euler angles and gripper opening (14 values)."""
    values = []
    for side in ["left", "right"]:
        gripper = state.get("grippers", {}).get(side)
        wrist = state["bodies"].get(f"{side}/link6")
        if gripper is None or wrist is None:
            raise ValueError("Policy observations require both physical Piper wrists")
        values.extend(gripper["position"])
        values.extend(Rotation.from_quat(wrist["quaternion"]).as_euler("xyz"))
        values.append(gripper["opening"])
    return np.asarray(values, dtype=np.float32)


def contact_wrenches(state):
    """Net external finger contact force and torque at each TCP, in world axes.

    Native contact torque is about body A's COM and acts on A. Reversing the
    wrench when the finger is body B, then shifting the reference point to the
    TCP, handles both orders including torsional contact moments.
    """
    values = np.zeros((2, 6), dtype=np.float64)
    for index, side in enumerate(["left", "right"]):
        hand = state["grippers"][side]
        fingers = set(hand["finger_bodies"])
        for contact in state.get("contacts", []):
            a, b = contact["a"], contact["b"]
            if (a in fingers) == (b in fingers):
                continue
            wrench = np.asarray(contact["force"], dtype=float) * (
                1 if a in fingers else -1
            )
            body = state["bodies"].get(a, {})
            center = np.asarray(
                body.get("center_of_mass_position", body.get("position", [0, 0, 0]))
            )
            values[index, :3] += wrench[:3]
            values[index, 3:] += wrench[3:] + np.cross(
                center - hand["position"], wrench[:3]
            )
    return values.astype(np.float32)


def policy_observation(scene, frames, time_s, arm_state, joints, *, wrench=None):
    """Validate and package one observation.

    ``frames`` maps camera ids (top/left/right) to uint8 RGB and, for the top
    camera, metric depth. ``arm_state`` is ``proprioception(state)``;
    ``joints`` holds the measured angles of joint1-joint6, left arm first.
    """
    if len(arm_state) != 14 or not np.isfinite(arm_state).all():
        raise ValueError("Expected 14 finite proprioceptive values")
    if np.shape(joints) != (12,) or not np.isfinite(joints).all():
        raise ValueError("Expected 12 finite arm joint angles")
    cameras = {}
    shapes = {c["id"]: (c["height"], c["width"]) for c in scene.cameras}
    for role in ["top", "left", "right"]:
        rgb = np.asarray(frames[role]["rgb"])
        if rgb.shape != (*shapes[role], 3) or rgb.dtype != np.uint8:
            raise ValueError(
                f"Work camera {role} requires its recorded size and uint8 RGB"
            )
        cameras[role] = {"rgb": rgb.copy()}
    depth = np.asarray(frames["top"]["depth"], dtype=np.float32)
    if (
        depth.shape != shapes["top"]
        or not np.isfinite(depth).all()
        or np.any(depth < 0)
    ):
        raise ValueError("Top camera requires finite nonnegative metric depth")
    cameras["top"]["depth"] = depth.copy()

    result = {
        "cameras": cameras,
        "instruction": scene.goal["instruction"],
        "proprioception": np.array(arm_state, dtype=np.float32),
        "joint_positions": np.array(joints, dtype=np.float32),
        "time_s": float(time_s),
    }
    if wrench is not None:
        values = np.array(wrench, dtype=np.float32)
        if values.shape != (2, 6) or not np.isfinite(values).all():
            raise ValueError("Wrench must be two finite six-axis measurements")
        result["wrench"] = values
    return result
