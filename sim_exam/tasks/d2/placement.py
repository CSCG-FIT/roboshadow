"""Measured, released and fully contained placement on the D2 coaster."""

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.contacts import robot_contact_bodies

# The goblet must stand within MAX_TILT_DEG of the coaster normal, its whole
# footprint EDGE_MARGIN_M inside the coaster edge and its lowest point within
# SEAT_TOLERANCE_M of the coaster top, for STILL_S. The instruction quotes them.
MAX_TILT_DEG = 5
EDGE_MARGIN_M = 0.001
SEAT_TOLERANCE_M = 0.002
STILL_S = 2.0


def placement_valid(scene, state):
    bodies = state.get("bodies", {})
    if not {"toy", "landing"}.issubset(bodies):
        return False
    cup, pad = bodies["toy"], bodies["landing"]
    authored = {b["id"]: b for b in scene.bodies}
    cup_asset = scene.assets[authored["toy"]["asset_id"]]
    pad_asset = scene.assets[authored["landing"]["asset_id"]]
    cup_rotation = Rotation.from_quat(cup["quaternion"])
    pad_rotation = Rotation.from_quat(pad["quaternion"])
    axis = pad_rotation.inv().apply(cup_rotation.apply([0, 0, 1]))
    if axis[2] < np.cos(np.deg2rad(MAX_TILT_DEG)):
        return False
    vertices = np.concatenate(
        [np.asarray(part["vertices"]) for part in cup_asset["collision"]]
    )
    local = pad_rotation.inv().apply(
        cup_rotation.apply(vertices) + cup["position"] - np.asarray(pad["position"])
    )
    # Include the bowl's full projection, not just the narrower foot centre.
    half = np.asarray(pad_asset["size"]) / 2
    if np.any(np.max(abs(local[:, :2]), axis=0) > half[:2] - EDGE_MARGIN_M):
        return False
    if abs(local[:, 2].min() - half[2]) > SEAT_TOLERANCE_M:
        return False
    if "toy" in robot_contact_bodies(state):
        return False
    # Physics runs always carry the integrated pad sensor; single synthetic
    # states (unit tests) fall back to summing the contact manifold.
    sensor = state.get("mechanisms", {}).get("pad_support")
    if sensor is not None:
        if sensor["sample_duration_s"] <= 0 or sensor["robot_contact_peak_n"] > 1e-5:
            return False
        # Native contacts can briefly report no load at the final substep even
        # while the cup rests still. The integrated impulse covers that gap.
        support = sensor["mean_force_n"]
        return bool(
            np.isfinite(support) and support > authored["toy"]["mass"] * 9.81 * 0.5
        )
    up = pad_rotation.apply([0, 0, 1])
    support = sum(
        (1 if c["a"] == "toy" else -1) * np.dot(c.get("force", [0] * 6)[:3], up)
        for c in state.get("contacts", [])
        if {c["a"], c["b"]} == {"toy", "landing"}
    )
    return bool(support > authored["toy"]["mass"] * 9.81 * 0.5)


def placed_on_pad(ev, state):
    window = [s for s in ev.history if s["time"] >= state["time"] - STILL_S - 1e-8]
    return (
        placement_valid(ev.scene, state)
        and all(placement_valid(ev.scene, s) for s in window)
        and ev.stable(["toy"], STILL_S, state, released=True)
    )
