"""B2 thread measurements, predicates and seating quality.

Everything is measured from body poses. A screw (leg or bolt) is *threaded*
once its stud is coaxial with a socket and its thread has advanced past the
first half turn, and *tight* once its shoulder is seated, it is released and
at rest. A bracket is *placed* when its bar lies on the seat's underside with
its panel against the seat's edge, and *fastened* when its bolt is tight on
the bar. The thread itself is ordinary contact geometry; nothing here acts
on it.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.contacts import held_by
from sim_exam.core.reward import tolerance_kernel

# Scaled with the 0.65 furniture: 1.3 mm off-axis still lies inside the
# thread's radial clearance plus lead-in, 2.6 mm is the flange's own tolerance.
COAXIAL_M = 0.0013
BRACKET_M = 0.0026
BRACKET_RAD = 0.05
# A pin resting against its bore wall measures the full radial clearance
# plus the contact model's penetration; the fit is still the real one.
PIN_PLAY_M = 0.0001
# A tight screw is released and still, untouched by the robot, this long [s].
SETTLE_S = 0.5


def socket_frame(scene, state, socket):
    """World mouth point and outward axis of a seat socket."""
    seat = state["bodies"]["seat"]
    asset = scene.assets[seat["asset_id"]]
    rotation = Rotation.from_quat(seat["quaternion"])
    return (
        rotation.apply(asset["sockets"][socket]) + seat["position"],
        rotation.apply([0.0, 0.0, -1.0]),
    )


def engagement(scene, state, body, socket):
    """Seating gap [m], radial offset [m] and tilt [rad] of a screw in a socket.

    The gap is what is left under the shoulder: a bolt's shoulder seats on
    the bar it clamps, the asset's ``standoff_m`` above the socket's mouth.
    """
    screw = state["bodies"].get(body)
    if screw is None:
        return None
    mouth, axis = socket_frame(scene, state, socket)
    offset = np.subtract(screw["position"], mouth)
    height = float(offset @ axis)
    upright = Rotation.from_quat(screw["quaternion"]).apply([0.0, 0.0, 1.0])
    return {
        "gap_m": height - scene.assets[screw["asset_id"]]["standoff_m"],
        "radial_m": float(np.linalg.norm(offset - height * axis)),
        "tilt_rad": float(np.arccos(np.clip(upright @ axis, -1, 1))),
    }


def bracket_error(scene, state, bracket):
    """Position [m] and rotation [rad] error of a bracket from its installed pose."""
    actual = state["bodies"].get(bracket)
    if actual is None:
        return None
    seat = state["bodies"]["seat"]
    installed = scene.metadata["bracket_poses"][bracket]
    seat_rotation = Rotation.from_quat(seat["quaternion"])
    position = seat_rotation.apply(installed["position"]) + seat["position"]
    rotation = seat_rotation * Rotation.from_quat(installed["quaternion"])
    return (
        float(np.linalg.norm(np.subtract(actual["position"], position))),
        float((rotation.inv() * Rotation.from_quat(actual["quaternion"])).magnitude()),
    )


def _screws(ev, tag):
    return [b["id"] for b in ev.scene.bodies if tag in b["tags"]]


def _best(ev, state, socket, tag):
    """The screw tagged ``tag`` that sits deepest in ``socket``, with its measures."""
    best = None
    for body in _screws(ev, tag):
        measured = engagement(ev.scene, state, body, socket)
        if (
            measured is not None
            and measured["radial_m"] <= COAXIAL_M
            and measured["tilt_rad"] <= ev.tolerance["rotation_rad"]
            and (best is None or measured["gap_m"] < best[1]["gap_m"])
        ):
            best = (body, measured)
    return best


def threaded(ev, state, socket, tag, gap):
    """A screw of the right kind is coaxial and screwed in to within ``gap``.

    ``gap`` is less than the height at which a stud rests in the bore before
    it is turned, so dropping the pilot in does not count.
    """
    best = _best(ev, state, socket, tag)
    return best is not None and best[1]["gap_m"] <= gap


def tight(ev, state, socket, tag):
    """Shoulder seated, screw released and at rest."""
    best = _best(ev, state, socket, tag)
    return (
        best is not None
        and best[1]["gap_m"] <= ev.tolerance["position_m"]
        and held_by(best[0], state) is None
        and ev.stable([best[0]], SETTLE_S, state, released=True)
    )


def placed(ev, state, bracket):
    """Bar on the seat's underside, panel against the seat's edge."""
    error = bracket_error(ev.scene, state, bracket)
    if error is None or error[0] > BRACKET_M or error[1] > BRACKET_RAD:
        return False
    actual = state["bodies"][bracket]
    pins = ev.scene.assets[actual["asset_id"]].get("locating_pins")
    if not pins:
        return True
    radial, axial = pin_errors(ev.scene, state, bracket)
    return (
        radial <= pins["radial_clearance_m"] + PIN_PLAY_M
        and axial <= pins["seating_tolerance_m"]
        and error[1] <= np.deg2rad(pins["angle_tolerance_deg"])
    )


def pin_errors(scene, state, bracket):
    """Worst measured two-pin lateral error and flange seating error, metres.

    Both tips must be inside their own bore. A centred bolt alone cannot
    certify the armrest: rotation around it displaces the two locating pins.
    """
    actual, seat = state["bodies"][bracket], state["bodies"]["seat"]
    pins = scene.assets[actual["asset_id"]]["locating_pins"]
    installed = scene.metadata["bracket_poses"][bracket]
    seat_r = Rotation.from_quat(seat["quaternion"])
    target_r = seat_r * Rotation.from_quat(installed["quaternion"])
    target_p = seat_r.apply(installed["position"]) + seat["position"]
    actual_r = Rotation.from_quat(actual["quaternion"])
    points = np.array(
        [[0, s * pins["spacing_m"] / 2, pins["length_m"]] for s in (-1, 1)]
    )
    differences = target_r.inv().apply(
        actual_r.apply(points) + actual["position"] - target_r.apply(points) - target_p
    )
    flange = target_r.inv().apply(np.subtract(actual["position"], target_p))
    return float(np.linalg.norm(differences[:, :2], axis=1).max()), abs(
        float(flange[2])
    )


def fastened(ev, state, bracket, socket, tag):
    return (
        placed(ev, state, bracket)
        and held_by(bracket, state) is None
        and tight(ev, state, socket, tag)
    )


def assembled(ev, state, joints, brackets):
    return all(tight(ev, state, socket, tag) for socket, tag in joints) and all(
        placed(ev, state, bracket) and held_by(bracket, state) is None
        for bracket in brackets
    )


def quality(ev, state):
    """Mean kernel score of each joint's seating gap against the tolerance."""
    tau = ev.tolerance["position_m"]
    scores, gaps = [], {}
    for socket, tag in ev.goal["joints"]:
        best = _best(ev, state, socket, tag)
        if best is None:
            scores.append(0.0)
            continue
        gaps[socket] = best[1]["gap_m"]
        scores.append(tolerance_kernel(max(best[1]["gap_m"], 0.0), tau))
    return float(np.mean(scores)), {"seating_gaps_m": gaps}
