"""P4 predicates, peak-force quality and unpowered piece motion ("bursts")."""

import json
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.assets import geometry_mesh
from sim_exam.core.contacts import held_by, robot_side
from sim_exam.core.physics import Mechanism
from sim_exam.core.reward import tolerance_kernel


@lru_cache(maxsize=64)
def _vertices(parts):
    return np.concatenate([geometry_mesh(p).vertices for p in json.loads(parts)])


def world_vertices(scene, state, body):
    actual = state["bodies"][body]
    asset = scene.assets[actual["asset_id"]]
    v = _vertices(json.dumps(asset["collision"], sort_keys=True))
    return Rotation.from_quat(actual["quaternion"]).apply(v) + actual["position"]


def yaw_of(quaternion, axis=(1.0, 0.0, 0.0)):
    d = Rotation.from_quat(quaternion).apply(axis)
    return float(np.arctan2(d[1], d[0]))


def periodic_difference(a, b, period):
    d = (a - b) % period
    return float(min(d, period - d))


def authored(scene, body):
    return next(b for b in scene.bodies if b["id"] == body)


# A released part on a mat is still this long [s]; at the end of L3 all of
# them for ALL_REST_S.
REST_S = 1.0
ALL_REST_S = 2.0
# Clearance [m] between a removed L3 piece and every other piece.
APART_M = 0.005


# -- predicates ------------------------------------------------------------------


def aligned(ev, state, body, yaw, tolerance_rad, period_deg=180, below_z=None):
    """Body local X is within ``tolerance_rad`` of ``yaw`` (mod the period)."""
    actual = state["bodies"].get(body)
    if actual is None:
        return False
    if below_z is not None and (
        world_vertices(ev.scene, state, body)[:, 2].min() > below_z
    ):
        return False
    return (
        periodic_difference(yaw_of(actual["quaternion"]), yaw, np.deg2rad(period_deg))
        <= tolerance_rad
    )


def _local_xy(points, center, yaw):
    """Horizontal ``points`` in a frame at ``center`` turned by ``yaw``."""
    c, s = np.cos(yaw), np.sin(yaw)
    d = np.atleast_2d(np.subtract(points, center))
    return np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]]


def in_slot(ev, state, body, start, end, half_width, entered, below_z):
    """Body origin (the pin's shaft axis) inside the slot leg from ``start``
    to ``end``, at least ``entered`` past ``start``, with the body's lowest
    point still below ``below_z`` (the head under the plate).

    Past the junction square at ``start`` the shaft can only be in this leg
    after turning from the previous one, so the test needs no sample at the
    turn itself and no particular line through it."""
    actual = state["bodies"].get(body)
    if actual is None:
        return False
    if world_vertices(ev.scene, state, body)[:, 2].min() > below_z:
        return False
    axis = np.subtract(end, start)
    length = float(np.linalg.norm(axis))
    yaw = float(np.arctan2(axis[1], axis[0]))
    along, across = _local_xy(actual["position"][:2], start, yaw)[0]
    return bool(entered <= along <= length + half_width and abs(across) <= half_width)


def in_window(
    ev, state, body, center, yaw, half_size, tolerance, head_height, risen_z, below_z
):
    """The pin's head can pass the plate: its footprint (collision vertices
    within ``head_height`` of the pin's lowest local point) lies inside the
    square window of ``half_size`` about ``center`` (turned by ``yaw``),
    within ``tolerance`` of contact penetration, while the pin is still under
    the plate top ``below_z``; or the head already rose to ``risen_z`` inside
    the plate's thickness, which it can only do through the window."""
    actual = state["bodies"].get(body)
    if actual is None:
        return False
    asset = ev.scene.assets[actual["asset_id"]]
    local = _vertices(json.dumps(asset["collision"], sort_keys=True))
    head = local[local[:, 2] <= local[:, 2].min() + head_height + 1e-9]
    world = Rotation.from_quat(actual["quaternion"]).apply(head) + actual["position"]
    if world[:, 2].max() >= risen_z:
        return True
    if world_vertices(ev.scene, state, body)[:, 2].min() > below_z:
        return False
    footprint = _local_xy(world[:, :2], center, yaw)
    return bool(np.all(np.abs(footprint) <= half_size + tolerance))


def cleared_above(ev, state, body, z):
    if body not in state["bodies"]:
        return False
    return bool(world_vertices(ev.scene, state, body)[:, 2].min() >= z)


def rotated(ev, state, body, degrees):
    """Yaw change from the authored pose, in either direction."""
    actual = state["bodies"].get(body)
    if actual is None:
        return False
    initial = authored(ev.scene, body)["quaternion"]
    return periodic_difference(
        yaw_of(actual["quaternion"]), yaw_of(initial), 2 * np.pi
    ) >= np.deg2rad(degrees)


def displaced(ev, state, body, axis, distance):
    actual = state["bodies"].get(body)
    if actual is None:
        return False
    initial = authored(ev.scene, body)["position"]
    return float(np.dot(np.subtract(actual["position"], initial), axis)) >= distance


def beyond(ev, state, body, axis, threshold):
    """Every collision vertex projects past ``threshold`` along ``axis``."""
    if body not in state["bodies"]:
        return False
    return bool(
        (world_vertices(ev.scene, state, body) @ np.asarray(axis)).min() >= threshold
    )


def resting(ev, state, body, region, duration=REST_S):
    """Released on a mat: inside the region footprint, on its floor, stable."""
    if body not in state["bodies"] or held_by(body, state) is not None:
        return False
    spec = ev.scene.regions[region]
    v = world_vertices(ev.scene, state, body)
    offset = np.abs(v[:, :2] - np.asarray(spec["center"][:2]))
    if np.any(offset > np.asarray(spec["half_size"][:2])):
        return False
    if v[:, 2].min() > spec["floor_z"] + 0.006:
        return False
    return ev.stable([body], duration, state, released=True)


def resting_any(ev, state, body, regions, duration=REST_S):
    return any(resting(ev, state, body, r, duration) for r in regions)


def _inside_box(ev, state, body, other, margin):
    """Some collision vertex of ``other`` lies in ``body``'s local bounding box
    grown by ``margin``."""
    actual = state["bodies"][body]
    local = (
        Rotation.from_quat(actual["quaternion"])
        .inv()
        .apply(world_vertices(ev.scene, state, other) - actual["position"])
    )
    asset = ev.scene.assets[actual["asset_id"]]
    own = _vertices(json.dumps(asset["collision"], sort_keys=True))
    low, high = own.min(axis=0) - margin, own.max(axis=0) + margin
    return bool(np.any(np.all((local >= low) & (local <= high), axis=1)))


def apart(ev, state, body, others, margin=APART_M):
    """No contact force with any of ``others`` and no vertex of either inside
    the other's grown bounding box: the piece is out of the assembly, not
    carried along with it."""
    for contact in state.get("contacts", []):
        pair = {contact["a"], contact["b"]}
        if (
            body in pair
            and pair & set(others)
            and np.linalg.norm(contact.get("force", [0] * 6)[:3]) > 1e-6
        ):
            return False
    return not any(
        _inside_box(ev, state, body, o, margin)
        or _inside_box(ev, state, o, body, margin)
        for o in others
        if o != body
    )


def removed(ev, state, body, regions, pieces, key=None):
    """L3: released, still on a mat and apart from every other piece; for a
    piece other than ``key``, the key piece is apart too."""
    others = [p for p in pieces if p != body]
    return (
        resting_any(ev, state, body, regions)
        and apart(ev, state, body, others)
        and (key is None or apart(ev, state, key, [p for p in pieces if p != key]))
    )


def all_removed(ev, state, bodies, regions):
    return all(
        resting_any(ev, state, b, regions, ALL_REST_S)
        and apart(ev, state, b, [o for o in bodies if o != b])
        for b in bodies
    )


# -- quality ---------------------------------------------------------------------


def quality(ev, state):
    measured = (state or {}).get("mechanisms", {}).get("puzzle_contacts", {})
    peaks = measured.get("peak_forces", {})
    touched = measured.get("robot_peak_forces", {})
    # Only pieces the robot has worked on are rated; with none, Q is 0.
    pieces = [
        b["id"]
        for b in ev.scene.bodies
        if "puzzle_piece" in b["tags"] and touched.get(b["id"], 0.0) > 0
    ]
    force_ref = ev.scene.config["params"]["force_ref"]
    values = [tolerance_kernel(peaks.get(p, 0.0), force_ref) for p in pieces]
    return float(np.mean(values)) if values else 0.0, {
        "puzzle_peak_forces_n": peaks,
        "force_ref_n": force_ref,
        "bursts": measured.get("bursts", []),
        "robot_peak_forces_n": measured.get("robot_peak_forces", {}),
    }


class PuzzleContacts(Mechanism):
    """Peak piece-to-puzzle contact force per piece, and unpowered fast motion."""

    name = "puzzle_contacts"
    solver = None

    def __init__(self, scene):
        self.scene = scene
        self.pieces = {b["id"] for b in scene.bodies if "puzzle_piece" in b["tags"]}
        self.puzzle = self.pieces | {
            b["id"]
            for b in scene.bodies
            if {"puzzle_part", "puzzle_fixture"} & set(b["tags"])
        }
        self.peaks = {}
        self.robot_peaks = {}
        self.bursts = []
        self.bursting = set()

    def _measure(self, env):
        batch = env.runtime.get_contacts()
        if batch.force is None:
            return
        totals, robot = {}, {}
        for i, (s0, s1) in enumerate(zip(batch.shape0, batch.shape1)):
            if min(s0, s1) < 0:
                continue
            names = [env.body_labels[int(env.shape_bodies[s])] for s in (s0, s1)]
            piece = next((n for n in names if n in self.pieces), None)
            if piece is None:
                continue
            other = names[1] if names[0] == piece else names[0]
            force = float(np.linalg.norm(batch.force[i, :3]))
            if other in self.puzzle:
                totals[piece] = totals.get(piece, 0.0) + force
            elif robot_side(other):
                robot[piece] = robot.get(piece, 0.0) + force
        for piece, value in totals.items():
            self.peaks[piece] = max(self.peaks.get(piece, 0.0), value)
        for piece, value in robot.items():
            self.robot_peaks[piece] = max(self.robot_peaks.get(piece, 0.0), value)

    def before_substep(self, env, time):
        self._measure(env)

    def after_step(self, env, time):
        self._measure(env)
        native = env.runtime.get_body_state()
        touched = set()
        for contact in env._contact_pairs():
            a, b = contact["a"], contact["b"]
            if bool(robot_side(a)) != bool(robot_side(b)):
                touched.add(b if robot_side(a) else a)
        for piece in self.pieces:
            speed = float(
                np.linalg.norm(native.linear_velocity[0, env.body_ids[piece]])
            )
            if speed > 0.5 and piece not in touched:
                if piece not in self.bursting:
                    self.bursts.append(
                        {"body": piece, "time": time, "speed_mps": speed}
                    )
                self.bursting.add(piece)
            else:
                self.bursting.discard(piece)

    def snapshot(self):
        return {
            "peak_forces": dict(self.peaks),
            "robot_peak_forces": dict(self.robot_peaks),
            "bursts": list(self.bursts),
            "retry_counts": {},
        }
