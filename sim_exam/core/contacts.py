"""Grasp detection and robot contact incidents.

``held_by`` decides whether a closed gripper stably holds a body. Contact
incidents (docs/evaluation.md):

* an arm-body link (``base_link``-``link5``) pressing on anything, the other
  arm included, with more than ``force_limit`` newtons is a **protective
  stop** with cause ``collision`` (the real arm's collision detection),
* the hand (``link6``-``link8``) pressing on anything else, the other hand
  included, with more than ``force_limit`` newtons is a **press**: one event
  per overload interval, with its duration and peak force. An interval that
  lasts ``hold_limit`` seconds is a **protective stop** with cause
  ``overload``: the real arm disables a joint that keeps pushing at its
  current limit (docs/robot.md), and
* sustained unintended contact longer than ``duration_limit`` seconds is a
  **penalty contact**.

Ordinary fingertip contact and grasps are exempt from the duration rule.
Incidents are measured every physics substep by ``ContactCapture`` so that a
short impact between two 10 Hz reward samples is never missed;
``ContactHistory`` is the reward-side view of the same record.
"""

import copy

import numpy as np
from scipy.spatial.transform import Rotation

FINGERS = ("/link7", "/link8")
HAND = ("/link6", *FINGERS)
SCHEMA = "sim_exam.contact-incidents.v2"


def robot_side(name):
    """``"left"``/``"right"`` for robot links such as ``left/link3``, else None."""
    return name.split("/", 1)[0] if name.startswith(("left/", "right/")) else None


def origin_velocities(native, ids, local_com):
    """Newton reports COM velocities; convert them to body-origin velocities."""
    offset = Rotation.from_quat(native.orientation[0, ids]).apply(local_com[ids])
    return native.linear_velocity[0, ids] - np.cross(
        native.angular_velocity[0, ids], offset
    )


def velocity_at(body, point):
    velocity = np.asarray(body.get("linear_velocity", [0] * 3))
    if point is None or "position" not in body or "angular_velocity" not in body:
        return velocity
    center = np.asarray(body.get("center_of_mass_position", body["position"]))
    if "center_of_mass_position" not in body and "center_of_mass" in body:
        center = center + Rotation.from_quat(body["quaternion"]).apply(
            body["center_of_mass"]
        )
    return velocity + np.cross(body["angular_velocity"], np.asarray(point) - center)


def held_by(body_id, state, *, required_shape=None):
    """Side of the closed gripper whose two fingers stably hold ``body_id``."""
    body = state["bodies"].get(body_id)
    if body is None:
        return None
    for side, gripper in state.get("grippers", {}).items():
        if not gripper.get("closed"):
            continue
        fingers = set()
        for contact in state.get("contacts", []):
            if required_shape is not None and required_shape not in {
                contact.get("shape_a"),
                contact.get("shape_b"),
            }:
                continue
            pair = {contact["a"], contact["b"]}
            if (
                body_id in pair
                and np.linalg.norm(contact.get("force", [0] * 6)[:3]) > 1e-6
            ):
                fingers.update(pair & set(gripper["finger_bodies"]))
        relative_speed = np.linalg.norm(
            velocity_at(body, gripper.get("position"))
            - gripper.get("linear_velocity", [0] * 3)
        )
        if (
            fingers == set(gripper["finger_bodies"])
            and len(fingers) == 2
            and relative_speed < 0.01
        ):
            return side
    return None


def robot_contact_bodies(state):
    """Non-robot bodies receiving a measured contact force from any robot link."""
    touched = set()
    for contact in state.get("contacts", []):
        a, b = contact["a"], contact["b"]
        a_robot, b_robot = bool(robot_side(a)), bool(robot_side(b))
        if a_robot == b_robot:
            continue
        if np.linalg.norm(contact.get("force", [0] * 6)[:3]) > 1e-6:
            touched.add(b if a_robot else a)
    return touched


def _arm_collision(pair):
    """Whether an overload of ``pair`` is a collision of the arm body.

    True when an arm link below the hand (``base_link``-``link5``) takes part;
    False for the hand (``link6``-``link8``) pressing on the environment, a
    task body, its own fingers or the other hand.
    """
    return any(robot_side(name) and not name.endswith(HAND) for name in pair)


# A contact or hand press that pauses for less than this is the same one: a
# body resting against a link, or a hand jammed against a fixture, keeps
# losing and regaining contact for single substeps.
CONTACT_GAP_S = 0.1
# A hand press held this long is an overload stop. The PiPER manual gives no
# current threshold or time; this is the benchmark's choice. On pi0.5 L1
# presses shorter than 1 s peaked at a median 76 N, longer ones at 386 N, far
# past what the real arm can push without its joints disabling (robot.md).
OVERLOAD_HOLD_S = 1.0


class ContactIncidents:
    """Accumulate per-pair robot contact incidents over time."""

    def __init__(
        self,
        force_limit=50.0,
        duration_limit=0.5,
        sustain=0.005,
        hold_limit=OVERLOAD_HOLD_S,
    ):
        self.force_limit, self.duration_limit = force_limit, duration_limit
        # An overload needs the limit exceeded for ``sustain`` seconds. Each
        # sample covers the interval since the previous one, so a coarse (e.g.
        # 0.1 s) sample above the limit still counts at once, while a single
        # 1 ms solver spike (net finger load ~5 N, summed per-point magnitudes
        # > 50 N) does not.
        self.sustain = sustain
        self.hold_limit = hold_limit
        self.over = {}
        self.since = {}
        self.seen = {}
        self.active = set()
        self.pressing = {}
        self.events = []
        self.last_time = None

    def observe(self, time, contacts):
        pairs = {}
        for contact in contacts:
            a, b = contact["a"], contact["b"]
            if a == b or not (robot_side(a) or robot_side(b)):
                continue
            magnitude = float(np.linalg.norm(contact["force"][:3]))
            if magnitude <= 1e-6:
                continue
            # Sum all manifold points, so a body wedged between two links
            # does not cancel out its opposing surface forces.
            pair = tuple(sorted((a, b)))
            pairs[pair] = pairs.get(pair, 0.0) + magnitude
        self.observe_pairs(time, pairs)

    def observe_pairs(self, time, pairs):
        """Observe summed per-pair magnitudes from every solved substep."""
        if self.last_time is not None and time <= self.last_time + 1e-10:
            return
        interval = float("inf") if self.last_time is None else time - self.last_time
        self.last_time = time
        for pair, force in pairs.items():
            self.seen[pair] = time
            if any(name.endswith(FINGERS) for name in pair):
                self.since.pop(pair, None)
                duration = 0.0
            else:
                duration = time - self.since.setdefault(pair, time)
            if force > self.force_limit:
                start = self.over.setdefault(pair, time - interval)
            else:
                self.over.pop(pair, None)
            overloaded = (
                force > self.force_limit and time - start >= self.sustain - 1e-9
            )
            # The first sample covers no measured interval: the overload began now.
            start = start if overloaded and np.isfinite(start) else time
            if not _arm_collision(pair):
                if overloaded:
                    self._press(time, pair, force, start)
            elif overloaded and pair not in self.active:
                self._add(time, pair, "protective_stop", force, time - start)
                self.events[-1]["cause"] = "collision"
                self.active.add(pair)
                continue
            if pair not in self.active and duration > self.duration_limit:
                self._add(time, pair, "contact", force, duration)
                self.active.add(pair)
        # A pair counts as separated only after CONTACT_GAP_S without contact;
        # its contact timer and its recorded incident survive shorter gaps.
        gone = [p for p, last in self.seen.items() if time - last > CONTACT_GAP_S]
        for pair in gone:
            self.seen.pop(pair)
            self.since.pop(pair, None)
            self.active.discard(pair)
        for pair in set(self.over) - set(pairs):
            self.over.pop(pair)
        for pair, state in list(self.pressing.items()):
            if time - state["last"] > CONTACT_GAP_S:
                self.pressing.pop(pair)

    def _add(self, time, pair, kind, force, duration):
        self.events.append(
            {
                "id": len(self.events),
                "kind": kind,
                "pair": list(pair),
                "time": float(time),
                "force": force,
                "duration": float(duration),
            }
        )

    def _press(self, time, pair, force, start):
        """Open or extend the hand press of ``pair``; stop when it lasts too long."""
        state = self.pressing.get(pair)
        if state is None:
            self._add(time, pair, "press", force, time - start)
            state = self.pressing[pair] = {
                "event": self.events[-1],
                "start": start,
                "stopped": False,
            }
            state["event"]["peak_force"] = force
        event = state["event"]
        state["last"] = time
        event["duration"] = float(time - state["start"])
        event["peak_force"] = max(event["peak_force"], force)
        if not state["stopped"] and event["duration"] >= self.hold_limit - 1e-9:
            self._add(time, pair, "protective_stop", force, event["duration"])
            self.events[-1]["cause"] = "overload"
            state["stopped"] = True

    def snapshot(self):
        return {"events": copy.deepcopy(self.events), "count": len(self.events)}


class ContactCapture:
    """Substep incident capture inside ``PhysicsEnvironment``."""

    def __init__(self, scene, model, labels):
        self.scene_hash = scene.scene_hash
        self.labels = [
            labels[b] if b >= 0 else "world" for b in model.shape_body.numpy()
        ]
        self.labels.append("world")
        self.robot_shapes = np.array([bool(robot_side(name)) for name in self.labels])
        self.tracker = ContactIncidents()

    def begin(self, time):
        if self.tracker.last_time is not None and time < self.tracker.last_time - 1e-9:
            self.tracker = ContactIncidents()

    def observe(self, time, contacts, magnitudes, *, extra_contacts=()):
        sentinel = len(self.labels) - 1
        a = np.where(contacts.shape0 >= 0, contacts.shape0, sentinel)
        b = np.where(contacts.shape1 >= 0, contacts.shape1, sentinel)
        selected = np.flatnonzero(
            (magnitudes > 1e-6) & (self.robot_shapes[a] | self.robot_shapes[b])
        )
        self.tracker.observe(
            time,
            [
                {
                    "a": self.labels[a[i]],
                    "b": self.labels[b[i]],
                    "force": contacts.force[i],
                }
                for i in selected
            ]
            + list(extra_contacts),
        )

    def snapshot(self, time):
        if self.tracker.last_time is None or abs(self.tracker.last_time - time) > 1e-9:
            return {}
        return {
            "schema": SCHEMA,
            "scene_hash": self.scene_hash,
            "time": float(time),
            **self.tracker.snapshot(),
        }


class ContactHistory:
    """Reward-side incident record.

    Prefers the substep record carried in the physics snapshot; falls back to
    sampling the snapshot's contacts when stepping bypassed the capture.
    """

    def __init__(self, scene):
        self.scene_hash = scene.scene_hash
        self.tracker = ContactIncidents()
        self.events = []

    def _native(self, state):
        native = state.get("contact_incidents")
        if not native:
            return None
        try:
            valid = (
                native["schema"] == SCHEMA
                and native["scene_hash"] == self.scene_hash
                and abs(native["time"] - state["time"]) <= 1e-9
                and native["count"] == len(native["events"])
                and all(
                    event["id"] == index and 0 <= event["time"] <= native["time"]
                    for index, event in enumerate(native["events"])
                )
            )
        except (KeyError, TypeError):
            valid = False
        if not valid:
            raise ValueError("Contact incidents must match this scene and observation")
        return native

    def update(self, state):
        """Return incidents that are new since the previous update."""
        native = self._native(state)
        if native is None:
            self.tracker.observe(state["time"], state.get("contacts", []))
            native = self.tracker.snapshot()
        added = native["events"][len(self.events) :]
        if len(native["events"]) >= len(self.events):
            self.events = copy.deepcopy(native["events"])
        return copy.deepcopy(added)

    def count(self, kind):
        return sum(event["kind"] == kind for event in self.events)
