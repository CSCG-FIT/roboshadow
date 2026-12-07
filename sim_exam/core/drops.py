"""Dropped objects: movable bodies that fall below the table while not held.

``DropCapture`` checks candidates every physics substep inside
``PhysicsEnvironment``; ``DropHistory`` is the shared record, also used by the
reward to validate or reconstruct drops from sampled snapshots. Regions with
``"drop_exempt": true`` (for example a low cabinet shelf) never count as drops.
"""

import copy

import numpy as np

from sim_exam.core.contacts import held_by, origin_velocities

DROP_HEIGHT_M = -0.08


class DropHistory:
    def __init__(self, scene):
        self.scene_hash = scene.scene_hash
        self.sources = {b["id"] for b in scene.bodies if not b["static"]}
        regions = [r for r in scene.regions.values() if r.get("drop_exempt")]
        self.centers = np.array([r["center"] for r in regions]).reshape(-1, 3)
        self.half_sizes = np.array([r["half_size"] for r in regions]).reshape(-1, 3)
        self.events = {}
        self.last_time = None

    def eligible(self, positions):
        positions = np.asarray(positions)
        below = positions[:, 2] < DROP_HEIGHT_M
        if len(self.centers):
            inside = np.all(
                np.abs(positions[:, None, :] - self.centers) <= self.half_sizes,
                axis=2,
            ).any(axis=1)
            below &= ~inside
        return below

    def observe(self, state):
        self.last_time = float(state["time"])
        added = []
        for identity, body in state["bodies"].items():
            if (
                identity not in self.sources
                or identity in self.events
                or not body.get("active", True)
                or not self.eligible([body["position"]])[0]
                or held_by(identity, state) is not None
            ):
                continue
            event = {
                "body": identity,
                "time": self.last_time,
                "position": list(map(float, body["position"])),
            }
            self.events[identity] = event
            added.append(event)
        return added

    def validate(self, state):
        native = state.get("drop_events")
        if not native:
            return None
        try:
            events = native["events"]
            valid = (
                native["schema"] == "sim_exam.drop-events.v1"
                and native["scene_hash"] == self.scene_hash
                and np.isfinite(native["time"])
                and abs(native["time"] - state["time"]) <= 1e-9
                and type(native["count"]) is int
                and native["count"] == len(events)
                and len({e["body"] for e in events}) == len(events)
                and all(
                    e["body"] in self.sources
                    and np.isfinite(e["time"])
                    and 0 <= e["time"] <= native["time"]
                    and np.shape(e["position"]) == (3,)
                    and np.isfinite(e["position"]).all()
                    and self.eligible([e["position"]])[0]
                    for e in events
                )
            )
        except (KeyError, TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError("Drop history must match this scene and observation")
        return native

    def update(self, state):
        native = self.validate(state)
        if native is None:
            return self.observe(state)
        added = []
        for event in native["events"]:
            previous = self.events.get(event["body"])
            if previous is None:
                added.append(event)
            if previous is None or event["time"] < previous["time"]:
                self.events[event["body"]] = copy.deepcopy(event)
        self.last_time = float(state["time"])
        return added

    def records(self):
        return copy.deepcopy(
            sorted(self.events.values(), key=lambda e: (e["time"], e["body"]))
        )

    def snapshot(self, time):
        if self.last_time is None or abs(self.last_time - time) > 1e-9:
            return {}
        return {
            "schema": "sim_exam.drop-events.v1",
            "scene_hash": self.scene_hash,
            "time": float(time),
            "count": len(self.events),
            "events": self.records(),
        }


class DropCapture:
    def __init__(self, scene, model, body_ids, body_labels):
        self.scene, self.model = scene, model
        self.labels = body_labels
        self.names = [b["id"] for b in scene.bodies if not b["static"]]
        self.indices = np.array([body_ids[name] for name in self.names], dtype=np.int32)
        self.offsets = {name: i for i, name in enumerate(self.names)}
        self.remaining = np.ones(len(self.names), dtype=bool)
        self.history = DropHistory(scene)
        self.shape_bodies = np.r_[model.shape_body.numpy(), -1]
        self.com = model.body_com.numpy()
        q_start, dof_start = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
        self.hands = {}
        for side in ["left", "right"]:
            fingers = [f"{side}/link7", f"{side}/link8"]
            joints = [
                i
                for i, name in enumerate(model.joint_label)
                if name.startswith(side + "/")
                and name.rsplit("/", 1)[-1] in {"joint7", "joint8"}
            ]
            if all(f in body_labels for f in fingers) and len(joints) == 2:
                self.hands[side] = {
                    "fingers": [body_labels.index(f) for f in fingers],
                    "coordinates": q_start[joints],
                    "dofs": dof_start[joints],
                }

    def begin(self, time):
        if self.history.last_time is not None and time < self.history.last_time - 1e-9:
            self.history = DropHistory(self.scene)
            self.remaining[:] = True

    def _grasp_state(self, env, poses, candidates, contacts, magnitudes):
        if not self.hands:
            return {}, [], None
        positive = magnitudes > 1e-6
        sentinel = len(self.shape_bodies) - 1
        a = self.shape_bodies[
            np.where(contacts.shape0 >= 0, contacts.shape0, sentinel)
        ][positive]
        b = self.shape_bodies[
            np.where(contacts.shape1 >= 0, contacts.shape1, sentinel)
        ][positive]
        forces = contacts.force[positive] if contacts.force is not None else []
        targets = env.runtime.joint_position_target_buffer.numpy()
        possible = {}
        for side, hand in self.hands.items():
            start = (
                hand["coordinates"]
                if len(targets) == self.model.joint_coord_count
                else hand["dofs"]
            )
            if np.abs(targets[start]).sum() >= 0.065:
                continue
            neighbors = [
                set(b[a == finger]) | set(a[b == finger]) for finger in hand["fingers"]
            ]
            if neighbors[0] & neighbors[1] & set(candidates):
                possible[side] = hand
        if not possible:
            return {}, [], None
        native = env.runtime.get_body_state()
        grippers = {
            side: {
                "closed": True,
                "finger_bodies": [self.labels[i] for i in hand["fingers"]],
                "position": poses[hand["fingers"], :3].mean(axis=0, dtype=np.float64),
                "linear_velocity": origin_velocities(
                    native, hand["fingers"], self.com
                ).mean(axis=0),
            }
            for side, hand in possible.items()
        }
        finger_ids = {i for hand in possible.values() for i in hand["fingers"]}
        pairs = [
            {
                "a": self.labels[x] if x >= 0 else "world",
                "b": self.labels[y] if y >= 0 else "world",
                "force": force,
            }
            for x, y, force in zip(a, b, forces)
            if x in finger_ids or y in finger_ids
        ]
        return grippers, pairs, native

    def observe(self, env, time, contacts, magnitudes):
        if (
            self.history.last_time is not None
            and time <= self.history.last_time + 1e-10
        ):
            return
        self.history.last_time = float(time)
        if not self.remaining.any():
            return
        poses = env.runtime.state.body_q.numpy()
        selected = np.flatnonzero(
            self.remaining & self.history.eligible(poses[self.indices, :3])
        )
        selected = [i for i in selected if self.names[i] not in env.inactive_bodies]
        if not selected:
            return
        candidates = self.indices[selected]
        grippers, pairs, native = self._grasp_state(
            env, poses, candidates, contacts, magnitudes
        )
        bodies = {}
        for index in candidates:
            body = {"position": poses[index, :3], "quaternion": poses[index, 3:]}
            if native is not None:
                body.update(
                    linear_velocity=native.linear_velocity[0, index],
                    angular_velocity=native.angular_velocity[0, index],
                    center_of_mass=self.com[index],
                )
            bodies[self.labels[index]] = body
        state = {
            "time": time,
            "bodies": bodies,
            "grippers": grippers,
            "contacts": pairs,
        }
        for event in self.history.observe(state):
            self.remaining[self.offsets[event["body"]]] = False

    def snapshot(self, time):
        return self.history.snapshot(time)
