"""Measured Hanoi legality; this observer never moves or constrains a body."""

import copy

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.contacts import robot_contact_bodies
from sim_exam.core.physics import Mechanism


class HanoiRules:
    """Track legal moves from measured column membership and disk departures.

    ``moving`` identifies disks that left their last supported pose;
    ``landed`` identifies released disks with measured upward support on a
    column. Neither input is a robot command or a proposed future placement.
    """

    def __init__(self, pegs, rings, source, target):
        self.pegs, self.rings = tuple(pegs), tuple(rings)
        if (
            len(self.pegs) != 3
            or len(set(self.pegs)) != 3
            or not self.rings
            or len(set(self.rings)) != len(self.rings)
            or source not in self.pegs
            or target not in self.pegs
            or source == target
        ):
            raise ValueError("Hanoi needs three columns and distinct source/target")
        self.source, self.target = source, target
        self.rank = {ring: index for index, ring in enumerate(self.rings)}
        self.stacks = {peg: [] for peg in self.pegs}
        self.stacks[source] = list(self.rings)
        self.active = None
        self.moves, self.violations = [], []
        self.last_time = None

    def _violate(self, time, reason, **details):
        self.violations.append(dict(time_s=time, reason=reason, **details))

    def observe(
        self, time, locations, moving=(), landed=(), off_pegs=(), moved_pegs=()
    ):
        """Consume one actual observation, latching the first rule violation."""
        if (
            not np.isfinite(time)
            or time < 0
            or (self.last_time is not None and time < self.last_time)
        ):
            raise ValueError("Hanoi observations need finite monotonic times")
        if set(locations) != set(self.rings) or any(
            peg is not None and peg not in self.pegs for peg in locations.values()
        ):
            raise ValueError("Hanoi observation has unknown disks or columns")
        moving, landed, off_pegs = set(moving), set(landed), set(off_pegs)
        if (moving | landed | off_pegs) - set(self.rings):
            raise ValueError("Hanoi observation refers to an unknown disk")
        self.last_time = time
        if self.violations:
            return
        if moved_pegs:
            self._violate(time, "column_moved", pegs=sorted(moved_pegs))
            return
        expected = {ring: peg for peg, stack in self.stacks.items() for ring in stack}
        departures = moving | {
            ring for ring, peg in expected.items() if locations[ring] != peg
        }
        if self.active is not None:
            departures.discard(self.active["body"])
            if departures:
                self._violate(
                    time,
                    "multiple_disks_moved",
                    disks=sorted(departures | {self.active["body"]}),
                )
                return
        elif departures:
            if len(departures) != 1:
                self._violate(time, "multiple_disks_moved", disks=sorted(departures))
                return
            ring = next(iter(departures))
            source = expected[ring]
            if self.stacks[source][-1] != ring:
                self._violate(time, "non_top_disk_moved", body=ring, source=source)
                return
            self.stacks[source].pop()
            self.active = dict(body=ring, source=source, picked_at_s=time)
        if self.active is None:
            return
        ring = self.active["body"]
        if ring in off_pegs:
            self._violate(time, "released_outside_columns", body=ring)
            return
        if ring not in landed:
            return
        destination = locations[ring]
        if destination is None:
            raise ValueError("A landed Hanoi disk must belong to a column")
        stack = self.stacks[destination]
        if stack and self.rank[ring] < self.rank[stack[-1]]:
            self._violate(
                time,
                "larger_on_smaller",
                body=ring,
                destination=destination,
                below=stack[-1],
            )
            return
        source = self.active["source"]
        stack.append(ring)
        if destination != source:
            self.moves.append(
                dict(
                    body=ring,
                    source=source,
                    destination=destination,
                    picked_at_s=self.active["picked_at_s"],
                    placed_at_s=time,
                )
            )
        self.active = None

    def snapshot(self):
        minimum = 2 ** len(self.rings) - 1
        return copy.deepcopy(
            dict(
                legal=not self.violations,
                complete=not self.violations
                and self.active is None
                and self.stacks[self.target] == list(self.rings)
                and len(self.moves) >= minimum,
                source_peg=self.source,
                target_peg=self.target,
                minimum_moves=minimum,
                stacks=self.stacks,
                active=self.active,
                moves=self.moves,
                violations=self.violations,
            )
        )


class HanoiTracking(Mechanism):
    """Observe shaft membership, released support and column foot displacement."""

    name = "hanoi"

    def __init__(self, scene):
        from sim_exam.tasks.r8.geometry import HanoiGeometry

        self.scene = scene
        spec = scene.goal["hanoi"]
        self.geometry = HanoiGeometry(scene)
        self.rules = HanoiRules(
            spec["pegs"], spec["rings"], spec["source_peg"], spec["target_peg"]
        )
        self.settings = scene.config["params"]["hanoi_rules"]
        self.initial = {body["id"]: body for body in scene.bodies}
        self.rest = {
            ring: np.asarray(self.initial[ring]["position"], float)
            for ring in spec["rings"]
        }
        initial_state = {"bodies": self.initial}
        locations = self.geometry.locations(initial_state)
        if any(locations[ring] != spec["source_peg"] for ring in spec["rings"]):
            raise ValueError("Hanoi initial disks must form the source-column tower")
        heights = [
            self.geometry.ring_projected_height(
                initial_state, ring, spec["source_peg"]
            )[0]
            for ring in spec["rings"]
        ]
        if any(first >= second for first, second in zip(heights, heights[1:])):
            raise ValueError("Hanoi initial tower must have the largest disk below")

    def after_step(self, env, time):
        self.observe(env.snapshot())

    def observe(self, state):
        time = float(state["time"])
        locations = self.geometry.locations(state)
        touched = robot_contact_bodies(state)
        movement = self.settings["movement_tolerance_m"]
        column = self.settings["column_tolerance_m"]
        moving = set()
        supported, outside = set(), set()
        for ring in self.rules.rings:
            position = np.asarray(state["bodies"][ring]["position"], float)
            upward, other_upward = 0.0, 0.0
            for contact in state.get("contacts", []):
                if ring not in (contact["a"], contact["b"]):
                    continue
                first = contact["a"] == ring
                other = contact["b"] if first else contact["a"]
                force = np.asarray(contact["force"][:3], float) * (1 if first else -1)
                if not np.isfinite(force).all():
                    raise ValueError("Non-finite measured Hanoi contact force")
                if other == locations[ring] or (
                    other in self.rules.rings
                    and locations[other] == locations[ring]
                    and locations[ring] is not None
                ):
                    upward += force[2]
                elif not other.startswith(("left/", "right/")):
                    other_upward += force[2]
            if ring not in touched and locations[ring] is not None and upward > 0:
                supported.add(ring)
            if np.linalg.norm(position - self.rest[ring]) > movement and (
                ring in touched or ring not in supported
            ):
                moving.add(ring)
            if ring not in touched and locations[ring] is None and other_upward > 0:
                outside.add(ring)
        # A peg counts as moved only when its foot leaves its place (slid,
        # lifted or tipped over). Rocking about the foot while a ring is
        # threaded on is part of placing and is not judged.
        moved_pegs = []
        for peg in self.rules.pegs:
            actual, initial = state["bodies"][peg], self.initial[peg]
            shaft = self.geometry.pegs[peg]
            foot = np.asarray(shaft.origin) + shaft.bounds[0] * np.asarray(shaft.axis)
            actual_foot = Rotation.from_quat(actual["quaternion"]).apply(foot)
            actual_foot += np.asarray(actual["position"])
            initial_foot = Rotation.from_quat(initial["quaternion"]).apply(foot)
            initial_foot += np.asarray(initial["position"])
            if np.linalg.norm(actual_foot - initial_foot) > column:
                moved_pegs.append(peg)
        self.rules.observe(time, locations, moving, supported, outside, moved_pegs)
        for peg, stack in self.rules.stacks.items():
            for ring in stack:
                if ring not in touched and ring in supported and locations[ring] == peg:
                    self.rest[ring] = np.asarray(
                        state["bodies"][ring]["position"], float
                    )

    def snapshot(self):
        return self.rules.snapshot()
