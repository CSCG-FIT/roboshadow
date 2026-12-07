"""Full-body cavity checks and measured shape-to-sorter contact peaks."""

import copy
import json
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.assets import geometry_mesh
from sim_exam.core.contacts import held_by, robot_side
from sim_exam.core.physics import Mechanism
from sim_exam.core.reward import tolerance_kernel
from sim_exam.core.station import TABLE_TOP_Z


@lru_cache(maxsize=32)
def vertices(parts):
    return np.concatenate([geometry_mesh(p).vertices for p in json.loads(parts)])


def inside(scene, state, body, shape):
    actual = state["bodies"].get(body)
    if actual is None:
        return False
    asset = scene.assets[actual["asset_id"]]
    v = vertices(json.dumps(asset["collision"], sort_keys=True))
    world = Rotation.from_quat(actual["quaternion"]).apply(v) + actual["position"]
    region = scene.regions[shape]
    local = world - region["center"]
    # Contact gap is 0.1 mm; the test must not accept clipping through a wall.
    return bool(np.all(np.abs(local) <= np.array(region["half_size"]) + 0.00015))


def inserted(ev, state, body, shape):
    return (
        held_by(body, state) is None
        and inside(ev.scene, state, body, shape)
        and ev.stable([body], 0.3, state)
    )


def oversized_left(ev, state):
    attempted = (
        state.get("mechanisms", {})
        .get("sorter_contacts", {})
        .get("oversized_attempts", [])
    )
    table = next(b for b in ev.scene.bodies if b["id"] == "table")
    half = np.asarray(ev.scene.assets[table["asset_id"]]["size"])[:2] / 2
    for body in (b for b in ev.scene.bodies if "oversized" in b["tags"]):
        identity = body["id"]
        actual = state["bodies"][identity]
        asset = ev.scene.assets[actual["asset_id"]]
        v = vertices(json.dumps(asset["collision"], sort_keys=True))
        world = Rotation.from_quat(actual["quaternion"]).apply(v) + actual["position"]
        if (
            identity in attempted
            or held_by(identity, state) is not None
            or not ev.stable([identity], 0.3, state)
            or abs(world[:, 2].min() - TABLE_TOP_Z) > 0.002
            or np.any(np.abs(world[:, :2] - table["position"][:2]) > half)
        ):
            return False
    return True


def quality(ev, state):
    measured = (state or {}).get("mechanisms", {}).get("sorter_contacts", {})
    peaks = measured.get("peak_forces", {})
    force_ref = ev.scene.config["params"]["force_ref"]
    targets = ev.goal["targets"]
    values = {
        t["body"]: tolerance_kernel(peaks.get(t["body"], 0.0), force_ref)
        for t in targets
    }
    # Q rates the insertions made so far; with none there is nothing to rate.
    inserted = [
        values[t["body"]]
        for t in targets
        if f"insert_{t['cavity']}" in ev.first_achieved
    ]
    extras = {
        # Over every target, untouched blocks at 1: drops below 1 as soon as
        # any press exceeds the limit, and cannot recover.
        "peak_force_quality": float(np.mean(list(values.values()))),
        "insertion_peak_forces_n": peaks,
        "cavity_landing_peak_forces_n": measured.get("landing_peak_forces", {}),
        "sorter_contact_peaks": measured.get("part_peaks", {}),
        "cavity_entries": measured.get("entries", []),
        "oversized_attempts": measured.get("oversized_attempts", []),
    }
    if ev.goal.get("requires_insertion_order"):
        sequence = []
        for event in measured.get("entries", []):
            shape = event["cavity"]
            if event["body"] == f"block_{shape}" and shape not in sequence:
                sequence.append(shape)
        expected = ev.goal["insertion_order"]
        extras["insertion_order_observed"] = sequence
        extras["insertion_order_accuracy"] = sum(
            actual == desired for actual, desired in zip(sequence, expected)
        ) / len(expected)
    return float(np.mean(inserted)) if inserted else 0.0, extras


class SorterContacts(Mechanism):
    name = "sorter_contacts"
    solver = None

    def __init__(self, scene):
        self.scene = scene
        self.peaks = {}
        self.landing_peaks = {}
        # Not scored: block -> part -> "robot"/"free" -> peak and time.
        self.part_peaks = {}
        self.entries = []
        self.cavities = {}
        self.retry_counts = {}
        self.oversized_attempts = set()

    def _measure(self, env, time):
        batch = env.runtime.get_contacts()
        parts = {}
        touched = set()
        if batch.force is not None:
            for i, (s0, s1) in enumerate(zip(batch.shape0, batch.shape1)):
                if min(s0, s1) < 0:
                    continue
                names = [env.body_labels[int(env.shape_bodies[s])] for s in (s0, s1)]
                block = next((n for n in names if n.startswith("block_")), None)
                oversized = next((n for n in names if n.startswith("oversized_")), None)
                sorter = next((n for n in names if n.startswith("sorter_")), None)
                force = float(np.linalg.norm(batch.force[i, :3]))
                if oversized and sorter and force > 0.01:
                    self.oversized_attempts.add(oversized)
                if block and any(robot_side(n) for n in names) and force > 1e-6:
                    touched.add(block)
                if block and sorter:
                    part = "lid" if "_lid_" in sorter else "panel"
                    if sorter == "sorter_base":
                        part = "base"
                    sums = parts.setdefault(block, {})
                    sums[part] = sums.get(part, 0.0) + force
        for body, sums in parts.items():
            # Only a robot link touching the block can press it into the sorter;
            # a released block's impact on the rim or walls is not scored.
            if body in touched and ("lid" in sums or "panel" in sums):
                total = sums.get("lid", 0.0) + sums.get("panel", 0.0)
                self.peaks[body] = max(self.peaks.get(body, 0), total)
            if "base" in sums:
                self.landing_peaks[body] = max(
                    self.landing_peaks.get(body, 0), sums["base"]
                )
            phase = "robot" if body in touched else "free"
            for part, value in sums.items():
                slot = self.part_peaks.setdefault(body, {}).setdefault(part, {})
                if value > slot.get(phase, {}).get("force_n", 0.0):
                    slot[phase] = {"force_n": value, "time": float(time)}

    def before_substep(self, env, time):
        self._measure(env, time)

    def after_step(self, env, time):
        self._measure(env, time)
        native = env.runtime.get_body_state()
        bodies = {
            b["id"]: {
                "position": native.position[0, env.body_ids[b["id"]]].tolist(),
                "quaternion": native.orientation[0, env.body_ids[b["id"]]].tolist(),
                "asset_id": b["asset_id"],
            }
            for b in self.scene.bodies
            if b["id"].startswith("block_")
        }
        for body in bodies:
            cavity = next(
                (
                    shape
                    for shape in self.scene.regions
                    if inside(self.scene, {"bodies": bodies}, body, shape)
                ),
                None,
            )
            if cavity is not None and cavity != self.cavities.get(body):
                self.entries.append({"body": body, "cavity": cavity, "time": time})
                shape = self.scene.assets[bodies[body]["asset_id"]]["shape_name"]
                if cavity != shape:
                    checkpoint = f"insert_{shape}"
                    self.retry_counts[checkpoint] = (
                        self.retry_counts.get(checkpoint, 0) + 1
                    )
            self.cavities[body] = cavity

    def snapshot(self):
        return {
            "peak_forces": dict(self.peaks),
            "landing_peak_forces": dict(self.landing_peaks),
            "part_peaks": copy.deepcopy(self.part_peaks),
            "entries": list(self.entries),
            "retry_counts": dict(self.retry_counts),
            "oversized_attempts": sorted(self.oversized_attempts),
        }


def complete(ev, state):
    return all(
        inserted(ev, state, t["body"], t["cavity"]) for t in ev.goal["targets"]
    ) and oversized_left(ev, state)
