"""Programmatic scoring of an episode (docs/evaluation.md).

``RewardEvaluator`` consumes measured physics snapshots (``PhysicsEnvironment
.snapshot()``) at 10 Hz or slower. There is no caller-supplied success flag.

    P      weighted checkpoints, first achievement is kept (history)
    Q      task quality metric at the latest state, tolerance-kernel scored
    Pt     sum of w_k * time_factor(t_k): each checkpoint discounted by the
           time it was first achieved
    Score  100 * Pt * ((1 - qw) + qw * Q), within [0, 100]
    SR     P == 1, Q >= pass and no protective stop
    Contacts, drops, retries and hand presses are counted, not scored.

A checkpoint is ``{"id", "weight", "predicate", "args", "requires",
"strict_order", "terminal_only"}``. Predicates are looked up in the task's
``predicates`` first, then in ``PREDICATES`` below; each is called as
``predicate(evaluator, state, **args) -> bool``.
"""

from __future__ import annotations

import copy
from collections import defaultdict, deque

import numpy as np

from sim_exam.core.contacts import ContactHistory, held_by, robot_contact_bodies
from sim_exam.core.drops import DropHistory
from sim_exam.core.scene import Scene, rotation_error
from sim_exam.core.timing import remaining_substeps

SAMPLE_PERIOD_S = 0.1
# A checkpoint first achieved in the last LATE_SHARE of the robot's time budget
# keeps a share of its weight easing from 1 down to LATE_FLOOR at the limit.
LATE_SHARE = 0.2
LATE_FLOOR = 0.6


def tolerance_kernel(error, tau, k=1.0):
    """1 within ``tau``, falling linearly to 0 at ``(1 + k) * tau``."""
    if error <= tau:
        return 1.0
    return float(max(0.0, 1 - (error - tau) / (k * tau)))


def time_factor(t, standard_s, limit_s):
    """1 up to ``standard_s``, then a cosine ease down to ``LATE_FLOOR`` at ``limit_s``.

    Flat at both ends: a second late costs almost nothing, the middle of the late
    part the most. ``standard_s`` None: the task scores time itself.
    """
    if standard_s is None or t <= standard_s:
        return 1.0
    late = min(1.0, (t - standard_s) / (limit_s - standard_s))
    return float(LATE_FLOOR + (1 - LATE_FLOOR) * (1 + np.cos(np.pi * late)) / 2)


# -- generic predicates --------------------------------------------------------


def _held(ev, state, body):
    return held_by(body, state) is not None


def _target_error(ev, state, target):
    goal_target = ev.goal["targets"][target]
    body = state["bodies"][goal_target["body"]]
    distance = np.linalg.norm(np.subtract(body["position"], goal_target["position"]))
    angle = rotation_error(body["quaternion"], goal_target["quaternion"])
    return float(distance), float(angle)


def _at(ev, state, target, released=True):
    """Goal target ``target`` is within tolerance and, by default, not held."""
    distance, angle = _target_error(ev, state, target)
    body = ev.goal["targets"][target]["body"]
    return (
        distance <= ev.tolerance["position_m"]
        and angle <= ev.tolerance["rotation_rad"]
        and (not released or held_by(body, state) is None)
    )


def _in_region(ev, state, body, region):
    spec = ev.scene.regions[region]
    offset = np.abs(np.subtract(state["bodies"][body]["position"], spec["center"]))
    return bool(np.all(offset <= spec["half_size"]))


def _lifted(ev, state, body, height):
    initial = next(b for b in ev.scene.bodies if b["id"] == body)["position"][2]
    return state["bodies"][body]["position"][2] >= initial + height


def _stable(ev, state, bodies, duration=1.0):
    return ev.stable(bodies, duration, state)


PREDICATES = {
    "held": _held,
    "at": _at,
    "in_region": _in_region,
    "lifted": _lifted,
    "stable": _stable,
}


# -- generic quality metrics ------------------------------------------------------


def _target_pose_quality(ev, state):
    """Mean kernel score of ``|dp| + 0.05 m/rad * dtheta`` over goal targets."""
    tau = ev.tolerance["position_m"]
    scores = []
    for index in range(len(ev.goal["targets"])):
        distance, angle = _target_error(ev, state, index)
        scores.append(tolerance_kernel(distance + 0.05 * angle, tau))
    return float(np.mean(scores)) if scores else 1.0, {}


METRICS = {"target_pose": _target_pose_quality}


class RewardEvaluator:
    """Score one episode against a copy of its initial scene definition.

    Reports keep the physical ``scene_hash`` captured at construction as the
    episode's source identity. A different initial scene needs a new evaluator.
    """

    def __init__(self, scene: Scene, *, policy_id=None):
        from sim_exam.tasks import (
            task_deadline,
            task_metrics,
            task_predicates,
            task_quality_settled,
            task_time_budget,
        )

        if policy_id is not None and (
            not isinstance(policy_id, str) or not policy_id.strip()
        ):
            raise ValueError("policy_id must be a nonempty string")
        self.policy_id = policy_id
        self.scene = copy.deepcopy(scene)
        self._initial_scene_hash = self.scene.scene_hash
        self.goal = self.scene.goal
        self.checkpoints = self.goal["checkpoints"]
        self.tolerance = self.scene.config["tolerance"]
        self.limits = self.scene.config["limits"]
        self.predicates = {**PREDICATES, **task_predicates(scene)}
        self.metrics = {**METRICS, **task_metrics(scene)}
        self.quality_settled = task_quality_settled(scene)
        self.deadline = task_deadline(scene)
        budget = task_time_budget(self.scene)
        self.standard_s = (
            None
            if budget is None
            else float(self.limits["timeout_s"] - LATE_SHARE * budget)
        )
        self.first_achieved = {}
        self.failed = set()
        self.retry_counts = defaultdict(int)
        self._measured_retries = {}
        self.history = deque()
        self.contacts = ContactHistory(self.scene)
        self.drops = DropHistory(self.scene)
        self.latest = None
        self.completed_at = None
        self.finished = False
        self.termination_reason = None
        self._last_time = None
        self._last_robot_contact = {}

    def stable(self, ids, duration, state, *, released=False):
        """Movement stays below 2 mm / 2 deg, optionally with no robot contact.

        The window starts at the last sample at most ``duration`` before
        ``state``, so it spans the whole duration whatever the sample spacing:
        at 25 Hz the history keeps a sample every 0.12 s, and none lies exactly
        ``duration`` back. At 10 Hz that sample is exactly ``duration`` back.
        """
        start = state["time"] - duration
        samples = list(self.history)
        earlier = [i for i, s in enumerate(samples) if s["time"] <= start + 1e-8]
        if earlier:
            window = samples[earlier[-1] :]
        else:
            window = [s for s in samples if s["time"] >= start - 1e-8]
        if (
            not window
            or state["time"] - window[0]["time"]
            < duration - (0 if released else SAMPLE_PERIOD_S) - 1e-6
        ):
            return False
        if released and any(
            set(ids) & robot_contact_bodies(s) for s in [*window, state]
        ):
            return False
        if released and any(
            state["time"] - self._last_robot_contact.get(identity, -np.inf)
            < duration - 1e-8
            for identity in ids
        ):
            return False
        for identity in ids:
            origin = window[0]["bodies"].get(identity)
            if origin is None:
                return False
            for sample in [*window, state]:
                body = sample["bodies"].get(identity)
                if (
                    body is None
                    or np.linalg.norm(np.subtract(body["position"], origin["position"]))
                    >= 0.002
                    or rotation_error(body["quaternion"], origin["quaternion"])
                    >= np.deg2rad(2)
                ):
                    return False
        return True

    def predicate(self, checkpoint, state):
        try:
            function = self.predicates[checkpoint["predicate"]]
        except KeyError:
            raise ValueError(f"Unknown predicate: {checkpoint['predicate']}") from None
        return bool(function(self, state, **checkpoint.get("args", {})))

    def quality(self, state):
        spec = self.goal.get("quality")
        if not spec or state is None:
            return 1.0, {}
        return self.metrics[spec["metric"]](self, state)

    def observe(self, state):
        if self.finished:
            return self.report()
        t = float(state["time"])
        if (
            not np.isfinite(t)
            or t < 0
            or (self._last_time is not None and t < self._last_time)
        ):
            raise ValueError("Observation time must be finite and monotonic")
        # Observe contacts on every supplied snapshot, including those between
        # scoring ticks. A short touch must restart a released settling window.
        for identity in robot_contact_bodies(state):
            self._last_robot_contact[identity] = t
        deadline = (
            self.deadline(self.scene, state)
            if self.deadline is not None
            else self.limits["timeout_s"]
        )
        timeout = deadline is not None and not remaining_substeps(
            t, deadline, self.limits["substep_ms"] / 1000
        )
        if (
            not timeout
            and self._last_time is not None
            and t - self._last_time < SAMPLE_PERIOD_S - 1e-8
        ):
            return self.report()
        self._last_time = t
        self.latest = state = copy.deepcopy(state)
        for source, measured in state.get("mechanisms", {}).items():
            for checkpoint, count in measured.get("retry_counts", {}).items():
                key = (source, checkpoint)
                previous = self._measured_retries.get(key, 0)
                if not isinstance(count, int) or count < previous:
                    raise ValueError("Measured retry counts must be monotonic integers")
                for _ in range(count - previous):
                    self.retry(checkpoint)
                self._measured_retries[key] = count
        self.contacts.update(state)
        self.drops.update(state)
        self.history.append(
            {
                "time": t,
                "bodies": state["bodies"],
                "grippers": state.get("grippers", {}),
                "contacts": state.get("contacts", []),
                "mechanisms": state.get("mechanisms", {}),
            }
        )
        while len(self.history) > 1 and self.history[1]["time"] < t - 5:
            self.history.popleft()

        for checkpoint in self.checkpoints:
            identity = checkpoint["id"]
            if identity in self.first_achieved or identity in self.failed:
                continue
            if checkpoint.get("terminal_only") or not self.predicate(checkpoint, state):
                continue
            if all(r in self.first_achieved for r in checkpoint.get("requires", [])):
                self.first_achieved[identity] = t
            elif checkpoint.get("strict_order"):
                self.failed.add(identity)

        remaining = [
            c
            for c in self.checkpoints
            if not c.get("terminal_only")
            and c["id"] not in {*self.first_achieved, *self.failed}
        ]
        stopped = self.contacts.count("protective_stop") > 0
        task_failure = next(
            (
                condition.get("reason", "task_failure")
                for condition in self.goal.get("failure_conditions", [])
                if self.predicate(condition, state)
            ),
            None,
        )
        if timeout or stopped or not remaining:
            # In list order, so a terminal checkpoint may require an earlier
            # terminal one achieved in this same pass.
            for checkpoint in self.checkpoints:
                if (
                    checkpoint.get("terminal_only")
                    and checkpoint["id"] not in self.first_achieved
                    and not stopped
                    and all(
                        r in self.first_achieved for r in checkpoint.get("requires", [])
                    )
                    and self.predicate(checkpoint, state)
                ):
                    self.first_achieved[checkpoint["id"]] = t
        if stopped:
            self.finished, self.termination_reason = True, "protective_stop"
        elif task_failure:
            self.finished, self.termination_reason = True, task_failure
        elif self._succeeded(state):
            self.finished, self.termination_reason = True, "success"
            self.completed_at = t
        elif self._outcome_decided(state):
            self.finished, self.termination_reason = True, "outcome_decided"
        elif timeout:
            self.finished, self.termination_reason = True, "timeout"
        return self.report()

    def _succeeded(self, state):
        if len(self.first_achieved) != len(self.checkpoints):
            return False
        if any(
            not self.predicate(condition, state)
            for condition in self.goal.get("success_conditions", [])
        ):
            return False
        quality, _ = self.quality(state)
        return quality >= self.goal.get("quality", {}).get("pass", 1.0) - 1e-9

    def _outcome_decided(self, state):
        """No action can raise the score any more and success is out of reach.

        P and the checkpoint times can no longer change and Q cannot rise, so
        running on to the time limit could not raise the score.
        """
        achieved = set(self.first_achieved)
        # The terminal pass in observe() ignores ``failed``, so a failed
        # terminal checkpoint can still be achieved.
        dead = {
            c["id"]
            for c in self.checkpoints
            if c["id"] in self.failed and not c.get("terminal_only")
        } - achieved
        for _ in self.checkpoints:
            dead |= {
                c["id"]
                for c in self.checkpoints
                if c["id"] not in achieved and dead.intersection(c.get("requires", []))
            }
        if len(achieved | dead) != len(self.checkpoints):
            return False
        spec = self.goal.get("quality")
        if spec:
            settled = self.quality_settled.get(spec["metric"])
            if settled is None or not settled(self, state):
                return False
        quality, _ = self.quality(state)
        return bool(dead) or quality < (spec or {}).get("pass", 1.0) - 1e-9

    def retry(self, checkpoint_id):
        """Record a failed attempt; exhausting the budget fails the checkpoint."""
        if checkpoint_id not in {c["id"] for c in self.checkpoints}:
            raise ValueError("Unknown checkpoint")
        self.retry_counts[checkpoint_id] += 1
        if self.retry_counts[checkpoint_id] >= self.limits["max_retry"]:
            self.failed.add(checkpoint_id)

    def report(self):
        quality, extras = self.quality(self.latest)
        progress = float(
            sum(c["weight"] for c in self.checkpoints if c["id"] in self.first_achieved)
        )
        counts = {
            "contact": self.contacts.count("contact"),
            "protective_stop": self.contacts.count("protective_stop"),
            "press": self.contacts.count("press"),
            "drop": len(self.drops.records()),
            "retry": int(sum(self.retry_counts.values())),
        }
        timed = float(
            sum(
                c["weight"] * time_factor(t, self.standard_s, self.limits["timeout_s"])
                for c in self.checkpoints
                if (t := self.first_achieved.get(c["id"])) is not None
            )
        )
        success = self.termination_reason == "success"
        weight = self.scene.config["quality_weight"]
        quality_term = 1 - weight + weight * quality
        stages = defaultdict(lambda: {"completed": 0.0, "weight": 0.0})
        for c in self.checkpoints:
            stage = stages[c.get("stage", "task")]
            stage["weight"] += c["weight"]
            stage["completed"] += c["weight"] if c["id"] in self.first_achieved else 0.0
        return {
            "task": self.scene.task,
            "level": self.scene.level,
            "seed": self.scene.seed,
            "variant": self.scene.selected_goal,
            "policy_id": self.policy_id,
            "scene_hash": self._initial_scene_hash,
            "P": progress,
            "Q": float(quality),
            "SR": int(success),
            "standard_s": self.standard_s,
            # Points lost to lateness: the Score without the time factor minus it.
            "penalty": float(100 * (progress - timed) * quality_term),
            "Score": float(min(100.0, max(0.0, 100 * timed * quality_term))),
            "counts": counts,
            "contact_incidents": copy.deepcopy(self.contacts.events),
            "drop_events": self.drops.records(),
            "extra_metrics": extras,
            "stage_scores": {
                k: v["completed"] / v["weight"] for k, v in stages.items()
            },
            "checkpoints": [
                {
                    **c,
                    "achieved_at": self.first_achieved.get(c["id"]),
                    "failed": c["id"] in self.failed,
                }
                for c in self.checkpoints
            ],
            "finished": self.finished,
            "termination_reason": self.termination_reason,
        }
