"""Measured chess disturbance history; never drives a body or changes a pose."""

import numpy as np

from sim_exam.core.contacts import held_by, robot_contact_bodies
from sim_exam.core.physics import Mechanism
from sim_exam.tasks.s1.geometry import tilt


class ChessTracking(Mechanism):
    name = "chess"

    def __init__(self, scene):
        self.scene = scene
        self.initial = {
            b["id"]: np.array(b["position"])
            for b in scene.bodies
            if "chess_piece" in b["tags"]
        }
        self.maximum = dict.fromkeys(self.initial, 0.0)
        self.tilt = dict.fromkeys(self.initial, 0.0)
        self.contacted = set()
        self.placed = {}
        self.candidates = {}
        self.dislodged = set()
        self.recontacted = set()

    def after_step(self, env, time):
        state = env.snapshot()
        contacts = set(self.initial) & robot_contact_bodies(state)
        self.contacted |= contacts
        self.recontacted |= set(self.placed) & contacts
        tau = self.scene.config["tolerance"]["position_m"]
        for identity, origin in self.initial.items():
            body = state["bodies"][identity]
            p = np.array(body["position"])
            self.maximum[identity] = max(
                self.maximum[identity], float(np.linalg.norm((p - origin)[:2]))
            )
            self.tilt[identity] = max(self.tilt[identity], tilt(body["quaternion"]))
            if (
                identity in self.placed
                and np.linalg.norm(p - self.placed[identity]) > tau / 2
            ):
                self.dislodged.add(identity)
        if self.scene.level == 2:
            for target in self.scene.goal["targets"]:
                identity = target["body"]
                p = np.array(state["bodies"][identity]["position"])
                if (
                    held_by(identity, state)
                    or np.linalg.norm(p - target["position"]) > tau
                ):
                    self.candidates.pop(identity, None)
                    continue
                since, origin = self.candidates.setdefault(identity, (time, p))
                if np.linalg.norm(p - origin) > 0.002:
                    self.candidates[identity] = (time, p)
                elif time - since >= 1.0 and identity not in self.placed:
                    self.placed[identity] = p.copy()

    def snapshot(self):
        return {
            "maximum_initial_offset_m": dict(self.maximum),
            "maximum_tilt_rad": dict(self.tilt),
            "robot_contacted_pieces": sorted(self.contacted),
            "placed_pieces": sorted(self.placed),
            "dislodged_after_placement": sorted(self.dislodged),
            "contacted_after_placement": sorted(self.recontacted),
        }
