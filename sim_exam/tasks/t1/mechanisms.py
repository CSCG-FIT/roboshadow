"""Rigid broom sweeping bookkeeping: tool grip, dustpan lip gap and the bin lid."""

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.contacts import held_by
from sim_exam.core.physics import Mechanism
from sim_exam.core.station import TABLE_TOP_Z as Z


class Sweep(Mechanism):
    name = "sweep"
    solver = "mujoco"

    def __init__(self, scene):
        from . import debris_names

        self.scene = scene
        self.debris = set(debris_names(scene))
        self.gap = 0.0
        self.both = False
        self.ever_both = False
        self.continuous_grip = True
        self.sweeping = False
        self.rejected = set()
        self.touched = set()
        self.max_lid = 0.0
        self.latest = {}
        from .assets import catalog

        pan = catalog()["dustpan"]
        self.mouth, self.half = pan["mouth_x_m"], pan["half_width_m"]
        self.piles = {
            pile: {b["id"] for b in scene.bodies if f"pile_{pile}" in b.get("tags", [])}
            for pile in [0, 1]
        }

    def build(self, builder, scene, body_ids):
        self.tool = body_ids["broom"]
        if scene.level == 3:
            self.lid = body_ids["lid"]

    def attach(self, env):
        self.after_step(env, 0)

    def after_step(self, env, time):
        # This hook samples task geometry only. Global contact incidents still run each substep.
        native = env.runtime.get_body_state()
        p = native.position[0]
        q = native.orientation[0]
        contacts = env._contact_pairs()
        bodies = {
            label: {
                "position": p[i],
                "quaternion": q[i],
                "linear_velocity": native.linear_velocity[0, i],
                "angular_velocity": native.angular_velocity[0, i],
            }
            for i, label in enumerate(env.body_labels)
        }
        grippers = env._grippers(bodies, native)
        state = {"bodies": bodies, "contacts": contacts, "grippers": grippers}
        both = (
            held_by("broom", state) is not None
            and held_by("pan", state) is not None
            and held_by("broom", state) != held_by("pan", state)
        )
        self.both = both
        self.ever_both |= both
        for c in contacts:
            if np.linalg.norm(c.get("force", [0] * 6)[:3]) > 1e-6 and any(
                name.endswith(("/link7", "/link8")) for name in [c["a"], c["b"]]
            ):
                self.touched.update(
                    name for name in [c["a"], c["b"]] if name.startswith("debris_")
                )
        # Direct grasping requires both fingers and stable relative velocity;
        # a zero-force candidate or a glancing bounce is not a grasp attempt.
        self.rejected.update(name for name in self.debris if held_by(name, state))
        pan = bodies["pan"]
        rim = (
            Rotation.from_quat(pan["quaternion"]).apply(
                [[self.mouth, -self.half, 0.0], [self.mouth, self.half, 0.0]]
            )
            + pan["position"]
        )
        debris = self.debris
        broom_contacted = sorted(
            {
                name
                for c in contacts
                if "broom" in (c["a"], c["b"])
                and np.linalg.norm(c.get("force", [0] * 6)[:3]) > 1e-6
                for name in (c["a"], c["b"])
                if name in debris
            }
        )
        # Approach/descent near a pile is not yet sweeping. Begin only at real
        # bristle-to-debris contact and keep the interval until the head lifts
        # clear. This also sees contact when a tool is unheld.
        self.sweeping |= bool(broom_contacted)
        if float(p[self.tool][2]) > Z + 0.015:
            self.sweeping = False
        if self.sweeping:
            self.gap = max(self.gap, float(np.max(abs(rim[:, 2] - Z))))
            self.continuous_grip &= both
        self.latest = {
            "both_tools_held": self.both,
            "ever_both_tools_held": self.ever_both,
            "continuous_sweeping_grip": self.continuous_grip,
            "sweeping": self.sweeping,
            "broom_contacted_debris": broom_contacted,
            "max_sweeping_gap_m": self.gap,
            "hand_touched_debris": sorted(self.touched),
            "hand_grabbed_debris": sorted(self.rejected),
            "retry_counts": (
                {
                    f"pile_{pile}_collected": sum(
                        name in self.piles[pile] for name in self.rejected
                    )
                    for pile in [0, 1]
                }
                if self.scene.level == 1
                else {"collected": len(self.rejected)}
            ),
        }
        if self.scene.level == 3:
            # Signed opening about the hinge's +Y axis; valid beyond 90 degrees.
            quat = q[self.lid]
            angle = float(np.degrees(2 * np.arctan2(quat[1], quat[3])))
            self.max_lid = max(self.max_lid, angle)
            self.latest.update(lid_deg=angle, max_lid_deg=self.max_lid)

    def snapshot(self):
        return self.latest
