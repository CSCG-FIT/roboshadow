"""T3: contact handoff, free-space insertion and ballistic catch."""

from dataclasses import asdict

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.contacts import held_by
from sim_exam.core.physics import Mechanism
from sim_exam.core.reward import tolerance_kernel
from sim_exam.core.scene import Checkpoint, Scene, add_body
from sim_exam.core.station import TABLE_TOP_Z as Z
from sim_exam.core.station import add_station, reference_view
from sim_exam.tasks import config
from sim_exam.tasks.common.randomization import jitter_xy, record, stream
from sim_exam.tasks.t3 import geometry
from sim_exam.tasks.t3.bottle import bottle_asset
from sim_exam.tasks.t3.connectors import (
    add_fixed_switch,
    coaster_asset,
    plug_asset,
    switch_asset,
)
from sim_exam.tasks.t3.props import (
    ball_diameter,
    bowl_floor_z,
    glass_bowl_asset,
    red_ball_asset,
)

CONFIG = config.load(__file__)
# L1 handoff zone (world x range, half width about y = 0, bottle-centre height
# range above the tabletop), the largest velocity change of the bottle between
# substeps that still gives full handoff quality, and the arm-arm contact force
# that counts as a self-collision.
HANDOFF_ZONE_X_M = (0.25, 0.40)
HANDOFF_ZONE_HALF_Y_M = 0.05
HANDOFF_ZONE_HEIGHT_M = (0.08, 0.15)
HANDOFF_DV_MPS = 0.15
SELF_COLLISION_N = 1.0
# L2: both parts must be this high above the tabletop during the insertion.
IN_AIR_M = 0.05
# L3: free flight before a catch counts.
MIN_FLIGHT_S = 0.2
# f2_placed: the released object must stay still this long; arm_home: the
# wrist must be back within this distance of its start.
PLACE_SETTLE_S = 1
HOME_RADIUS_M = 0.03


class HandoffEvidence(Mechanism):
    """Observe every substep; no force, target or body-state writes."""

    name = "cooperation"

    def __init__(self, scene):
        self.level = scene.level
        self.destination_body = "tray_0"
        self.port_offset = scene.goal["targets"][0].get(
            "port_offset", geometry.PORT_OFFSET
        )
        self.alignment_active = False
        self.evidence = {
            "dual_finger_contact": False,
            "air_handoff": False,
            "handoff_hand_contact": False,
            "ball_released": False,
            "ball_caught": False,
            "self_collision": False,
            "max_handoff_dv": 0.0,
            "handoff_duration_s": None,
            "shared_zone_dwell_s": 0.0,
            "ball_ground_failure": False,
            "flight_time_s": None,
            "flight_start_s": None,
            "alignment_attempts": 0,
        }
        self.previous_velocity = None
        self.previous_time = None
        self.flight_start = None
        self.left_touched = False
        self.donor = scene.config.get("randomization", {}).get("donor_side", "left")
        self.release_armed = False
        self.dual_start = None
        self.dual_valid = False

    def attach(self, env):
        self.observation = None
        has_fingers = bool(env.scene.robots) and all(
            f"{robot['id']}/link{k}" in env.body_labels
            for robot in env.scene.robots
            for k in (7, 8)
        )
        if (
            env.model.device.is_cuda
            and has_fingers
            and env.scene.config.get("params", {}).get(
                "compact_handoff_observation", True
            )
        ):
            from sim_exam.tasks.t3.observation import HandoffObservation

            self.observation = HandoffObservation(env, self.level)

    def before_substep(self, env, time):
        observer = getattr(self, "observation", None)
        state = env.snapshot() if observer is None else observer.snapshot()
        self.observe(state, time)

    def observe(self, state, time):
        """Apply the same evidence rules to a full or compact observation."""
        body = "bottle" if self.level == 1 else "ball" if self.level == 3 else "plug"
        touches = set()
        external = False
        external_bodies = set()
        for contact in state["contacts"]:
            a, b = contact["a"], contact["b"]
            force = np.linalg.norm(contact["force"][:3])
            if force <= 1e-6:
                continue
            if (
                (a.startswith("left/") and b.startswith("right/"))
                or (b.startswith("left/") and a.startswith("right/"))
            ) and force > SELF_COLLISION_N:
                self.evidence["self_collision"] = True
            if body not in {a, b}:
                continue
            other = b if a == body else a
            if other in {"left/link7", "left/link8", "right/link7", "right/link8"}:
                touches.add(other)
            elif self.level == 1 and other.startswith(("left/", "right/")):
                # A palm or wrist graze during the L1 handoff is hand contact,
                # not support by the table or another object; it is recorded.
                self.evidence["handoff_hand_contact"] = True
            else:
                external = True
                external_bodies.add(other)
        left = {"left/link7", "left/link8"} <= touches
        right = {"right/link7", "right/link8"} <= touches
        if self.level == 1 and self.donor == "right":
            left, right = right, left
        measured = state["bodies"][body]
        velocity = np.array(measured["linear_velocity"])
        position = measured["position"]
        shared = (
            HANDOFF_ZONE_X_M[0] <= position[0] <= HANDOFF_ZONE_X_M[1]
            and abs(position[1]) <= HANDOFF_ZONE_HALF_Y_M
            and HANDOFF_ZONE_HEIGHT_M[0] <= position[2] - Z <= HANDOFF_ZONE_HEIGHT_M[1]
        )
        dt = 0 if self.previous_time is None else max(0, time - self.previous_time)
        if shared:
            self.evidence["shared_zone_dwell_s"] += dt
        if left:
            self.left_touched = True
        if self.level == 1 and not self.evidence["air_handoff"]:
            if external or not shared or not (left or right):
                self.dual_valid = False
                self.dual_start = None
            elif left and right:
                if not self.dual_valid:
                    self.dual_start = time
                self.dual_valid = True
                self.evidence["dual_finger_contact"] = True
            if self.dual_valid and self.previous_velocity is not None:
                self.evidence["max_handoff_dv"] = max(
                    self.evidence["max_handoff_dv"],
                    float(np.linalg.norm(velocity - self.previous_velocity)),
                )
            if self.dual_valid and right and not left and time > self.dual_start:
                self.evidence["air_handoff"] = True
                self.evidence["handoff_duration_s"] = time - self.dual_start
        if self.level == 2:
            valid, _, gap = insertion_measure(None, state, self.port_offset)
            aligned = valid and gap < 0.01
            if aligned and not self.alignment_active:
                self.evidence["alignment_attempts"] += 1
            self.alignment_active = aligned
        if self.level == 3:
            # The catcher's palm or wrist may stop the ball before the fingers
            # close; that is hand contact, not a ground contact. Anything else
            # (table, bowls, the thrower's arm) ends the free flight.
            ground = {b for b in external_bodies if not b.startswith("right/")}
            if self.evidence["ball_caught"] and ground - {self.destination_body}:
                self.evidence["ball_ground_failure"] = True
                self.evidence["ball_caught"] = False
            if left:
                self.release_armed = True
                self.flight_start = None
            elif self.release_armed and not touches and not external:
                if self.flight_start is None:
                    self.flight_start = time
                if velocity[1] < -0.05 and not self.evidence["ball_released"]:
                    self.evidence["ball_released"] = True
                    self.evidence["flight_start_s"] = self.flight_start
            elif right and self.flight_start is not None and not ground:
                if (
                    time - self.flight_start >= MIN_FLIGHT_S
                    and not self.evidence["ball_ground_failure"]
                ):
                    self.evidence["ball_caught"] = True
                    self.evidence["flight_time_s"] = time - self.flight_start
                self.release_armed = False
                self.flight_start = None
            elif ground and self.evidence["ball_released"]:
                # A rebound cannot be reinterpreted as the original free flight.
                if not self.evidence["ball_caught"]:
                    self.evidence["ball_ground_failure"] = True
                self.release_armed = False
                self.flight_start = None
        self.previous_velocity = velocity
        self.previous_time = time

    def snapshot(self):
        return dict(self.evidence)


def event(ev, state, name):
    return state.get("mechanisms", {}).get("cooperation", {}).get(name, False)


def side_held(ev, state, body, side):
    return held_by(body, state) == side


def placed(ev, state, body):
    from scipy.spatial.transform import Rotation as _R

    target = ev.goal["targets"][0]
    measured = state["bodies"][body]
    if target.get("yaw_tolerance_rad") is not None:
        heading = _R.from_quat(measured["quaternion"]).apply([1, 0, 0])
        wanted = _R.from_quat(target["quaternion"]).apply([1, 0, 0])
        cosine = np.dot(heading[:2], wanted[:2]) / max(
            np.linalg.norm(heading[:2]) * np.linalg.norm(wanted[:2]), 1e-9
        )
        if np.arccos(np.clip(cosine, -1, 1)) > target["yaw_tolerance_rad"]:
            return False
    return (
        np.linalg.norm(np.subtract(measured["position"], target["position"]))
        <= ev.tolerance["position_m"]
        and held_by(body, state) is None
        and ev.stable([body], PLACE_SETTLE_S, state, released=True)
    )


def arm_home(ev, state, side):
    """The arm's wrist body is back within 30 mm of its recorded home position."""
    home = ev.scene.metadata.get("wrist_home_m", {}).get(side)
    wrist = state["bodies"].get(f"{side}/link6")
    if home is None or wrist is None:
        return False
    return bool(np.linalg.norm(np.subtract(wrist["position"], home)) <= HOME_RADIUS_M)


def port_offset_for(ev, port_offset=None):
    if port_offset is not None:
        return np.asarray(port_offset, float)
    if ev is not None:
        return np.asarray(
            ev.goal["targets"][0].get("port_offset", geometry.PORT_OFFSET)
        )
    return np.asarray(geometry.PORT_OFFSET)


def insertion_measure(ev, state, port_offset=None):
    from scipy.spatial.transform import Rotation

    plug, socket = state["bodies"]["plug"], state["bodies"]["socket"]
    r = Rotation.from_quat(socket["quaternion"])
    relative = r.inv().apply(np.subtract(plug["position"], socket["position"]))
    relative = relative - port_offset_for(ev, port_offset)
    keyed = r * Rotation.from_quat(geometry.PLUG_IN_JACK_ROTATION)
    angle = (keyed.inv() * Rotation.from_quat(plug["quaternion"])).magnitude()
    in_air = min(plug["position"][2], socket["position"][2]) > Z + IN_AIR_M
    plug_side = held_by("plug", state)
    socket_side = held_by("socket", state)
    both = {plug_side, socket_side} == {"left", "right"}
    if ev is not None:
        roles = ev.scene.config["randomization"]
        both = (
            both
            and plug_side == roles["donor_side"]
            and socket_side == roles["receiver_side"]
        )
    aligned = (
        abs(relative[1]) < 0.001 and abs(relative[2]) < 0.001 and angle < np.deg2rad(5)
    )
    external = any(
        bool({"plug", "socket"} & {c["a"], c["b"]})
        and not all(
            name
            in {
                "plug",
                "socket",
                "left/link7",
                "left/link8",
                "right/link7",
                "right/link8",
            }
            for name in [c["a"], c["b"]]
        )
        and np.linalg.norm(c.get("force", [0] * 6)[:3]) > 1e-6
        for c in state.get("contacts", [])
    )
    ratio = (
        float(
            np.clip(
                (geometry.FACE_CONTACT_X - relative[0]) / geometry.CAVITY_DEPTH, 0, 1
            )
        )
        if aligned
        else 0.0
    )
    return (
        in_air and both and aligned and not external,
        ratio,
        abs(relative[0] - geometry.FACE_CONTACT_X),
    )


def insertion(ev, state, depth=False):
    valid, ratio, face_gap = insertion_measure(ev, state)
    return bool(valid and (ratio >= 0.8 if depth else face_gap < 0.01))


def quality(ev, state):
    evidence = state.get("mechanisms", {}).get("cooperation", {})
    if evidence.get("self_collision") or evidence.get("ball_ground_failure"):
        return 0.0, dict(evidence)
    if ev.scene.level == 2:
        valid, ratio, face_gap = insertion_measure(ev, state)
        return ratio if valid else 0.0, {
            "insertion_depth_ratio": ratio,
            "alignment_valid": bool(valid),
            "face_gap_m": float(face_gap),
        }
    body = "bottle" if ev.scene.level == 1 else "ball"
    offset = np.linalg.norm(
        np.subtract(
            state["bodies"][body]["position"], ev.goal["targets"][0]["position"]
        )
    )
    q = tolerance_kernel(offset, ev.tolerance["position_m"])
    if ev.scene.level == 1:
        q = (
            q + tolerance_kernel(evidence.get("max_handoff_dv", 0), HANDOFF_DV_MPS)
        ) / 2
    return q, dict(evidence)


def quality_settled(ev, state):
    """These two failures hold Q at 0 and are never cleared."""
    evidence = state.get("mechanisms", {}).get("cooperation", {})
    return bool(evidence.get("self_collision") or evidence.get("ball_ground_failure"))


def side_word(y):
    return "left" if y > 0 else "right"


def loop_heading(target, tolerance_deg):
    """The carry loop's goal heading as seen from the robot: degrees to one
    side of the direction straight toward the robot (world -x)."""
    heading = Rotation.from_quat(target["quaternion"]).apply([1, 0, 0])
    angle = np.degrees(np.arctan2(heading[1], heading[0]))
    # Degrees from 180 (straight toward the robot); positive turns toward -y.
    offset = angle % 360 - 180
    return {
        "loop_offset_deg": round(abs(float(offset)), 3),
        "loop_side": "right" if offset > 0 else "left",
        "yaw_tolerance_deg": tolerance_deg,
    }


def instruction_values(scene, layout, level, donor, receiver):
    """Numbers and side words the instruction templates name, from the same
    values the predicates and the scene use."""
    base_x = np.mean([robot["position"][0] for robot in scene.robots])
    values = {
        "donor": donor,
        "receiver": receiver,
        "zone_near_cm": round((HANDOFF_ZONE_X_M[0] - base_x) * 100),
        "zone_far_cm": round((HANDOFF_ZONE_X_M[1] - base_x) * 100),
        "zone_half_y_cm": round(HANDOFF_ZONE_HALF_Y_M * 100, 6),
        "zone_low_cm": round(HANDOFF_ZONE_HEIGHT_M[0] * 100, 6),
        "zone_high_cm": round(HANDOFF_ZONE_HEIGHT_M[1] * 100, 6),
        "dv_mps": HANDOFF_DV_MPS,
        "settle_s": PLACE_SETTLE_S,
        "air_cm": round(IN_AIR_M * 100, 6),
        "depth_mm": round(geometry.CAVITY_DEPTH * 1000, 6),
        "ports": len(geometry.SWITCH_JACK["port_centres_z_m"]),
        "flight_s": MIN_FLIGHT_S,
        "ball_cm": round(scene.config["tolerance"]["position_m"] * 100, 6),
        "home_cm": round(HOME_RADIUS_M * 100, 6),
    }
    if level == 2:
        values["cable_m"] = layout["cable_length_m"]
    if level == 3:
        values["source_side"] = side_word(layout["source_bowl_xy_m"][1])
        values["target_side"] = side_word(layout["target_bowl_xy_m"][1])
    return values


def build(level_config, seed, split, rng):
    scene = Scene(
        "T3", level_config["level"], seed, split, level_config["name"], level_config
    )
    add_station(scene)
    level = scene.level
    layout = config.level_layout(CONFIG, level)
    donor, receiver, sign = "left", "right", 1
    if level == 1:
        donor = str(stream(seed, "T3", level, "donor").choice(layout["donor_choices"]))
        receiver = "right" if donor == "left" else "left"
        sign = 1 if donor == "left" else -1
        for key, side in (("bottle_xy_m", donor), ("coaster_xy_m", receiver)):
            ranges = np.asarray(layout["position_ranges_m"][key][side], float)
            layout[key] = (
                stream(seed, "T3", level, key)
                .uniform(ranges[:, 0], ranges[:, 1])
                .tolist()
            )
        handoff = list(layout["handoff_position_m"])
        handoff[2] += Z
        handoff[:2] = jitter_xy(
            stream(seed, "T3", level, "handoff"),
            handoff[:2],
            np.asarray(layout["handoff_jitter_m"]),
        )
        record(
            scene,
            donor_side=donor,
            receiver_side=receiver,
            handoff_position_m=handoff,
            handoff_yaw_deg=sign * layout["handoff_yaw_deg"],
        )
    elif level == 2:
        donor = str(stream(seed, "T3", level, "donor").choice(layout["donor_choices"]))
        receiver = "right" if donor == "left" else "left"
        sign = 1 if donor == "left" else -1
        for key, side in (("plug_xy_m", donor), ("switch_xy_m", receiver)):
            bounds = np.asarray(layout["position_ranges_m"][key][side])
            layout[key] = stream(seed, "T3", level, key).uniform(*bounds.T).tolist()
        layout["fixed_switch_xy_m"][1] *= sign
        mating = list(layout["mating_position_m"])
        mating[2] += Z
        mating[:2] = jitter_xy(
            stream(seed, "T3", level, "mating"),
            mating[:2],
            np.asarray(layout["mating_jitter_m"]),
        )
        layout["mating_position_m"] = mating
        record(
            scene, donor_side=donor, receiver_side=receiver, mating_position_m=mating
        )
    positions = {}
    for key in (
        "bottle_xy_m",
        "coaster_xy_m",
        "plug_xy_m",
        "switch_xy_m",
        "fixed_switch_xy_m",
        "source_bowl_xy_m",
        "target_bowl_xy_m",
    ):
        if key in layout:
            if level != 1 and not (level == 2 and key in ("plug_xy_m", "switch_xy_m")):
                layout[key] = jitter_xy(
                    stream(seed, "T3", level, key),
                    layout[key],
                    layout["position_jitter_m"],
                )
            positions[key] = layout[key]
    record(scene, positions=positions)
    # At mating, the jack frame's +x (port opening) maps to world +y: the plug
    # nose and the switch ports face each other across the shared zone. The plug
    # starts turned 180 degrees about vertical.
    facing = Rotation.from_euler("z", sign * 90, degrees=True)
    keyed = Rotation.from_quat(geometry.PLUG_IN_JACK_ROTATION)
    if level == 1:
        asset = bottle_asset(split)
        # The carry loop points to +X (clear of both hands' finger sweeps); the
        # cylindrical body rests on the table, centred at the asset origin.
        height = -asset["bounds"][0][2]
        add_body(scene, "bottle", asset, [*layout["bottle_xy_m"], Z + height + 0.001])
        coaster = coaster_asset()
        add_body(scene, "coaster", coaster, [*layout["coaster_xy_m"], Z], static=True)
        body = "bottle"
        destination = [
            *layout["coaster_xy_m"],
            Z + coaster["size"][2] + height + 0.004,
        ]
    elif level == 2:
        plug = plug_asset(split)
        # Lying rolled 90 degrees on its side face: the latch points sideways
        # to match the standing switch's keyway; the cable trails toward -y.
        plug_rotation = Rotation.from_euler("z", 180, degrees=True) * facing * keyed
        add_body(
            scene,
            "plug",
            plug,
            [*layout["plug_xy_m"], Z + geometry.PLUG_WIDTH / 2 + 0.0005],
            quaternion=plug_rotation.as_quat().tolist(),
        )
        scene.metadata["cable_rest_z"] = Z
        from sim_exam.tasks.t3.cable_geometry import add_preview

        fixed_end = add_fixed_switch(
            scene,
            Z,
            xy=layout["fixed_switch_xy_m"],
            cable_length_m=layout["cable_length_m"],
            reverse_heading=sign < 0,
        )
        add_preview(
            scene, next(b for b in scene.bodies if b["id"] == "plug"), fixed_end
        )
        switch = switch_asset(split)
        # Standing on its 94 mm side with the port column vertical.
        add_body(
            scene,
            "socket",
            switch,
            [*layout["switch_xy_m"], Z + geometry.SWITCH_SIZE[2] / 2 + 0.0005],
            quaternion=Rotation.from_euler("z", layout["switch_yaw_deg"], degrees=True)
            .as_quat()
            .tolist(),
        )
        body = "plug"
        # Mating spot: plug origin when fully seated in the target port.
        destination = layout["mating_position_m"]
    else:
        ball = red_ball_asset(split)
        radius = ball_diameter() / 2
        bowl_half = glass_bowl_asset("f2_source_bowl")["size"][2] / 2
        rest_height = bowl_half + bowl_floor_z() + radius
        add_body(
            scene,
            "source_bowl",
            glass_bowl_asset("f2_source_bowl"),
            [*layout["source_bowl_xy_m"], Z + bowl_half],
            static=True,
        )
        add_body(
            scene, "ball", ball, [*layout["source_bowl_xy_m"], Z + rest_height + 0.001]
        )
        bowl = glass_bowl_asset("f2-target-bowl")
        add_body(
            scene,
            "tray_0",
            bowl,
            [*layout["target_bowl_xy_m"], Z + bowl["size"][2] / 2],
            static=True,
        )
        body = "ball"
        destination = [*layout["target_bowl_xy_m"], Z + rest_height]
    from sim_exam.core.station import robot_link_poses

    scene.metadata["wrist_home_m"] = {
        robot["id"]: robot_link_poses(robot)["link6"][:3, 3].tolist()
        for robot in scene.robots
    }
    asset_id = next(b["asset_id"] for b in scene.bodies if b["id"] == body)
    wording = instruction_values(scene, layout, level, donor, receiver)
    if level == 1:
        # Final yaw of the carry loop on the coaster (task.yaml).
        variants = [
            (
                None,
                Rotation.from_euler("z", variant["yaw_deg"], degrees=True),
                {"yaw_tolerance_rad": np.deg2rad(layout["yaw_tolerance_deg"])},
            )
            for variant in layout["variants"]
        ]
    elif level == 2:
        variants = []
        for port in layout["ports"]:
            offset = [
                0.0,
                geometry.SWITCH_JACK["port_centre_y_m"],
                geometry.SWITCH_JACK["port_centres_z_m"][port],
            ]
            variants.append(
                (
                    None,
                    facing * keyed,
                    {"port_offset": offset, "port_index": port},
                )
            )
    else:
        variants = [
            (
                variant["retract"],
                Rotation.identity(),
                {"return_home": True} if variant.get("return_home") else {},
            )
            for variant in layout["variants"]
        ]
    for index, (label, orientation, extra) in enumerate(variants):
        target = {
            "body": body,
            "asset_id": asset_id,
            "position": list(destination),
            "quaternion": orientation.as_quat().tolist(),
            **extra,
        }
        if level == 1:
            checks = [
                Checkpoint(
                    "donor_pick", 0.2, "side_held", {"body": body, "side": donor}
                ),
                Checkpoint(
                    "air_handoff",
                    0.4,
                    "cooperation_event",
                    {"name": "air_handoff"},
                    requires=["donor_pick"],
                ),
                Checkpoint(
                    "receiver_place",
                    0.4,
                    "f2_placed",
                    {"body": body},
                    requires=["air_handoff"],
                ),
            ]
            if sign < 0:
                target["quaternion"] = (
                    Rotation.from_euler("z", -orientation.as_euler("xyz")[2])
                    .as_quat()
                    .tolist()
                )
            instruction = layout["instruction"].format(
                **wording,
                **loop_heading(target, layout["yaw_tolerance_deg"]),
            )
        elif level == 2:
            checks = [
                Checkpoint(
                    "plug_picked", 0.15, "side_held", {"body": "plug", "side": donor}
                ),
                Checkpoint(
                    "socket_picked",
                    0.15,
                    "side_held",
                    {"body": "socket", "side": receiver},
                ),
                Checkpoint("aligned", 0.2, "insertion", {}),
                Checkpoint("mated", 0.5, "insertion", {"depth": True}),
            ]
            instruction = layout["instruction"].format(
                **wording, port=layout["ordinals"][extra["port_index"]]
            )
        else:
            checks = [
                Checkpoint(
                    "ball_released", 0.2, "cooperation_event", {"name": "ball_released"}
                ),
                Checkpoint(
                    "ball_caught",
                    0.5 if not extra else 0.4,
                    "cooperation_event",
                    {"name": "ball_caught"},
                    requires=["ball_released"],
                ),
                Checkpoint(
                    "ball_in_bowl",
                    0.3 if not extra else 0.25,
                    "f2_placed",
                    {"body": body},
                    requires=["ball_caught"],
                ),
            ]
            if extra.get("return_home"):
                checks.append(
                    Checkpoint(
                        "right_home",
                        0.15,
                        "arm_home",
                        {"side": "right"},
                        requires=["ball_in_bowl"],
                    )
                )
            instruction = layout["instruction"].format(
                **wording, retract=label.format(**wording)
            )
        scene.goals.append(
            {
                "id": f"destination-{index}",
                "instruction": instruction,
                "targets": [target],
                "checkpoints": [asdict(c) for c in checks],
                "quality": {"metric": "f2_quality"},
                "views": [
                    reference_view(
                        target=(
                            destination[0],
                            destination[1],
                            destination[2] - layout["reference_view"]["target_drop_m"],
                        )
                    )
                ],
            }
        )
    if level == 2:
        from sim_exam.tasks.t3.cable_geometry import add_goal_preview

        for goal in scene.goals:
            add_goal_preview(scene, goal)
    return scene


def mechanisms(scene):
    result = [HandoffEvidence(scene)]
    if scene.level == 2:
        from sim_exam.tasks.t3.cable import SoftCable

        result.append(SoftCable(scene))
    return result


TASK = config.definition(
    CONFIG,
    build=build,
    mechanisms=mechanisms,
    predicates={
        "cooperation_event": event,
        "side_held": side_held,
        "f2_placed": placed,
        "insertion": insertion,
        "arm_home": arm_home,
    },
    metrics={"f2_quality": quality},
    quality_settled={"f2_quality": quality_settled},
)
