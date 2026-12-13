"""V3 D2: force-driven tabletop cart carrying a dynamic gold goblet."""

from copy import deepcopy

import numpy as np

from sim_exam.core.scene import Checkpoint, Scene, add_body
from sim_exam.core.station import TABLE_TOP_Z as Z
from sim_exam.core.station import add_station, reference_view
from sim_exam.tasks import config
from sim_exam.tasks.common.randomization import record, stream

from .cart import cart_asset
from .common import cp, goals, target
from .cup import cup_asset
from .pad import pad_asset
from .placement import MAX_TILT_DEG, STILL_S, placed_on_pad
from .trajectory import FORCE_LIMIT_N

CONFIG = config.load(__file__)
# toy_lift: the goblet held this high above its rest on the cart.
LIFT_M = 0.05
# relative_contact_speed: full quality up to this fraction of the route's
# reference speed at the first finger contact. The instruction quotes both.
CONTACT_SPEED_FRACTION = 0.3


def instruction(layout, path, pad_xy, goblet):
    """English prompt; every number is the one the predicates and metric use."""
    return layout["instruction"].format(
        motion=layout["motion"],
        side="left" if pad_xy[1] > 0 else "right",
        bowl_mm=round(1000 * goblet["size"][0]),
        contact_speed_mm_s=1000 * CONTACT_SPEED_FRACTION * path.parameters["speed"],
        lift_cm=100 * LIFT_M,
        tilt_deg=MAX_TILT_DEG,
        still_s=STILL_S,
    )


def build(level_config, seed, split, rng):
    from .trajectory import CarrierPath

    level_config["control"]["interpolation"] = "linear"
    level = level_config["level"]
    layout = config.level_layout(CONFIG, level)
    pad_xy = layout["pad_xy_m"]
    scene = Scene("D2", level, seed, split, level_config["name"], level_config)
    add_station(scene)
    cart, cart_info = cart_asset()
    pad_asset_spec = pad_asset()
    phase = float(stream(seed, "D2", level, "phase").uniform(0, 2 * np.pi))
    path = CarrierPath(level, seed, phase)
    # Keep the full pad clear of every reference cart pose, including its
    # rotated footprint. Position changes cannot put a fixture in its path.
    cart_half = np.abs(path.rotation) @ (np.asarray(cart["size"][:2]) / 2)
    pad_half = np.asarray(pad_asset_spec["size"][:2]) / 2
    clearance = cart_half + pad_half + layout["pad_path_clearance_m"]
    path_low, path_high = path.envelope()

    def clear_of_route(xy):
        return bool(np.any((xy < path_low - clearance) | (xy > path_high + clearance)))

    if "pad_ranges_m" in layout:
        placement = stream(seed, "D2", level, "landing")
        side = str(placement.choice(layout["side_choices"]))
        bounds = np.asarray(layout["pad_ranges_m"][side])
        for _ in range(layout["pad_attempts"]):
            pad_xy = placement.uniform(*bounds.T)
            if clear_of_route(pad_xy):
                break
        else:
            raise ValueError("No D2 landing pad position clear of the cart route")
        pad_xy = pad_xy.tolist()
        record(scene, landing_side=side, pad_xy_m=pad_xy)
    elif not clear_of_route(np.asarray(pad_xy)):
        raise ValueError("The fixed D2 landing pad is not clear of the cart route")
    add_body(
        scene,
        "carrier",
        cart,
        [0.3, 0, Z + cart_info["body_origin_above_table_m"]],
    )["joint"] = {
        "type": "d6",
        "linear_axes": [[1, 0, 0], [0, 1, 0]],
        "angular_axes": [[0, 0, 1]],
    }
    # Keep the measured body ID for existing policies and episode readers.
    toy = cup_asset()
    half_height = toy["size"][2] / 2
    add_body(
        scene,
        "toy",
        toy,
        [0.3, 0, Z + cart_info["tray_support_above_table_m"] + half_height + 0.001],
        tags=["required"],
    )
    add_body(
        scene,
        "landing",
        pad_asset_spec,
        [*pad_xy, Z + 0.002],
        static=True,
    )
    goals(
        scene,
        "goblet_to_coaster",
        [target(scene, "toy", [*pad_xy, Z + 0.004 + half_height])],
        instruction(layout, path, pad_xy, toy),
        [
            cp("approach", 0.1, "carrier_approach"),
            cp("contact", 0.1, "toy_contact"),
            cp("grasp", 0.2, "held", body="toy"),
            cp("lift", 0.2, "toy_lift"),
            Checkpoint(
                "placed",
                0.4,
                "cup_on_pad",
                {},
                requires=["grasp", "lift"],
                terminal_only=True,
            ),
        ],
        metric="relative_contact_speed",
    )
    pad = next(b for b in scene.bodies if b["id"] == "landing")
    view_spec = layout["reference_view"]
    for goal in scene.goals:
        view = reference_view(
            target=(*pad_xy, view_spec["target_z_m"]), eye=tuple(view_spec["eye_m"])
        )
        view["orthographic_width"] = view_spec["orthographic_width_m"]
        goal["views"] = [view]
        goal["success_conditions"] = [{"predicate": "cup_on_pad"}]
        goal["reference_objects"] = [
            *goal["targets"],
            {
                "asset_id": pad["asset_id"],
                "position": pad["position"],
                "quaternion": pad["quaternion"],
            },
        ]
    scene.metadata.update(
        speed_m_s=layout["speed_mps"],
        force_limit_n=FORCE_LIMIT_N,
        torque_limit_nm=0.0,
        carrier_support=layout["carrier_support"],
        trajectory=layout["trajectory"],
        path_phase=phase,
        high_fidelity_wheels=(
            "Planar joint supports the cart; cart/table contacts are excluded. "
            "Smoothed rolling resistance, with visually animated casters; "
            "independent wheel/swivel joints are not simulated."
        ),
        cart_revision=cart_info["revision"],
        cart_support_above_table_m=cart_info["tray_support_above_table_m"],
        target_object="gold goblet",
        intercept_timeout_s=layout["intercept_timeout_s"],
        placement_budget_s=layout["placement_budget_s"],
        task_revision="D2-cork-placement-v1",
    )
    record(scene, path=path.parameters)
    scene.mechanisms.append(
        {
            "id": "carrier_pd",
            "kind": "force_driven_carrier",
            "path": path.parameters,
            "support": deepcopy(layout["carrier_support"]),
        }
    )
    xy = path.position(0)
    for body in scene.bodies:
        if body["id"] in {"carrier", "toy"}:
            body["position"][:2] = list(map(float, xy))
            yaw = path.parameters["yaw"]
            body["quaternion"] = [0, 0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2))]
    return scene


def approach(ev, state):
    p = np.array(state["bodies"]["toy"]["position"])
    return any(
        np.linalg.norm(np.array(g.get("position", [9, 9, 9])) - p) < 0.1
        for g in state["grippers"].values()
    )


def contact(ev, state):
    return any(
        "toy" in (p["a"], p["b"]) and "/" in (p["b"] if p["a"] == "toy" else p["a"])
        for p in state.get("contacts", [])
    )


def lift(ev, state):
    from sim_exam.core.contacts import held_by

    initial = {body["id"]: body for body in ev.scene.bodies}
    rest_offset = initial["toy"]["position"][2] - initial["carrier"]["position"][2]
    raised = (
        state["bodies"]["toy"]["position"][2]
        > state["bodies"]["carrier"]["position"][2] + rest_offset + LIFT_M
    )
    held = held_by("toy", state) is not None
    return raised and held


def quality(ev, state):
    from sim_exam.core.reward import tolerance_kernel

    speed = state["mechanisms"]["carrier_pd"].get("first_relative_speed_m_s")
    reference_speed = next(m for m in ev.scene.mechanisms if m["id"] == "carrier_pd")[
        "path"
    ]["speed"]
    tolerance = reference_speed * CONTACT_SPEED_FRACTION
    return (0.0 if speed is None else tolerance_kernel(speed, tolerance)), {
        "first_relative_speed_m_s": speed
    }


def quality_settled(ev, state):
    """Only the first finger contact is rated, so Q stands once it is measured."""
    measured = state["mechanisms"]["carrier_pd"]
    return measured.get("first_relative_speed_m_s") is not None


def mechanisms(scene):
    from .mechanism import Carrier
    from .support import PadSupport

    return [Carrier(scene), PadSupport()]


TASK = config.definition(
    CONFIG,
    build=build,
    mechanisms=mechanisms,
    metrics={"relative_contact_speed": quality},
    quality_settled={"relative_contact_speed": quality_settled},
    predicates={
        "carrier_approach": approach,
        "toy_contact": contact,
        "toy_lift": lift,
        "cup_on_pad": placed_on_pad,
    },
)
