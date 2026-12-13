"""B2 Threaded Furniture: furniture joined by hand-tightened screws, growing per level.

L1 is a stool (a seat and four screw-in legs); L2 adds a backrest and L3 two
armrests, each a bracket clamped under the seat by a thumb bolt. Every joint
is a real coarse thread: the parts' contact geometry carries the helix, so a
stud advances only while the robot turns it and holds once its shoulder is
seated. The chair is built upside down, so every screw goes in from above.
"""

from dataclasses import asdict

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.assets import geometry_mesh
from sim_exam.core.scene import Checkpoint, Scene, add_body
from sim_exam.core.station import TABLE_TOP_Z as Z
from sim_exam.core.station import add_station, reference_view
from sim_exam.tasks import config
from sim_exam.tasks.b2 import parts
from sim_exam.tasks.b2.scoring import (
    SETTLE_S,
    assembled,
    fastened,
    placed,
    quality,
    threaded,
    tight,
)
from sim_exam.tasks.common.randomization import record, stream

CONFIG = config.load(__file__)
UPSIDE_DOWN = Rotation.from_euler("x", 180, degrees=True)
LEG_SOCKETS = ("front_left", "front_right", "back_left", "back_right")
# Which sockets take the coloured legs in each goal variant.
VARIANTS = {
    "front": ("front_left", "front_right"),
    "back": ("back_left", "back_right"),
}
# Relative checkpoint weights; a level's checkpoints are scaled to sum to one.
WEIGHTS = {"thread": 2, "tight": 3, "place": 2, "fasten": 4}
NAMES = {
    "front_left": "Front-left leg",
    "front_right": "Front-right leg",
    "back_left": "Back-left leg",
    "back_right": "Back-right leg",
    "backrest": "Backrest",
    "armrest_left": "Left armrest",
    "armrest_right": "Right armrest",
}


def checkpoint(identity, weight, predicate, label, description, **kwargs):
    args = kwargs.pop("args", {})
    value = asdict(Checkpoint(identity, weight, predicate, args, **kwargs))
    value["label"] = label
    value["description"] = description
    return value


def _quaternion(rotation):
    return [float(v) for v in rotation.as_quat()]


def _add_racks(scene, layout, kind, items, rng):
    """Rails along x and the screws standing on them.

    ``items`` are ``(body name, asset, tags)``; a screw's place is its entry
    in the rack's ``xy_m``, and screws at the same y share a pair of rails.
    """
    racks, rack = layout["racks"], layout["racks"][kind]
    # A common row translation must not change the authored rail geometry:
    # subtracting the shifted positions introduces seed-dependent float bits
    # into the content key of its published appearance mesh.
    authored_positions = config.level_layout(CONFIG, scene.level)["racks"][kind]["xy_m"]
    rows = {}
    for item in items:
        rows.setdefault(rack["xy_m"][item[0]][1], []).append(item)
    across = (racks["rail_gap_m"] + racks["rail_width_m"]) / 2
    for row, (y, members) in enumerate(sorted(rows.items())):
        xs = [rack["xy_m"][name][0] for name, _, _ in members]
        authored_xs = [authored_positions[name][0] for name, _, _ in members]
        rail = parts.rail_asset(
            layout,
            kind,
            max(authored_xs) - min(authored_xs) + 2 * racks["rail_margin_m"],
        )
        for index, sign in enumerate((-1, 1)):
            add_body(
                scene,
                f"{kind}_rail_{row}_{index}",
                rail,
                [(min(xs) + max(xs)) / 2, y + sign * across, Z + rail["size"][2] / 2],
                static=True,
                tags=["fixture", "rack"],
            )
        for (body, asset, tags), x in zip(members, xs):
            yaw = rng.uniform(-np.pi, np.pi)
            add_body(
                scene,
                body,
                asset,
                [x + rng.uniform(-1, 1) * racks["jitter_m"], y, Z + rail["size"][2]],
                quaternion=_quaternion(Rotation.from_euler("z", yaw)),
                tags=["furniture", "required", *tags],
            )


def _separated(a, b):
    """Two convex polygons (corner arrays) do not overlap: separating axis test."""
    for polygon in (a, b):
        edges = np.roll(polygon, -1, axis=0) - polygon
        for normal in np.column_stack((-edges[:, 1], edges[:, 0])):
            pa, pb = a @ normal, b @ normal
            if pa.max() < pb.min() or pb.max() < pa.min():
                return True
    return False


def _scatter(scene, layout, pieces, rng, reserved=()):
    """Lay loose parts flat on the table, apart from each other and the fixtures.

    ``pieces`` are ``(body name, asset, tags, resting rotation, y range, yaw
    range)``; each part gets a random yaw and a random place inside the
    scatter region where its footprint, grown by half the gap, clears the
    keep-out boxes, the ``reserved`` boxes and the parts already placed.
    Larger parts go first.
    """
    spec = layout["scatter"]
    half = spec["gap_m"] / 2
    grow = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    boxes = [tuple(box) for box in spec["keep_out_m"]]
    for body in scene.bodies:
        # The task's own fixtures (column, stops, stands, holders, tray).
        # Use individual fixture shapes so gaps between support arms stay free.
        if "fixture" in body["tags"] and body["asset_id"].startswith("b2_"):
            rotation = Rotation.from_quat(body["quaternion"])
            for shape in scene.assets[body["asset_id"]]["collision"]:
                corners = (
                    rotation.apply(geometry_mesh(shape).vertices)[:, :2]
                    + body["position"][:2]
                )
                low, high = corners.min(axis=0), corners.max(axis=0)
                boxes.append((low[0], high[0], low[1], high[1]))
    fixed = [
        (None, np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) + grow)
        for x0, x1, y0, y1 in boxes
    ]
    # Ground reserved for one part stays clear of the others only.
    fixed += [
        (owner, np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) + grow)
        for owner, (x0, x1, y0, y1) in reserved
    ]
    flat = []
    for body, asset, tags, rest, (x_range, y_range), yaw_range in pieces:
        low, high = parts.footprint(asset, rest)
        corners = np.array([low, [high[0], low[1]], high, [low[0], high[1]]]) + grow
        flat.append(
            (
                np.prod(high - low),
                body,
                asset,
                tags,
                rest,
                corners,
                x_range,
                y_range,
                yaw_range,
            )
        )
    flat.sort(key=lambda item: -item[0])
    for _ in range(50):
        taken, placed = list(fixed), []
        for _, body, asset, tags, rest, corners, x_range, y_range, yaw_range in flat:
            for _ in range(2000):
                yaw = rng.uniform(*yaw_range)
                c, s = np.cos(yaw), np.sin(yaw)
                turned = corners @ np.array([[c, s], [-s, c]])
                x = rng.uniform(
                    x_range[0] - turned[:, 0].min(),
                    x_range[1] - turned[:, 0].max(),
                )
                y = rng.uniform(
                    y_range[0] - turned[:, 1].min(),
                    y_range[1] - turned[:, 1].max(),
                )
                polygon = turned + [x, y]
                if all(
                    owner == body or _separated(polygon, other)
                    for owner, other in taken
                ):
                    break
            else:
                break
            taken.append((body, polygon))
            placed.append(
                (body, asset, tags, Rotation.from_euler("z", yaw) * rest, x, y)
            )
        if len(placed) == len(flat):
            break
    else:
        raise ValueError("The loose parts do not fit in the scatter region")
    for body, asset, tags, rotation, x, y in placed:
        add_body(
            scene,
            body,
            asset,
            [x, y, Z - parts.lowest_point(asset, rotation) + 0.0005],
            quaternion=_quaternion(rotation),
            tags=["furniture", "required", *tags],
        )


def _add_tray(scene, layout, items, rng):
    """Bolts standing in the pockets of a static tray."""
    tray, asset_xs = layout["tray"], parts.tray_asset(layout, len(items))
    asset, xs = asset_xs
    cx, cy = tray["center_xy_m"]
    add_body(
        scene,
        "bolt_tray",
        asset,
        [cx, cy, Z + tray["height_m"] / 2],
        static=True,
        tags=["fixture", "tray"],
    )
    for (body, bolt, tags), x in zip(items, xs):
        add_body(
            scene,
            body,
            bolt,
            [cx + x, cy, Z + tray["height_m"]],
            quaternion=_quaternion(
                Rotation.from_euler("z", rng.uniform(-np.pi, np.pi))
            ),
            tags=["furniture", "required", *tags],
        )


def build(level_config, seed, split, rng):
    level = level_config["level"]
    layout = config.level_layout(CONFIG, level)
    scene = Scene("B2", level, seed, split, level_config["name"], level_config)
    if layout["racks"].get("row_jitter_m"):
        positions = layout["racks"]["legs"]["xy_m"]
        row_rng = stream(seed, "B2", level, "rack_positions")
        for side in ("left", "right"):
            shift = row_rng.uniform(-1, 1, 2) * layout["racks"]["row_jitter_m"]
            for index in range(2):
                name = f"leg_{side}_{index}"
                positions[name] = (np.asarray(positions[name]) + shift).tolist()
        record(scene, rack_positions=positions)
    add_station(scene)

    thread, seat_spec, support = layout["thread"], layout["seat"], layout["support"]
    brackets = layout["brackets"]
    seat = parts.seat_asset(layout, layout["thread_clearance_m"], split)
    centre = np.array(
        [
            *seat_spec["center_xy_m"],
            Z + support["height_m"] + seat_spec["size_m"][2] / 2,
        ]
    )
    add_body(
        scene,
        "seat",
        seat,
        centre,
        quaternion=_quaternion(UPSIDE_DOWN),
        tags=["furniture", "required"],
    )
    for asset, position in parts.support_assets(layout):
        add_body(
            scene,
            asset["id"].removeprefix("b2_"),
            asset,
            UPSIDE_DOWN.apply(position) + centre,
            static=True,
            tags=["fixture"],
        )

    def world(local):
        return UPSIDE_DOWN.apply(local) + centre

    # Legs: one of each colour on each side, in a random order.
    colored, plain = layout["leg"]["colors"]
    legs = {colored: [], plain: []}
    items = []
    for side in ("left", "right"):
        order = [colored, plain] if rng.integers(2) else [plain, colored]
        for index, color in enumerate(order):
            name = f"leg_{side}_{index}"
            legs[color].append(name)
            items.append(
                (name, parts.leg_asset(layout, color, split), ["leg", f"leg_{color}"])
            )
    loose = []
    if layout["scatter"]:
        # A loose leg lies on a collar flat and its foot pad, stud in the air.
        lying = Rotation.from_euler("y", 90, degrees=True)
        loose += [
            (
                name,
                asset,
                tags,
                lying,
                (layout["scatter"]["x_m"], layout["scatter"]["y_m"]),
                (-np.pi, np.pi),
            )
            for name, asset, tags in items
        ]
    else:
        _add_racks(scene, layout, "legs", items, rng)

    bolt = parts.bolt_asset(layout, split)
    items = [(f"bolt_{name}", bolt, ["bolt"]) for name in brackets]
    if layout["scatter"]:
        _add_tray(scene, layout, items, rng)
    else:
        _add_racks(scene, layout, "bolts", items, rng)

    bracket_poses, bracket_assets, stand_poses, reserved = {}, {}, {}, []
    for name in brackets:
        kind, position, yaw = parts.bracket_pose(layout, name)
        asset = parts.bracket_asset(layout, kind, split)
        local = Rotation.from_euler("z", yaw)
        bracket_poses[name] = {"position": position, "quaternion": _quaternion(local)}
        bracket_assets[name] = asset
        # Brackets wait on stands, already turned the way they are installed;
        # a loose bracket lies on the outer face of its panel, flange bar
        # pointing up, and its stand waits empty for the robot to stage it.
        stands = layout["stands"]
        rotation = UPSIDE_DOWN * local
        stand, offset, height, sill = parts.stand_asset(layout, kind)
        hole = world(position) + [*stands["offset_m"][name], 0]
        hole[2] = Z + height
        stand_poses[name] = {
            "position": hole.tolist(),
            "quaternion": _quaternion(rotation),
            "sill_x": sill,
        }
        if layout["scatter"]:
            # On the side of the table its stand is on: one arm carries it there.
            spec = layout["scatter"]
            mid = centre[1]
            y_range = (
                [mid + 0.12, spec["y_m"][1]]
                if hole[1] > mid
                else [spec["y_m"][0], mid - 0.12]
            )
            # Out of the arm bases' reach-limited corner.
            x_range = [spec["bracket_x_min_m"], spec["x_m"][1]]
            rest = Rotation.from_euler("y", -90, degrees=True)
            # Frame pointing roughly away from the stand, the way it lies
            # before being tipped up onto the stand.
            before_stand = (
                Rotation.from_rotvec(rotation.apply([0, 1, 0]) * (np.pi / 2)) * rotation
            )
            heading = (before_stand * rest.inv()).as_euler("zyx")[0]
            spread = np.deg2rad(layout["scatter"]["bracket_yaw_deg"])
            # Keep the ground before the stand free for it to be laid on.
            corner = hole + rotation.apply([sill - 0.012, asset["pivot"][1], 0.0])
            low, high = parts.footprint(asset, before_stand)
            origin = corner - before_stand.apply(asset["pivot"])
            reserved.append(
                (
                    name,
                    (
                        origin[0] + low[0],
                        origin[0] + high[0],
                        origin[1] + low[1],
                        origin[1] + high[1],
                    ),
                )
            )
            loose.append(
                (
                    name,
                    asset,
                    ["bracket"],
                    rest,
                    (x_range, y_range),
                    (heading - spread, heading + spread),
                )
            )
        else:
            add_body(
                scene,
                name,
                asset,
                hole,
                quaternion=_quaternion(rotation),
                tags=["furniture", "bracket", "required"],
            )
        add_body(
            scene,
            f"stand_{name}",
            {**stand, "id": f"{stand['id']}_{name}"},
            [*(hole + rotation.apply([offset, 0, 0]))[:2], Z + height / 2],
            quaternion=_quaternion(Rotation.from_euler("z", -yaw)),
            static=True,
            tags=["fixture", "stand"],
        )
    if loose:
        holder = parts.holder_asset(layout)
        for side, (x, y) in layout["holders"]["xy_m"].items():
            add_body(
                scene,
                f"holder_{side}",
                holder,
                [x, y, Z + layout["holders"]["height_m"] / 2],
                static=True,
                tags=["fixture", "holder"],
            )
        _scatter(scene, layout, loose, rng, reserved)

    # A stud dropped in rests on the first turn, its pilot and lead-in inside
    # the bore. Count the thread as engaged half a turn below that.
    engaged_gap = (
        thread["stud_length_m"]
        - thread["pilot_m"]
        - thread["lead_in_m"]
        - thread["pitch_m"] * thread["starts"] / 2
    )
    unit = 1 / (
        4 * (WEIGHTS["thread"] + WEIGHTS["tight"])
        + len(brackets) * (WEIGHTS["place"] + WEIGHTS["fasten"])
    )
    seat_reference = {
        "body": "seat",
        "asset_id": seat["id"],
        "position": centre.tolist(),
        "quaternion": _quaternion(UPSIDE_DOWN),
    }
    view = layout["reference_view"]

    # Where the prompt's parts are, in the robot's frame (+y is its left; the
    # upside-down seat keeps its local x, so local -x is the near edge).
    def side(y):
        return "left" if y > centre[1] else "right"

    places = {}
    if "backrest" in brackets:
        places["backrest_side"] = side(stand_poses["backrest"]["position"][1])
        places["backrest_edge"] = (
            "near" if seat_spec["backrest_bolt_xy_m"][0] < 0 else "far"
        )
    for body in scene.bodies:
        if body["id"] == "bolt_backrest":
            places["bolt_side"] = side(body["position"][1])
    pad_names = layout["leg_colors_en"]
    prompt = {
        "parts": layout["parts_text"].format(**places),
        "finish": layout["finish_text"].format(
            screws="leg and bolt" if brackets else "leg", settle_s=SETTLE_S
        ),
        "colored": pad_names[colored],
        "plain": pad_names[plain],
    }
    for variant, colored_sockets in VARIANTS.items():
        joints = [
            [socket, f"leg_{colored if socket in colored_sockets else plain}"]
            for socket in LEG_SOCKETS
        ]
        # The reference shows one valid assignment of the identical legs.
        pools = {f"leg_{color}": list(names) for color, names in legs.items()}
        targets, checkpoints = [], []
        for socket, tag in joints:
            targets.append(
                {
                    "body": pools[tag].pop(0),
                    "asset_id": f"b2-{tag.replace('_', '-')}",
                    "position": world(seat["sockets"][socket]).tolist(),
                    "quaternion": [0, 0, 0, 1],
                    "socket": socket,
                }
            )
            checkpoints.append(
                checkpoint(
                    f"thread_{socket}",
                    WEIGHTS["thread"] * unit,
                    "screw_threaded",
                    f"{NAMES[socket]} thread engaged",
                    "A leg of the required colour is coaxial with the threaded "
                    "socket and screwed in more than half a turn.",
                    args={"socket": socket, "tag": tag, "gap": engaged_gap},
                    stage="thread",
                )
            )
            checkpoints.append(
                checkpoint(
                    f"tight_{socket}",
                    WEIGHTS["tight"] * unit,
                    "screw_tight",
                    f"{NAMES[socket]} tight",
                    "The leg's shoulder sits against the seat and stays still "
                    "after release.",
                    args={"socket": socket, "tag": tag},
                    requires=[f"thread_{socket}"],
                    stage="tighten",
                )
            )
        for name in brackets:
            pose = bracket_poses[name]
            rotation = UPSIDE_DOWN * Rotation.from_quat(pose["quaternion"])
            targets.append(
                {
                    "body": name,
                    "asset_id": bracket_assets[name]["id"],
                    "position": world(pose["position"]).tolist(),
                    "quaternion": _quaternion(rotation),
                }
            )
            shoulder = np.add(seat["sockets"][name], [0, 0, -bolt["standoff_m"]])
            targets.append(
                {
                    "body": f"bolt_{name}",
                    "asset_id": bolt["id"],
                    "position": world(shoulder).tolist(),
                    "quaternion": [0, 0, 0, 1],
                    "socket": name,
                }
            )
            joints.append([name, "bolt"])
            checkpoints.append(
                checkpoint(
                    f"place_{name}",
                    WEIGHTS["place"] * unit,
                    "bracket_placed",
                    f"{NAMES[name]} in place",
                    "The mounting flange lies flat on the seat."
                    if name == "backrest"
                    else "The mounting flange lies flat on the seat and both "
                    "locating pins are in their holes.",
                    args={"bracket": name},
                    stage="place",
                )
            )
            checkpoints.append(
                checkpoint(
                    f"fasten_{name}",
                    WEIGHTS["fasten"] * unit,
                    "bracket_fastened",
                    f"{NAMES[name]} fastened",
                    "The bolt through the bar is tight in the seat and the "
                    "bracket stays in place after release.",
                    args={"bracket": name, "socket": name, "tag": "bolt"},
                    requires=[f"place_{name}"],
                    stage="fasten",
                )
            )
        conditions = [
            {
                "predicate": "assembled",
                "args": {"joints": joints, "brackets": list(brackets)},
            }
        ]
        # Upright instruction illustrations are goal geometry, never episode poses.
        reference_centre = np.array(
            [
                *seat_spec["center_xy_m"],
                Z + layout["leg"]["length_m"] + seat_spec["size_m"][2] / 2,
            ]
        )
        references = []
        for target in [seat_reference, *targets]:
            references.append(
                {
                    **target,
                    "position": (
                        UPSIDE_DOWN.inv().apply(np.subtract(target["position"], centre))
                        + reference_centre
                    ).tolist(),
                    "quaternion": _quaternion(
                        UPSIDE_DOWN.inv() * Rotation.from_quat(target["quaternion"])
                    ),
                }
            )
        scene.goals.append(
            {
                "id": variant,
                "name": layout["goal_names"][variant],
                "instruction": layout["instruction"].format(
                    **prompt, where=layout["goal_where"][variant]
                ),
                "joints": joints,
                "brackets": list(brackets),
                "targets": targets,
                "reference_objects": references,
                "checkpoints": checkpoints,
                "quality": {"metric": "thread_seating"},
                "success_conditions": conditions,
                "views": [reference_view(target=view["target_m"], eye=view["eye_m"])],
            }
        )
    scene.metadata.update(
        task_revision="utter-inspired-furniture",
        furniture_design=layout["design"],
        thread=thread,
        bracket_poses=bracket_poses,
        stand_poses=stand_poses,
        preview_focus=[*seat_spec["center_xy_m"], 0.05],
        preview_distance=1.0,
    )
    from sim_exam.tasks.b2.appearance import apply_appearance

    apply_appearance(scene, layout["appearance_materials"])
    return scene


TASK = config.definition(
    CONFIG,
    build=build,
    predicates={
        "screw_threaded": threaded,
        "screw_tight": tight,
        "bracket_placed": placed,
        "bracket_fastened": fastened,
        "assembled": assembled,
    },
    metrics={"thread_seating": quality},
)
