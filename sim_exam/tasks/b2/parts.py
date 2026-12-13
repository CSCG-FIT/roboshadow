"""B2 parts: the seat, screw-in legs, thumb bolts, brackets and their fixtures.

Part frames
-----------
* Seat: origin at the centre of its plate, +z out of the sitting surface. The
  sockets are recessed in the underside, mouths flush with it and facing -z.
* Leg and bolt: origin at the centre of the shoulder, the body (or knob) along
  +z and the threaded stud along -z.
* Bracket (backrest, armrest): origin at the centre of its bolt hole on the
  face that lies on the seat's underside, +z as the seat's when installed and
  -x toward the seat's edge. The bar runs from the hole to the edge; the panel
  stands outside the edge and rises past the sitting surface. The
  posts provide physical grasp surfaces outside the mounting flange.
"""

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from sim_exam.core.assets import geometry_mesh
from sim_exam.core.scene import primitive_asset
from sim_exam.tasks.common.object_geometry import convex, prism

GENERATOR = "sim_exam.tasks.b2.parts"


def _thread(spec, kind, clearance=0.0, **extra):
    return {
        "shape": "thread",
        "kind": kind,
        "pitch": spec["pitch_m"],
        "starts": spec["starts"],
        "major_radius": spec["major_radius_m"] + clearance,
        "depth": spec["depth_m"],
        "lead_in": spec["lead_in_m"],
        "friction": spec["friction"],
        "sdf": {"max_resolution": spec["sdf_resolution"], "contact_gap_m": 0.0005},
        **extra,
    }


def _solid(identity, parts, size, color, split, **metadata):
    """Mass properties from the authored polymer geometry, with no wood texture."""
    mesh = trimesh.util.concatenate([geometry_mesh(part) for part in parts])
    density = metadata.pop("density")
    return {
        "id": identity,
        "size": list(size),
        "color": color,
        "mass": float(mesh.volume * density),
        "center_of_mass": mesh.center_mass.tolist(),
        "inertia": (mesh.moment_inertia * density).tolist(),
        "bounds": mesh.bounds.tolist(),
        "friction": 0.65,
        "torsional_friction": 0.003,
        "visual": parts,
        "collision": parts,
        "pool": split,
        "provenance": {"kind": "procedural", "generator": GENERATOR, "units": "m"},
        **metadata,
    }


def rounded_outline(size, radius, segments=8):
    """Counter-clockwise rounded rectangle; exactly the specified outer size."""
    half = np.asarray(size[:2]) / 2
    points = []
    for angle in (0, 90, 180, 270):
        theta = np.deg2rad(np.linspace(angle, angle + 90, segments + 1))
        signs = np.sign(
            [np.cos(np.deg2rad(angle + 45)), np.sin(np.deg2rad(angle + 45))]
        )
        centre = (half - radius) * signs
        points.extend(centre + radius * np.column_stack((np.cos(theta), np.sin(theta))))
    return np.asarray(points)


def rounded_box(size, radius, position=(0, 0, 0), bevel=0.0):
    outline = rounded_outline(size, radius)
    if bevel:
        inner = rounded_outline(
            np.subtract(size[:2], 2 * bevel), max(radius - bevel, 1e-5)
        )
        rings = [
            (inner, -size[2] / 2),
            (outline, -size[2] / 2 + bevel),
            (outline, size[2] / 2 - bevel),
            (inner, size[2] / 2),
        ]
        part = convex(
            np.vstack(
                [np.column_stack((ring, np.full(len(ring), z))) for ring, z in rings]
            )
        )
    else:
        part = prism(outline, -size[2] / 2, size[2] / 2)
    part["position"] = list(position)
    return part


def tapered_tube(radius, foot_radius, length, wall, bottom, segments=32):
    """Hollow tapered leg, decomposed into closed convex wall sectors."""
    angles = np.linspace(0, 2 * np.pi, segments + 1)
    parts = []
    for a, b in zip(angles, angles[1:]):
        points = [
            [r * np.cos(t), r * np.sin(t), z]
            for z, outer in ((bottom, radius), (bottom + length, foot_radius))
            for r, t in ((outer - wall, a), (outer, a), (outer, b), (outer - wall, b))
        ]
        parts.append(convex(points))
    return parts


def plate_boxes(size, cutouts, z=0.0):
    """Boxes tiling a rectangular plate around square ``cutouts``.

    ``cutouts`` are ``(x, y, side)``. The plate is cut into strips along x at
    every cutout edge; each strip keeps the y-intervals no cutout covers.
    """
    half_x, half_y = size[0] / 2, size[1] / 2
    edges = sorted(
        {-half_x, half_x}
        | {x + s * side / 2 for x, _, side in cutouts for s in (-1, 1)}
    )
    boxes = []
    for x0, x1 in zip(edges, edges[1:]):
        middle = (x0 + x1) / 2
        blocked = sorted(
            (y - side / 2, y + side / 2)
            for x, y, side in cutouts
            if abs(middle - x) < side / 2
        )
        y = -half_y
        for low, high in [*blocked, (half_y, half_y)]:
            if low - y > 1e-9:
                boxes.append(
                    {
                        "shape": "box",
                        "size": [x1 - x0, low - y, size[2]],
                        "position": [middle, (y + low) / 2, z],
                    }
                )
            y = max(y, high)
    return boxes


def sockets(layout):
    """Socket centres ``name -> [x, y]`` on the seat's underside, seat frame."""
    seat = layout["seat"]
    d = seat["leg_offset_m"]
    x, y = seat["backrest_bolt_xy_m"]
    side = seat["armrest_bolt_y_m"]
    return {
        "front_left": [d, d],
        "front_right": [d, -d],
        "back_left": [-d, d],
        "back_right": [-d, -d],
        "backrest": [x, y],
        "armrest_left": [0.0, side],
        "armrest_right": [0.0, -side],
    }


def seat_asset(layout, clearance, split):
    """Injection-moulded seat: rounded skin, open underside, ribs and socket bosses."""
    thread, seat = layout["thread"], layout["seat"]
    size, skin, wall = seat["size_m"], seat["skin_m"], seat["wall_m"]
    radius = seat["corner_radius_m"]
    low, high = -size[2] / 2, size[2] / 2
    shell = rounded_box(
        [*size[:2], skin], radius, [0, 0, high - skin / 2], bevel=skin / 4
    )
    shapes = [shell]
    # Matching inner/outer outlines divide the rim into convex wall sectors.
    outer = rounded_outline(size, radius)
    inner = rounded_outline(np.subtract(size[:2], 2 * wall), radius - wall)
    for i in range(len(outer)):
        j = (i + 1) % len(outer)
        shapes.append(prism([inner[i], outer[i], outer[j], inner[j]], low, high - skin))
    positions = {
        name: point
        for name, point in sockets(layout).items()
        if name.startswith(("front_", "back_")) or name in layout["brackets"]
    }
    for name, (x, y) in positions.items():
        shapes.append(
            _thread(
                thread,
                "internal",
                clearance,
                length=thread["socket_depth_m"],
                outer_radius=(
                    thread["socket_outer_radius_m"]
                    if name.startswith(("front_", "back_"))
                    else layout["bolt"]["socket_outer_radius_m"]
                ),
                lead_in_end="low",
                position=[x, y, low + thread["socket_depth_m"] / 2],
            )
        )
    # Four perimeter ribs and cross braces connect the leg bosses. Ends stop
    # outside the real bores; none of the ribs fills a screw or locating hole.
    d, boss = seat["leg_offset_m"], thread["socket_outer_radius_m"]
    rib_height = size[2] - skin
    for axis in (0, 1):
        for sign in (-1, 1):
            dims = [2 * (d - boss), seat["rib_m"], rib_height]
            pos = [0, sign * d, low + rib_height / 2]
            if axis:
                dims[:2] = dims[1::-1]
                pos[:2] = pos[1::-1]
            shapes.append({"shape": "box", "size": dims, "position": pos})
    # Discrete pads distribute the load of the custom backrest/armrest flanges.
    for name in layout["brackets"]:
        kind, point, yaw = bracket_pose(layout, name)
        common, spec = layout["bracket"], layout["bracket"][kind]
        reach = bracket_reach(layout, kind)
        centre = (spec["bar_inner_m"] - reach) / 2
        cutouts = [(-centre, 0, 2 * layout["bolt"]["socket_outer_radius_m"])]
        if kind == "armrest":
            pins = common["locating_pins"]
            r = pins["radius_m"] + pins["radial_clearance_m"]
            cutouts += [
                (-centre, sign * pins["spacing_m"] / 2, 2 * (r + wall))
                for sign in (-1, 1)
            ]
        rot = Rotation.from_euler("z", yaw)
        for part in plate_boxes(
            [reach + spec["bar_inner_m"], spec["bar_width_m"], rib_height], cutouts
        ):
            part["position"] = (
                rot.apply(np.add(part["position"], [centre, 0, rib_height / 2])) + point
            ).tolist()
            part["quaternion"] = rot.as_quat().tolist()
            shapes.append(part)
        if kind == "armrest":
            for sign in (-1, 1):
                local = [0, sign * pins["spacing_m"] / 2, pins["length_m"] / 2]
                shapes.append(
                    {
                        "shape": "annulus",
                        "inner_radius": r,
                        "outer_radius": r + wall,
                        "height": pins["length_m"],
                        "position": (rot.apply(local) + point).tolist(),
                        "sdf": {
                            "max_resolution": 128,
                            "narrow_band_m": 0.0003,
                            "contact_gap_m": 0.00005,
                        },
                    }
                )
    return _solid(
        "b2-seat",
        shapes,
        size,
        seat["color"],
        split,
        density=layout["design"]["density_kg_m3"],
        sockets={name: [x, y, low] for name, (x, y) in positions.items()},
    )


def _screw(
    identity, layout, body_parts, body, stud, color, split, preload=7.0, **metadata
):
    thread = layout["thread"]
    shapes = [
        *body_parts,
        _thread(
            thread,
            "external",
            length=stud,
            pilot=thread["pilot_m"],
            lead_in_end="low",
            position=[0, 0, -stud / 2],
        ),
    ]
    return _solid(
        identity,
        shapes,
        [body[0], body[1], body[2] + stud],
        color,
        split,
        density=layout["design"]["density_kg_m3"],
        grasp_preload_n=preload,
        friction=0.8,
        stud_length_m=stud,
        body_height_m=body[2],
        **metadata,
    )


def leg_asset(layout, color, split):
    leg = layout["leg"]
    width, length, collar = leg["width_m"], leg["length_m"], leg["collar_height_m"]
    body = [width, width, length]
    # The moulded torque collar transitions into a hollow tapered tube.
    bevel = layout["design"]["edge_radius_m"]
    sides = leg["grip_sides"]
    theta = (np.arange(sides) + 0.5) * 2 * np.pi / sides
    r = width / (2 * np.cos(np.pi / sides))
    shapes = [
        convex(
            [
                [radius * np.cos(t), radius * np.sin(t), z]
                for radius, z in (
                    (r - bevel, 0),
                    (r, bevel),
                    (r, collar - bevel),
                    (r - bevel, collar),
                )
                for t in theta
            ]
        )
    ]
    foot = leg["foot_diameter_m"] / 2
    shapes += tapered_tube(width / 2, foot, length - collar, leg["wall_m"], collar)
    # The pad stands proud of the tube end: a shoulder the fingers can lift
    # the assembled chair by, and the flat a loose leg rests on.
    pad = 2 * (foot + leg["foot_flange_m"])
    shapes.append(
        {
            "shape": "cylinder",
            "size": [pad, pad, leg["foot_height_m"]],
            "position": [0, 0, length - leg["foot_height_m"] / 2],
            "color": leg["foot_colors"][color],
        }
    )
    return _screw(
        f"b2-leg-{color}",
        layout,
        shapes,
        body,
        layout["thread"]["stud_length_m"],
        leg["color"],
        split,
        standoff_m=0.0,
        grip_width_m=width,
        grip_height_m=leg["grasp_height_m"],
        turn_mode=leg["turn_mode"],
        pregrasp_distance_m=leg["pregrasp_distance_m"],
        contact_dimension=4,
        tool_tilt_deg=leg["tool_tilt_deg"],
        alternate_tool_tilts_deg=leg["alternate_tool_tilts_deg"],
        preload=leg["grasp_preload_n"],
        grip_sides=leg["grip_sides"] if leg["grasp_height_m"] < collar else 0,
        turn_clearance_m=leg["turn_clearance_m"],
    )


def bolt_asset(layout, split):
    """Compact, rounded hand screw, clamping the flange through its real bore."""
    bolt, bar = layout["bolt"], layout["bracket"]["bar_thickness_m"]
    body = bolt["knob_m"]
    bevel = layout["design"]["edge_radius_m"]
    sides = bolt["grip_sides"]
    theta = (np.arange(sides) + 0.5) * 2 * np.pi / sides
    radius = body[0] / (2 * np.cos(np.pi / sides))
    shapes = [
        convex(
            [
                [r * np.cos(t), r * np.sin(t), z]
                for r, z in (
                    (radius - bevel, 0),
                    (radius, bevel),
                    (radius, body[2] - bevel),
                    (radius - bevel, body[2]),
                )
                for t in theta
            ]
        )
    ]
    return _screw(
        "b2-bolt",
        layout,
        shapes,
        body,
        layout["thread"]["stud_length_m"] + bar,
        bolt["color"],
        split,
        standoff_m=bar,
        turn_mode="spanner",
        grip_width_m=body[0],
        grip_height_m=bolt["grasp_height_m"],
        tool_tilt_deg=bolt["tool_tilt_deg"],
        alternate_tool_tilts_deg=bolt["alternate_tool_tilts_deg"],
        grip_sides=bolt["grip_sides"],
        turn_clearance_m=bolt["turn_clearance_m"],
    )


def bracket_reach(layout, kind):
    """Distance from a bracket's bolt hole to the seat edge it hangs over."""
    seat = layout["seat"]
    if kind == "backrest":
        return seat["size_m"][0] / 2 - abs(seat["backrest_bolt_xy_m"][0])
    return seat["size_m"][1] / 2 - seat["armrest_bolt_y_m"]


def bracket_asset(layout, kind, split):
    """Open chair frame with a mounting flange and no artificial grasp tab."""
    common, spec = layout["bracket"], layout["bracket"][kind]
    thickness, hole = common["bar_thickness_m"], common["hole_m"]
    edge = bracket_reach(layout, kind) + common["edge_clearance_m"]
    inner, width = spec["bar_inner_m"], spec["bar_width_m"]
    # Inboard of the hole the bar is one box, which the jaws take across its
    # thickness to carry it. Past the hole each long edge is a single box:
    # there the jaws hold the bar by its edges while it turns up on its
    # stand, and a seam under a pad would catch it.
    rail = (width - hole) / 2
    shapes = [
        {
            "shape": "box",
            "size": [edge - hole / 2, width, thickness],
            "position": [-(edge + hole / 2) / 2, 0.0, -thickness / 2],
        },
        {
            "shape": "box",
            "size": [inner - hole / 2, hole, thickness],
            "position": [(inner + hole / 2) / 2, 0.0, -thickness / 2],
        },
    ] + [
        {
            "shape": "box",
            "size": [inner + hole / 2, rail, thickness],
            "position": [
                (inner - hole / 2) / 2,
                sign * (width - rail) / 2,
                -thickness / 2,
            ],
        }
        for sign in (-1, 1)
    ]
    length = edge + inner
    panel, post = common["panel_thickness_m"], common["post_width_m"]
    top = layout["seat"]["size_m"][2] + spec["rise_m"]
    x = -edge - panel / 2
    root = common["root_height_m"]
    shapes.append(
        rounded_box(
            [panel, spec["panel_width_m"], root + thickness],
            common["edge_radius_m"],
            [x, 0, (root - thickness) / 2],
        )
    )
    upper_height = (
        spec["panel_height_m"] if kind == "backrest" else spec["rail_height_m"]
    )
    upper_bottom = top - upper_height
    lean = np.tan(np.deg2rad(spec.get("lean_deg", 0)))
    for sign in (-1, 1):
        y = sign * (spec["panel_width_m"] - post) / 2
        lower = rounded_outline([panel, post], common["edge_radius_m"])
        points = np.vstack(
            [
                np.column_stack(
                    (
                        lower[:, 0] + x - lean * z,
                        lower[:, 1] + y,
                        np.full(len(lower), z),
                    )
                )
                for z in (root, upper_bottom)
            ]
        )
        shapes.append(convex(points))
    # Wide back panel, or a narrow arm rail, follows the open support posts.
    upper = rounded_box(
        [panel, spec["panel_width_m"], upper_height],
        common["edge_radius_m"],
        [x - lean * (upper_bottom + top) / 2, 0, (upper_bottom + top) / 2],
        bevel=layout["design"]["edge_radius_m"],
    )
    shapes.append(upper)
    if kind == "armrest":
        pins = common["locating_pins"]
        for sign in (-1, 1):
            y = sign * pins["spacing_m"] / 2
            h = pins["length_m"] - pins["lead_in_m"]
            shapes.append(
                {
                    "shape": "cylinder",
                    "size": [2 * pins["radius_m"], 2 * pins["radius_m"], h],
                    "position": [0, y, h / 2],
                }
            )
            theta = np.linspace(0, 2 * np.pi, 32, endpoint=False)
            points = [
                [r * np.cos(t), y + r * np.sin(t), z]
                for r, z in (
                    (pins["radius_m"], h),
                    (pins["tip_radius_m"], pins["length_m"]),
                )
                for t in theta
            ]
            shapes.append(convex(points))
    return _solid(
        f"b2-{kind}",
        shapes,
        [length + panel + lean * top, spec["panel_width_m"], top + thickness],
        spec["color"],
        split,
        density=layout["design"]["density_kg_m3"],
        friction=0.8,
        grasp_preload_n=7.0,
        grasp_points=[
            [
                x - lean * spec["grasp_depth_m"] - spec["tcp_offset_m"],
                sign * spec["grasp_y_m"],
                spec["grasp_depth_m"],
            ]
            for sign in (-1, 1)
        ],
        grasp_axis=[0.0, 1.0, 0.0],
        tool_approach=[
            np.sin(np.deg2rad(spec["tool_tilt_deg"])),
            0.0,
            np.cos(np.deg2rad(spec["tool_tilt_deg"])),
        ],
        hang_m=top,
        contact_dimension=4,
        torsional_friction=common["torsional_friction_m"],
        locating_pins=common["locating_pins"] if kind == "armrest" else None,
        # For a bracket lying on its panel: where the jaws take the end of
        # the upstanding bar, and the panel's outer top corner the frame
        # pivots on when it is tipped up onto its stand.
        # Grasp hint well below the bar's end: the end passes up between the
        # open fingers.
        bar_grasp=[inner - 0.05, 0.0, -thickness / 2],
        bar_end=[inner, 0.0, -thickness / 2],
        bar_thickness_m=thickness,
        bar_width_m=width,
        # Outer top corner of the upper panel: that panel is an upright
        # slab set outward by the lean, so its outer face is what the
        # bracket lies on and what stands on the table.
        pivot=[-edge - panel - lean * (upper_bottom + top) / 2, 0.0, top],
    )


def bracket_pose(layout, name):
    """Installed pose of a bracket in the seat frame: (position, yaw about z)."""
    kind = "backrest" if name == "backrest" else "armrest"
    x, y = sockets(layout)[name]
    z = -layout["seat"]["size_m"][2] / 2
    # Each frame's bar points from the edge it hangs over towards the centre.
    yaw = {
        "backrest": 0.0 if x < 0 else np.pi,
        "armrest_left": -np.pi / 2,
        "armrest_right": np.pi / 2,
    }[name]
    return kind, [x, y, z], yaw


def rail_asset(layout, kind, length):
    racks, rack = layout["racks"], layout["racks"][kind]
    size = [length, racks["rail_width_m"], rack["rail_height_m"]]
    identity = f"b2_rail_{kind}_{round(length * 1000)}"
    asset = primitive_asset(identity, size, racks["color"], mass=0.2)
    rim = min(racks["rail_width_m"], rack["rail_height_m"] / 2)
    shapes = [
        {
            "shape": "box",
            "size": [length, size[1], rim],
            "position": [0, 0, (size[2] - rim) / 2],
        }
    ]
    for sign in (-1, 1):
        shapes.append(
            {
                "shape": "box",
                "size": [size[1], size[1], size[2] - rim],
                "position": [sign * (length - size[1]) / 2, 0, -rim / 2],
            }
        )
    asset["visual"] = shapes
    asset["collision"] = shapes
    return asset


def stand_asset(layout, kind):
    """Block under a waiting bracket's bar, bracket frame: (asset, x offset).

    It reaches almost to the panel, so the bracket, whose weight is mostly
    panel, cannot tip over the block's edge.
    """
    stands, spec = layout["stands"], layout["bracket"][kind]
    edge = bracket_reach(layout, kind) + layout["bracket"]["edge_clearance_m"]
    low, high = -edge + stands["panel_gap_m"], spec["bar_inner_m"] / 2
    # The block under the bar stands as tall as the hanging frame plus the
    # ledge its panel edge rests on: with no ledge the frame stands on the
    # table itself, which is how a loose bracket is tipped up onto the stand.
    top = layout["seat"]["size_m"][2] + spec["rise_m"]
    height = top + stands["ledge_m"]
    size = [high - low, stands["width_m"], height]
    asset = primitive_asset(f"b2_stand_{kind}", size, stands["color"], mass=0.5)
    offset = (low + high) / 2
    common = layout["bracket"]
    upper_height = (
        spec["panel_height_m"] if kind == "backrest" else spec["rail_height_m"]
    )
    lean = np.tan(np.deg2rad(spec.get("lean_deg", 0)))
    heel_x = -edge - common["panel_thickness_m"] / 2 - lean * (top - upper_height / 2)
    heel_width = common["panel_thickness_m"] + 2 * stands["heel_margin_m"]
    # The line of the heel's outer wall, bracket frame: a loose bracket's
    # panel corner is laid against the sill there before it is tipped up.
    sill = heel_x - heel_width / 2
    if stands["ledge_m"] > 0:
        # A cradle supports the top rail/back panel as well as its mounting
        # flange. Without this heel the tall, leaning backrest tips before
        # the first grasp.
        heel = {
            "shape": "box",
            "size": [heel_width, spec["panel_width_m"], stands["ledge_m"]],
            "position": [heel_x - offset, 0, (stands["ledge_m"] - height) / 2],
        }
        asset["visual"].append(heel)
        asset["collision"].append(heel)
    if stands["sill_m"] > 0:
        # A low sill inside that line: the frame's end butts against it
        # while the bar is pushed, so the frame pivots instead of sliding.
        sill_box = {
            "shape": "box",
            "size": [0.006, stands["sill_width_m"], stands["sill_m"]],
            "position": [sill + 0.003 - offset, 0, (stands["sill_m"] - height) / 2],
        }
        asset["visual"].append(sill_box)
        asset["collision"].append(sill_box)
    mesh = trimesh.util.concatenate([geometry_mesh(p) for p in asset["collision"]])
    asset["bounds"] = mesh.bounds.tolist()
    asset["size"] = mesh.extents.tolist()
    return asset, offset, height, sill


def support_assets(layout):
    """Central assembly column: (asset, position in the seat frame) pairs.

    Two full-height bars crossing at the column core run along the seat's
    diagonals and end under the four leg sockets, so a leg pressed into its
    socket bears straight onto the column. Two posts beside the rear edge,
    between the backrest posts, take the screwing torque; the other edges
    stay open for the bracket flanges.
    """
    support, seat = layout["support"], layout["seat"]["size_m"]
    height, color = support["height_m"], support["color"]
    top = seat[2] / 2
    reach, width = support["arm_reach_m"], support["arm_width_m"]
    shapes = []
    for angle in (45.0, -45.0):
        shapes.append(
            {
                "shape": "box",
                "size": [2 * reach, width, height],
                "position": [0, 0, 0],
                "quaternion": Rotation.from_euler("z", angle, degrees=True)
                .as_quat()
                .tolist(),
            }
        )
    core = support["column_m"]
    shapes.append({"shape": "box", "size": [core, core, height], "position": [0, 0, 0]})
    span = 2 * reach / np.sqrt(2) + width
    asset = primitive_asset("b2_support", [span, span, height], color, mass=1.0)
    asset["visual"] = shapes
    asset["collision"] = shapes
    fixtures = [(asset, [0, 0, top + height / 2])]
    stop, lip = support["stop_m"], support["stop_lip_m"]
    size = [stop[0], stop[1], height + lip]
    y = seat[1] / 2 + support["clearance_m"] + stop[1] / 2
    for index, sign in enumerate((-1, 1)):
        asset = primitive_asset(f"b2_stop_{index}", size, color, mass=0.1)
        fixtures.append(
            (asset, [support["stop_x_m"], sign * y, top - lip + size[2] / 2])
        )
    return fixtures


def tray_asset(layout, count):
    """Block with ``count`` square pockets in a row along x; bolts stand in it."""
    tray = layout["tray"]
    pocket, margin, height = tray["pocket_m"], tray["margin_m"], tray["height_m"]
    spacing = tray["spacing_m"]
    size = [(count - 1) * spacing + pocket + 2 * margin, pocket + 2 * margin, height]
    xs = [(i - (count - 1) / 2) * spacing for i in range(count)]
    shapes = plate_boxes(size, [(x, 0.0, pocket) for x in xs])
    asset = primitive_asset(f"b2_tray_{count}", size, tray["color"], mass=0.5)
    asset["visual"] = shapes
    asset["collision"] = shapes
    return asset, xs


def holder_asset(layout):
    """Round block with a funnel bore: a loose leg dropped in stands up in it.

    The bore's cone catches a stud arriving well off vertical and centres
    the collar on its way down; the stud hangs free in the straight bore and
    the leg waits upright on its collar, ready for the rack-style grasp.
    """
    holder = layout["holders"]
    radius, height = holder["diameter_m"] / 2, holder["height_m"]
    mouth, bore = holder["mouth_m"] / 2, holder["bore_m"] / 2
    cone = height - holder["cone_depth_m"]
    segments = 16
    angles = np.linspace(0, 2 * np.pi, segments + 1)
    shapes = []
    for a, b in zip(angles, angles[1:]):
        points = [
            [r * np.cos(t), r * np.sin(t), z]
            for z, inner in ((0.0, bore), (cone, bore), (height, mouth))
            for r, t in ((inner, a), (radius, a), (radius, b), (inner, b))
        ]
        shapes.append(convex(points))
    asset = primitive_asset(
        "b2_holder", [2 * radius, 2 * radius, height], holder["color"], mass=0.5
    )
    asset["visual"] = shapes
    asset["collision"] = shapes
    return asset


def lowest_point(asset, rotation):
    """Height of the asset's lowest collision point below its origin, rotated."""
    mesh = trimesh.util.concatenate([geometry_mesh(p) for p in asset["collision"]])
    return float(rotation.apply(mesh.vertices)[:, 2].min())


def footprint(asset, rotation):
    """Half extents in x and y of the rotated asset's collision geometry."""
    mesh = trimesh.util.concatenate([geometry_mesh(p) for p in asset["collision"]])
    points = rotation.apply(mesh.vertices)[:, :2]
    return points.min(axis=0), points.max(axis=0)
