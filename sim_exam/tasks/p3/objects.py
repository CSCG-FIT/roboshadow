"""Stud bricks and baseplates for P3.

Dimensions follow BrickSim's grid model (``simphysica.runtime.snap_fit.specs``):
a part's origin is its bottom centre, the body is ``L x W`` pitches by ``H``
plates, and the studs sit on top. Collision is exactly two boxes, the brick
body then a stud-height slab, in that order; the snap-fit mechanism relies on
that order. Studs and the inset visual body are appearance only.

This module stays free of simulator imports so the web preview can build
scenes; ``tests/tasks`` checks the constants against the solver specs.
"""

from __future__ import annotations

import numpy as np

SYSTEMS = {
    # unit length, plate height, stud diameter, stud height [m]
    "lego": (0.008, 0.0032, 0.0048, 0.0017),
    "duplo": (0.016, 0.0064, 0.0094, 0.0045),
}
# Rolling friction of the stud slab only (see brick_asset).
STUD_ROLLING_FRICTION_M = 0.002
# Real bricks are 0.1 mm per side smaller than the stud grid (7.8 mm per
# 8 mm pitch). Colliders keep that clearance too: with zero-gap neighbours a
# sub-millimetre placement error lets a stiff arm shear the adjacent brick.
VISUAL_INSET = {"lego": 0.0001, "duplo": 0.0001}
COLLISION_INSET = 0.0001
# V100 collision fingertips reach 0.4 mm past the task-control TCP along the
# approach axis, measured from the real rig's link7/link8 parts.
FINGERTIP_BEYOND_TCP = 0.0004

# Measured LEGO masses (BrickSim ``core/mass``), kilograms.
_LEGO_MASS = {
    (1, 1): 0.00043,
    (1, 2): 0.00081,
    (1, 4): 0.00157,
    (2, 2): 0.00115,
    (2, 4): 0.00216,
}

COLORS = {
    "red": "#c4281c",
    "blue": "#0d69ac",
    "yellow": "#f5cd30",
    "green": "#287f47",
    "white": "#f2f3f3",
    "orange": "#da8540",
    "baseplate": "#a0a5a9",  # light bluish grey: distinct from every brick
}
COLOR_LABELS = {
    "red": "red",
    "blue": "blue",
    "yellow": "yellow",
    "green": "green",
    "white": "white",
    "orange": "orange",
}


def part_mass(system: str, length: int, width: int, height: int) -> float:
    """BrickSim's LEGO mass (measured or fitted), scaled by volume for DUPLO."""
    key = tuple(sorted((length, width)))
    if height == 3 and key in _LEGO_MASS:
        mass = _LEGO_MASS[key]
    else:
        bricks, plates = divmod(height, 3)
        area, perimeter = length * width, length + width
        mass = (
            bricks * (0.1523 * area + 0.2498 * perimeter - 0.2485)
            + plates * (0.10937 * area + 0.05671 * perimeter - 0.02207)
        ) / 1000
    unit, plate, _, _ = SYSTEMS[system]
    return mass * (unit / 0.008) ** 2 * (plate / 0.0032)


def brick_asset(system, length, width, height, color, *, baseplate=False):
    unit, plate, stud_diameter, stud_height = SYSTEMS[system]
    size_x, size_y, body = length * unit, width * unit, height * plate
    inset = VISUAL_INSET[system]
    mass = part_mass(system, length, width, height)
    studs = [
        {
            "shape": "cylinder",
            "size": [stud_diameter, stud_diameter, stud_height],
            "position": [
                (i + 0.5) * unit - size_x / 2,
                (j + 0.5) * unit - size_y / 2,
                body + stud_height / 2,
            ],
        }
        for i in range(length)
        for j in range(width)
    ]
    square = length == width
    symmetries = [[0, 0, 0, 1], [0, 0, 1, 0]]
    if square:
        s = np.sqrt(0.5)
        symmetries += [[0, 0, s, s], [0, 0, -s, s]]
    kind = "baseplate" if baseplate else "brick"
    return {
        "id": f"b3-{system}-{kind}-{length}x{width}x{height}-{color}",
        "size": [size_x, size_y, body + stud_height],
        "bounds": [
            [-size_x / 2, -size_y / 2, 0.0],
            [size_x / 2, size_y / 2, body + stud_height],
        ],
        "color": COLORS[color],
        "mass": mass,
        "center_of_mass": [0.0, 0.0, body / 2],
        "inertia": (
            mass
            / 12
            * np.diag([size_y**2 + body**2, size_x**2 + body**2, size_x**2 + size_y**2])
        ).tolist(),
        "visual": [
            {
                "shape": "box",
                "size": [size_x - 2 * inset, size_y - 2 * inset, body],
                "position": [0, 0, body / 2],
            },
            *studs,
        ],
        # Order matters: body box, then stud slab (see module docstring).
        "collision": [
            {
                "shape": "box",
                "size": [
                    size_x - 2 * COLLISION_INSET,
                    size_y - 2 * COLLISION_INSET,
                    body,
                ],
                "position": [0, 0, body / 2],
                "friction": 0.5,
            },
            {
                "shape": "box",
                "size": [
                    size_x - 2 * COLLISION_INSET,
                    size_y - 2 * COLLISION_INSET,
                    stud_height,
                ],
                "position": [0, 0, body + stud_height / 2],
                "friction": 1.0,
                # The slab stands in for studs that sit inside the tubes of a
                # brick above, so a partly seated brick cannot tip on it. With
                # 0.1 mm the push out of the slab after a press could flip the
                # released brick 90 deg. Only stud contacts get it: the body
                # box keeps 0.1 mm, so a brick does not stand on an edge on
                # the table (docs/architecture.md#rolling-friction).
                "rolling_friction": STUD_ROLLING_FRICTION_M,
                "studs": True,
            },
        ],
        "brick": {
            "system": system,
            "length": length,
            "width": width,
            "height": height,
        },
        "orientation_symmetries": symmetries,
        # A two-pad grip otherwise has no torsional friction about the jaw
        # axis, and a carried brick pivots out of it (as for P1's blocks).
        "contact_dimension": 6,
        # Grasp hints (part of the asset data).
        "grasp_axes": [0, 1],
        "grasp_ik_attempts": 12,
        # Fingertip depths below the stud tips, as TCP depths (the V100 tips
        # reach just past the TCP), deepest first. Every option keeps the tips
        # above the brick's own bottom face, so a press while holding the
        # brick does not drive them into the brick underneath.
        "grasp_depths_m": [
            stud_height + fraction * body - FINGERTIP_BEYOND_TCP
            for fraction in (0.75, 0.6, 0.45)
        ],
        "grasp_preload_n": 8.0 if system == "duplo" else 1.5,
        "pool": "fixture",
        "provenance": "procedural (BrickSim grid dimensions)",
    }


def grid_pose(plate_pose, plate_asset, length, width, *, layer, cell, along):
    """World pose of a brick whose footprint starts at stud ``cell``.

    ``cell`` is the footprint's minimum corner in the baseplate stud grid,
    ``along`` is ``"x"`` or ``"y"`` for the brick's long (``length``) side,
    and ``layer`` counts bricks below it (all P3 bricks are three plates).
    """
    system = plate_asset["brick"]["system"]
    unit, plate, _, _ = SYSTEMS[system]
    plate_info = plate_asset["brick"]
    extent = (length, width) if along == "x" else (width, length)
    center = np.array(
        [
            (cell[0] + extent[0] / 2) * unit - plate_info["length"] * unit / 2,
            (cell[1] + extent[1] / 2) * unit - plate_info["width"] * unit / 2,
            plate_info["height"] * plate + layer * 3 * plate,
        ]
    )
    yaw = 0.0 if along == "x" else np.pi / 2
    position, rotation = plate_pose
    world = rotation.apply(center) + position
    from scipy.spatial.transform import Rotation

    quaternion = (rotation * Rotation.from_euler("z", yaw)).as_quat()
    return world.tolist(), quaternion.tolist(), extent


def footprint_cells(cell, extent):
    return sorted(
        (cell[0] + i, cell[1] + j) for i in range(extent[0]) for j in range(extent[1])
    )
