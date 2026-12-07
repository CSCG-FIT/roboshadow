"""T3 L2 connector geometry: RJ45 plug, keyed jack cavities and the GS105 switch.

The plug body and resting latch lever are convex hulls of the user-supplied
``RJ45_Ethernet_Plug.iges`` (see ``scripts/assets/import-f2-connectors.py``);
the original flat jacket continues as a deformable ribbon from the rear face. Jack cavities leave 0.25 mm per face around the plug body and
latch and have a real 1 mm entrance chamfer. Geometry is expressed in metres.

Plug frame: ``x`` is the insertion axis, the nose points to -x, the cable to
+x, the latch to +z. Jack frame: the port opens toward +x; ``u`` is the plug
width axis and ``v`` the plug height axis with the keyway on +v.
"""

import json
import math
from functools import lru_cache

import numpy as np
from scipy.spatial import ConvexHull

from sim_exam.paths import asset_root

PLUG_DIRECTORY = "tasks/f2/plug-flat-v4"

# Measured from the IGES plug (body box without the latch lever).
PLUG_WIDTH = 0.01168
PLUG_HEIGHT = 0.00792
PLUG_LENGTH = 0.02217
LATCH_WIDTH = 0.0061
LATCH_HEIGHT = 0.00402  # resting lever height above the body top
# Only the head is rigid. The 8.8 x 2.5 mm jacket is simulated from its exit.
PLUG_MASS = 0.008

CLEARANCE = 0.00025
CHAMFER = 0.001
CAVITY_DEPTH = 0.020
CAVITY_HALF_WIDTH = PLUG_WIDTH / 2 + CLEARANCE
CAVITY_HALF_HEIGHT = PLUG_HEIGHT / 2 + CLEARANCE
KEYWAY_HALF_WIDTH = LATCH_WIDTH / 2 + CLEARANCE
KEYWAY_ROOF = CAVITY_HALF_HEIGHT + LATCH_HEIGHT + CLEARANCE

# Netgear GS105 housing measured from the STEP model: 100.2 mm deep along the
# port axis, 26.4 mm thick, 94 mm wide. The switch stands on its 94 mm side, so
# the five ports are stacked vertically and their latch keyways point to +y.
SWITCH_SIZE = [0.1002, 0.0264, 0.0940]
SWITCH_MASS = 0.24
SWITCH_JACK = {
    "face_x_m": 0.0503,
    "port_pitch_m": 0.0159,
    "port_centres_z_m": [0.0279, 0.0120, -0.0039, -0.0198, -0.0357],
    "port_centre_y_m": -0.0012,
    "block_y_range_m": [-0.0071, 0.0095],
    "block_z_range_m": [-0.0439, 0.0367],
    "target_port": 2,
}
PORT_FACE_X = SWITCH_JACK["face_x_m"]
# Target port centre in the switch frame; the plug axis must pass through it.
PORT_OFFSET = [
    0.0,
    SWITCH_JACK["port_centre_y_m"],
    SWITCH_JACK["port_centres_z_m"][SWITCH_JACK["target_port"]],
]
FACE_CONTACT_X = PORT_FACE_X + PLUG_LENGTH / 2
MATED_X = FACE_CONTACT_X - CAVITY_DEPTH
# Plug frame relative to the jack frame when keyed: a -90 degree roll about the
# insertion axis puts the latch (+z of the plug) along the keyway direction (+y).
PLUG_IN_JACK_ROTATION = [-math.sin(math.pi / 4), 0.0, 0.0, math.cos(math.pi / 4)]

# Rubber feet (12.3 mm squares, 3 mm tall) on the -y face, measured from the STEP.
RUBBER_FEET_X = [0.03245, -0.03105]
RUBBER_FEET_Z = [0.03495, -0.03495]
RUBBER_FOOT_SIZE = [0.0123, 0.003, 0.0123]


def convex_part(points, color=None):
    vertices = np.unique(np.round(np.asarray(points, float), 9), axis=0)
    hull = ConvexHull(vertices)
    vertices = vertices[hull.vertices]
    hull = ConvexHull(vertices)
    faces = hull.simplices.copy()
    for face, equation in zip(faces, hull.equations):
        a, b, c = vertices[face]
        if np.dot(np.cross(b - a, c - a), equation[:3]) < 0:
            face[1], face[2] = face[2], face[1]
    part = {"shape": "convex", "vertices": vertices.tolist(), "faces": faces.tolist()}
    if color:
        part["color"] = color
    return part


@lru_cache(maxsize=1)
def plug_manifest():
    return json.loads((asset_root() / PLUG_DIRECTORY / "manifest.json").read_text())


@lru_cache(maxsize=1)
def plug_parts():
    """CAD body and latch hulls only, all in the plug frame."""
    return json.loads((asset_root() / PLUG_DIRECTORY / "collision.json").read_text())[
        "parts"
    ]


def _keyed_cavity_walls(face_x, cu, cv, u_range, v_range, axes, color=None):
    """Convex walls around one keyed cavity within a cell.

    ``axes`` maps the local (u, v) directions onto the part frame's y and z:
    ``("y", "z")`` puts the width along y and the keyway toward +z; ``("z", "y")``
    stacks the width along z with the keyway toward +y.
    """
    x0, x1 = face_x - CAVITY_DEPTH, face_x
    xc = x1 - CHAMFER
    u0, u1 = u_range
    v0, v1 = v_range
    hw, hh, kw, kr = (
        CAVITY_HALF_WIDTH,
        CAVITY_HALF_HEIGHT,
        KEYWAY_HALF_WIDTH,
        KEYWAY_ROOF,
    )

    def point(x, u, v):
        p = {"x": x, axes[0]: cu + u, axes[1]: cv + v}
        return [p["x"], p["y"], p["z"]]

    def prism(inner_u, inner_v, outer_u, outer_v, chamfer_u, chamfer_v):
        pts = []
        for x in (x0, xc):
            for u in (inner_u, outer_u):
                for v in (inner_v, outer_v):
                    pts.append(point(x, u, v))
        for u in (inner_u + chamfer_u, outer_u):
            for v in (inner_v + chamfer_v, outer_v):
                pts.append(point(x1, u, v))
        return convex_part(pts, color)

    floor = prism(u0 - cu, -hh, u1 - cu, v0 - cv, 0.0, -CHAMFER)
    roof = prism(u0 - cu, kr, u1 - cu, v1 - cv, 0.0, CHAMFER)
    sides = [
        prism(hw, v0 - cv, u1 - cu, v1 - cv, CHAMFER, 0.0),
        prism(-hw, v0 - cv, u0 - cu, v1 - cv, -CHAMFER, 0.0),
    ]
    shoulders = [
        prism(kw, hh, hw + CHAMFER, kr, CHAMFER, CHAMFER),
        prism(-kw, hh, -hw - CHAMFER, kr, -CHAMFER, CHAMFER),
    ]
    return [floor, roof, *sides, *shoulders]


def switch_jack_parts():
    """Five keyed RJ45 cavities stacked along z on the standing switch's front."""
    jack = SWITCH_JACK
    parts = []
    half_pitch = jack["port_pitch_m"] / 2
    y0, y1 = jack["block_y_range_m"]
    for index, cz in enumerate(jack["port_centres_z_m"]):
        z_lo = (
            cz - half_pitch
            if index < len(jack["port_centres_z_m"]) - 1
            else jack["block_z_range_m"][0]
        )
        z_hi = cz + half_pitch if index > 0 else jack["block_z_range_m"][1]
        parts.extend(
            _keyed_cavity_walls(
                PORT_FACE_X,
                cz,
                jack["port_centre_y_m"],
                (z_lo, z_hi),
                (y0, y1),
                ("z", "y"),
                "#101114",
            )
        )
    return parts


def switch_parts():
    """Housing box behind the jack, front frame around it, feet and jack walls."""
    sx, sy, sz = SWITCH_SIZE
    jack = SWITCH_JACK
    y0, y1 = jack["block_y_range_m"]
    z0, z1 = jack["block_z_range_m"]
    depth = CAVITY_DEPTH
    front = PORT_FACE_X
    shell = "#5c6673"
    parts = [
        {
            "shape": "box",
            "size": [sx - depth - (front - sx / 2), sy, sz],
            "position": [(-sx / 2 + front - depth) / 2, 0, 0],
            "color": shell,
        },
        # Front frame strips around the jack block.
        {
            "shape": "box",
            "size": [depth, sy, sz / 2 - z1],
            "position": [front - depth / 2, 0, (z1 + sz / 2) / 2],
            "color": shell,
        },
        {
            "shape": "box",
            "size": [depth, sy, z0 + sz / 2],
            "position": [front - depth / 2, 0, (z0 - sz / 2) / 2],
            "color": shell,
        },
        {
            "shape": "box",
            "size": [depth, sy / 2 - y1, z1 - z0],
            "position": [front - depth / 2, (y1 + sy / 2) / 2, (z0 + z1) / 2],
            "color": shell,
        },
        {
            "shape": "box",
            "size": [depth, y0 + sy / 2, z1 - z0],
            "position": [front - depth / 2, (y0 - sy / 2) / 2, (z0 + z1) / 2],
            "color": shell,
        },
    ]
    for fx in RUBBER_FEET_X:
        for fz in RUBBER_FEET_Z:
            parts.append(
                {
                    "shape": "box",
                    "size": RUBBER_FOOT_SIZE,
                    "position": [fx, -sy / 2 - RUBBER_FOOT_SIZE[1] / 2, fz],
                    "color": "#141416",
                }
            )
    parts.extend(switch_jack_parts())
    return parts


def switch_extent():
    sx, sy, sz = SWITCH_SIZE
    return [[-sx / 2, -sy / 2 - 0.003, -sz / 2], [PORT_FACE_X, sy / 2, sz / 2]]
