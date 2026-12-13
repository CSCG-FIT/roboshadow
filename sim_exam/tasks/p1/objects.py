"""P1 pieces: the scanned wooden brick set plus procedural wooden solids.

Scanned kinds (``BRICKS``, brick_000–brick_006) use the measured STL meshes
from ``tasks/a1/bricks`` as visuals. Collision uses analytic solids fitted to
the same measured bounds (boxes, a cylinder, extruded triangle / half-disc
profiles and a segmented arch), so stacked faces stay flat and parallel
faces are exactly parallel. Procedural kinds (``PROCEDURAL``: a
hexagonal prism, a trapezoid prism, an inverted T and an L block) are built
from their dimensions in task.yaml and use the collision solids as visuals,
so they need no scanned asset. Every piece is centred on its bounding box;
``kind`` names the brick geometry.
"""

import json
from functools import lru_cache
from itertools import permutations, product

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.paths import asset_root
from sim_exam.tasks import config
from sim_exam.tasks.common.object_geometry import prism, wood_asset
from sim_exam.tasks.common.wood_appearance import apply_wood_appearance

PROCEDURAL = config.load(__file__)["layout"]["procedural_bricks"]
"""Procedural kind -> unscaled dimensions and provenance name (task.yaml)."""
PAINT_COLORS = config.load(__file__)["layout"]["paint_colors"]
"""P1's own paint colours (name -> hex) beyond the shared wood palette."""
PAINT_FOLDER = "tasks/a1/paint"
"""Base-colour maps of P1's own paint colours, per split."""

BRICKS = {
    "half_cylinder": "brick_000",
    "square_plate": "brick_001",
    "rect_plate": "brick_002",
    "arch": "brick_003",
    "triangle": "brick_004",
    "cylinder": "brick_005",
    "cube": "brick_006",
}
"""P1 kind -> scanned brick id."""

# Provenance names stored in each asset. They are part of the hashed asset
# data, so they keep their original Chinese text: half cylinder, square
# plate, rectangular plate, arch, triangular prism, cylinder, cube.
NAMES = {
    "half_cylinder": "半圆柱",
    "square_plate": "方形薄块",
    "rect_plate": "长方形薄块",
    "arch": "拱桥",
    "triangle": "三角棱柱",
    "cylinder": "圆柱",
    "cube": "立方体",
    **{kind: spec["name"] for kind, spec in PROCEDURAL.items()},
}

ARCH_OPENING_RADIUS = 0.0199
"""Measured semicircular opening of brick_003, centred on the bottom edge."""

HALF_TURN = [[0, 0, 0, 1], [0, 0, 1, 0]]


@lru_cache(maxsize=None)
def brick_bounds(kind):
    """Measured (min, max) bounds in metres, bottom face at z = 0."""
    metadata = json.loads(
        (asset_root() / "tasks/a1/bricks" / BRICKS[kind] / "metadata.json").read_text()
    )
    return np.asarray(metadata["bounds_m"], float)


def brick_size(kind):
    bounds = brick_bounds(kind)
    return bounds[1] - bounds[0]


def _hexagon(across_flats):
    """Regular hexagon with two flats facing +-X (corners on the Y axis)."""
    angles = np.deg2rad(np.arange(6) * 60 + 30)
    return np.column_stack((np.cos(angles), np.sin(angles))) * across_flats / np.sqrt(3)


def _procedural_size(kind):
    """Unscaled bounding size (x, y, z) of a procedural kind."""
    spec = PROCEDURAL[kind]
    if kind == "hex_prism":
        flats = spec["across_flats_m"]
        return np.array([flats, flats * 2 / np.sqrt(3), spec["height_m"]])
    if kind == "trapezoid":
        return np.array([spec["bottom_m"], spec["depth_m"], spec["height_m"]])
    if kind in {"t_block", "l_block"}:
        bar, stem = spec["bar_m"], spec["stem_m"]
        return np.array([bar[0], spec["depth_m"], bar[1] + stem[1]])
    raise ValueError(f"Unknown procedural P1 kind: {kind}")


def _procedural_collision(kind, size, factor):
    """Convex parts of a procedural kind, centred on its bounding box."""
    spec = PROCEDURAL[kind]
    w, d, h = size
    if kind == "hex_prism":
        return [prism(_hexagon(w), -h / 2, h / 2)]
    if kind == "trapezoid":
        top = spec["top_m"] * factor
        profile = [
            [-w / 2, -h / 2],
            [w / 2, -h / 2],
            [top / 2, h / 2],
            [-top / 2, h / 2],
        ]
        return [prism(profile, -d / 2, d / 2, plane="xz")]
    # The bar lies on the table; the stem stands on its middle (inverted T)
    # or flush with its +X end (L).
    w, d, h = (float(v) for v in size)
    bar_h = float(spec["bar_m"][1] * factor)
    stem_w = float(spec["stem_m"][0] * factor)
    centre = 0.0 if kind == "t_block" else w / 2 - stem_w / 2
    return [
        {"shape": "box", "size": [w, d, bar_h], "position": [0, 0, -h / 2 + bar_h / 2]},
        {
            "shape": "box",
            "size": [stem_w, d, h - bar_h],
            "position": [centre, 0, bar_h / 2],
        },
    ]


def _box_symmetries(size, tolerance=0.0015):
    rotations = []
    for order in permutations(range(3)):
        for signs in product([-1, 1], repeat=3):
            matrix = np.eye(3)[list(order)] * np.array(signs)[:, None]
            if np.linalg.det(matrix) > 0.5 and np.allclose(
                np.abs(matrix) @ size, size, atol=tolerance
            ):
                rotations.append(Rotation.from_matrix(matrix).as_quat().tolist())
    return rotations


def _collision(kind, size):
    w, d, h = size
    if kind == "arch":
        # The scanned arch is 0.1 mm taller than the scanned cube. A deck
        # spanning both then tilts by that step and slowly creeps in the
        # solver; both are nominally one 30 mm module, so the arch's contact
        # height uses the cube's (the visual mesh keeps its measured shape).
        h = h * brick_size("cube")[2] / brick_size("arch")[2]
    if kind in {"cube", "square_plate", "rect_plate"}:
        return [{"shape": "box", "size": list(size)}]
    if kind == "cylinder":
        return [{"shape": "cylinder", "size": list(size)}]
    if kind == "triangle":
        profile = [[-w / 2, -h / 2], [w / 2, -h / 2], [0, h / 2]]
        return [prism(profile, -d / 2, d / 2, plane="xz")]
    if kind == "half_cylinder":
        angles = np.linspace(0, np.pi, 17)
        profile = np.column_stack((w / 2 * np.cos(angles), -h / 2 + h * np.sin(angles)))
        return [prism(profile, -d / 2, d / 2, plane="xz")]
    if kind == "arch":
        radius = ARCH_OPENING_RADIUS * w / brick_size("arch")[0]
        parts = [
            {
                "shape": "box",
                "size": [w / 2 - radius, d, h],
                "position": [sign * (w / 2 + radius) / 2, 0, 0],
            }
            for sign in [-1, 1]
        ]
        # Vertical strips from the opening's arc to the flat top keep the
        # opening empty in the collision model.
        angles = np.linspace(0, np.pi, 9)
        for a, b in zip(angles[:-1], angles[1:]):
            profile = [
                [radius * np.cos(a), -h / 2 + radius * np.sin(a)],
                [radius * np.cos(a), h / 2],
                [radius * np.cos(b), h / 2],
                [radius * np.cos(b), -h / 2 + radius * np.sin(b)],
            ]
            parts.append(prism(profile, -d / 2, d / 2, plane="xz"))
        return parts
    raise ValueError(f"Unknown P1 brick kind: {kind}")


def piece(kind, color, scale, split, *, size_scale=1.0):
    """A painted instance of one scanned brick at ``scale`` × measured size."""
    factor = scale * size_scale
    procedural = kind in PROCEDURAL
    if procedural:
        size = _procedural_size(kind) * factor
        collision = _procedural_collision(kind, size, factor)
    else:
        bounds = brick_bounds(kind)
        size = (bounds[1] - bounds[0]) * factor
        centre = bounds.mean(axis=0) * factor
        collision = _collision(kind, size)
    identity = f"a1-{split}-{kind}-{color}-" + "x".join(f"{v:.5f}" for v in size)
    asset = wood_asset(
        identity,
        collision,
        size,
        PAINT_COLORS.get(color, color),
        split=split,
        shape_name=kind,
        color_name=color,
        size_class=tuple(round(float(v), 6) for v in size),
        contact_dimension=6,
    )
    if procedural:
        # The visual is the collision solid itself (wood_asset's default).
        asset["provenance"] = {
            "kind": "procedural_brick",
            "name": NAMES[kind],
            "units": "m",
        }
    else:
        path = asset_root() / "tasks/a1/bricks" / BRICKS[kind] / "model.stl"
        asset["visual"] = [
            {
                "shape": "mesh",
                "path": str(path.relative_to(asset_root())),
                "scale": [float(factor)] * 3,
                "position": (-centre).tolist(),
                "drop_degenerate_faces": True,
            }
        ]
        asset["provenance"] = {
            "kind": "scanned_brick_visual_with_fitted_collision",
            "brick": BRICKS[kind],
            "name": NAMES[kind],
            "units": "m",
        }
    preload = max(3.0, asset["mass"] * 9.81 * 6)
    if kind in {"cube", "square_plate", "rect_plate"}:
        asset["orientation_symmetries"] = _box_symmetries(size)
        # Plates stand on edge or lie flat. Grasp hints (part of the asset
        # data): at most 12 mm below the top and at most 45 % of the current
        # height.
        asset["grasp_from_top_m"] = min(0.012, float(size[2]) * 0.45)
        asset["grasp_from_top_max_fraction"] = 0.45
        asset["grasp_preload_n"] = max(6.0, preload)
        if kind == "rect_plate":
            # Long plates are gripped across a narrow side.
            asset["grasp_axes"] = [1, 2]
        if kind == "square_plate":
            # Gripped across the 30 mm edges, not the 15 mm faces.
            asset["grasp_axes"] = [0, 2]
        if kind == "cube":
            # Grip force hint, below the 10 N drive limit.
            asset["grasp_release_force_n"] = 9.5
    elif kind == "cylinder":
        asset.update(
            orientation_symmetries=[[0, 0, 0, 1], [1, 0, 0, 0]],
            symmetry_axis=[0, 0, 1],
            grasp_axes=[0, 1],
            grasp_from_top_m=min(0.018, float(size[2]) * 0.3),
            grasp_preload_n=max(6.0, preload),
        )
    elif kind == "hex_prism":
        # Three pairs of parallel flats; the six 60-degree turns and the
        # flip are equivalent.
        asset.update(
            orientation_symmetries=[
                (
                    Rotation.from_euler("z", 60 * i, degrees=True)
                    * Rotation.from_euler("x", 180 * flip, degrees=True)
                )
                .as_quat()
                .tolist()
                for i in range(6)
                for flip in range(2)
            ],
            grasp_directions=[
                [float(np.cos(a)), float(np.sin(a)), 0.0]
                for a in np.deg2rad([0, 60, 120])
            ],
            grasp_from_top_m=min(0.012, float(size[2]) * 0.45),
            grasp_preload_n=max(6.0, preload),
            grasp_release_force_n=9.5,
        )
    elif kind in {"triangle", "half_cylinder", "trapezoid", "t_block", "l_block"}:
        # Grasp hints on the parallel end faces, low on the profile, above
        # the centre of mass (off-centre only for the L block, which has no
        # symmetry: its stem stands on one end).
        com_x = float(asset["center_of_mass"][0]) if kind == "l_block" else 0
        asset.update(
            orientation_symmetries=[[0, 0, 0, 1]] if kind == "l_block" else HALF_TURN,
            gentle_roll=True,
            grasp_sites=[
                {
                    "name": "low_faces",
                    "position": [com_x, 0, float(-size[2] / 2 + fraction * size[2])],
                    "closing_axis": [0, 1, 0],
                    "width_m": float(size[1]),
                    "tilts_deg": [0, 20, 35],
                }
                for fraction in [0.35, 0.5]
            ],
            grasp_preload_n=max(6.0, preload),
        )
    elif kind == "arch":
        radius = ARCH_OPENING_RADIUS * factor
        leg = float((size[0] / 2 + radius) / 2)
        asset.update(
            orientation_symmetries=HALF_TURN,
            roll_before_grasp=True,
            grasp_sites=[
                {
                    "name": "crown",
                    "position": [
                        0,
                        0,
                        float(size[2] / 2 - 0.3 * (size[2] / 2 - radius)),
                    ],
                    "closing_axis": [0, 1, 0],
                    "width_m": float(size[1]),
                    "tilts_deg": [0, 20, 35],
                },
                *[
                    {
                        "name": f"leg_{name}",
                        "position": [sign * leg, 0, 0],
                        "closing_axis": [0, 1, 0],
                        "width_m": float(size[1]),
                        "tilts_deg": [0, 20, 35],
                    }
                    for name, sign in [("left", -1), ("right", 1)]
                ],
            ],
            grasp_preload_n=max(6.0, preload),
        )
    return apply_wood_appearance(
        asset,
        color,
        finish="paint",
        image=(
            f"{PAINT_FOLDER}/{split}/{color}.png" if color in PAINT_COLORS else None
        ),
    )
