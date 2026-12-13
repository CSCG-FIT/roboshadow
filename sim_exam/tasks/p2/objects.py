"""A real compartmented shape sorter with tapered hole mouths."""

import numpy as np
from scipy.spatial.transform import Rotation
from shapely.geometry import LineString, Polygon

from sim_exam.core.scene import add_body
from sim_exam.tasks.common.object_geometry import (
    polygon_parts,
    prism,
    regular_polygon,
    wood_asset,
    wooden_box,
)

SHAPES = ("triangle", "square", "circle", "star", "hexagon")
SHAPE_LABELS = dict(
    zip(SHAPES, ("triangle", "square", "circle", "five-pointed star", "hexagon"))
)
COLORS = ("red", "blue", "yellow", "green", "purple")


def block(
    shape,
    width,
    height,
    color,
    split,
    oversized=False,
    *,
    grasp_tilts_deg,
    grasp_preload_n,
):
    p = regular_polygon(shape, width)
    if shape in {"square", "circle"}:
        parts = [
            {
                "shape": "box" if shape == "square" else "cylinder",
                "size": [width, width, height],
            }
        ]
    else:
        parts = polygon_parts(p, height)
    size = [float(np.ptp(p[:, 0])), float(np.ptp(p[:, 1])), height]
    asset = wood_asset(
        f"b1-v3-{split}-{shape}-{width:.6f}-{color}",
        parts,
        size,
        color,
        split=split,
        shape_name=shape,
        color_name=color,
        profile=p.tolist(),
        oversized=oversized,
        grasp_axes=[1] if shape == "triangle" else [0, 1],
        grasp_offset_m=[0, 0, 0],
        grasp_from_top_m=min(0.014, height * 0.45),
        grasp_preload_n=grasp_preload_n,
        grasp_tilts_deg=grasp_tilts_deg,
        contact_dimension=6,
        torsional_friction=0.004,
    )

    asset["visual"] = polygon_parts(p, height)
    if shape == "circle":
        asset["symmetry_axis"] = [0, 0, 1]
        asset["grasp_directions"] = [
            [float(np.cos(a)), float(np.sin(a)), 0]
            for a in np.linspace(0, np.pi, 8, endpoint=False)
        ]
    else:
        n = {"triangle": 3, "square": 4, "star": 5, "hexagon": 6}[shape]
        asset["orientation_symmetries"] = (
            Rotation.from_euler("z", (np.arange(n) * 2 * np.pi / n)[:, None])
            .as_quat()
            .tolist()
        )
        if shape in {"triangle", "star", "hexagon"}:
            count = {"triangle": 3, "star": 5, "hexagon": 3}[shape]
            offset = np.pi / 2 if shape == "triangle" else 0
            asset["grasp_directions"] = [
                [float(np.cos(a)), float(np.sin(a)), 0]
                for a in offset + np.arange(count) * np.pi / count
            ]
    return asset


def lid_parts(shape, width, gap, chamfer, half, thickness):
    # gap is the total outline-width clearance, including at acute star tips.
    inner = Polygon(regular_polygon(shape, width + gap))
    mouth = inner.buffer(chamfer, join_style=2)
    outer = Polygon([[-half, -half], [half, -half], [half, half], [-half, half]])
    angles = {
        float(np.arctan2(y, x) % (2 * np.pi))
        for poly in [inner, mouth, outer]
        for x, y in list(poly.exterior.coords)[:-1]
    }
    angles = sorted(angles)

    def intersect(poly, a):
        ray = LineString([[0, 0], [10 * np.cos(a), 10 * np.sin(a)]])
        point = poly.boundary.intersection(ray)
        if point.geom_type == "MultiPoint":
            point = max(point.geoms, key=lambda p: p.distance(ray.boundary.geoms[0]))
        return [point.x, point.y]

    result = []
    bevel_depth = min(chamfer, thickness * 0.45)
    for a, b in zip(angles, angles[1:] + [angles[0] + 2 * np.pi]):
        p0, p1 = intersect(inner, a), intersect(inner, b)
        q0, q1 = intersect(outer, a), intersect(outer, b)
        r0, r1 = intersect(mouth, a), intersect(mouth, b)
        polygon = np.array([p0, q0, q1, p1])
        if Polygon(polygon).area < 1e-12:
            continue
        lower = prism(polygon, -thickness / 2, thickness / 2 - bevel_depth)
        from sim_exam.tasks.common.object_geometry import convex

        vertices = np.concatenate(
            [
                np.column_stack((polygon, np.full(4, thickness / 2 - bevel_depth))),
                np.column_stack(([r0, q0, q1, r1], np.full(4, thickness / 2))),
            ]
        )
        result.extend([lower, convex(vertices)])
    return result


def add_sorter(scene, shapes, width, gap, chamfer, front_x):
    """The sorter's row of cavities runs along y at ``front_x``."""
    from sim_exam.core.station import TABLE_TOP_Z

    half = max(0.027, width / 2 + gap / 2 + chamfer + 0.009)
    pitch = 2 * half
    centers = [
        (front_x, (len(shapes) - 1 - 2 * index) * half) for index in range(len(shapes))
    ]
    low = np.array([front_x - half, -len(shapes) * half])
    high = np.array([front_x + half, len(shapes) * half])
    bottom = TABLE_TOP_Z + 0.006
    top = bottom + width + 0.012
    lid_thickness = 0.006
    cells = {}
    for shape, (x, y) in zip(shapes, centers):
        parts = lid_parts(shape, width, gap, chamfer, half, lid_thickness)
        for group, start in enumerate(range(0, len(parts), 16)):
            asset = wood_asset(
                f"sorter-lid-{scene.split}-{shape}-{width}-{group}",
                parts[start : start + 16],
                [2 * half, 2 * half, lid_thickness],
                "cream",
                split=scene.split,
            )
            add_body(
                scene,
                f"sorter_{shape}_lid_{group}",
                asset,
                [x, y, top],
                static=True,
                tags=["sorter"],
            )
        cells[shape] = {
            "center": [x, y, (bottom + top - lid_thickness / 2) / 2],
            "half_size": [
                half - 0.004,
                half - 0.004,
                (top - lid_thickness / 2 - bottom) / 2,
            ],
            "opening_z": top + lid_thickness / 2,
            "floor_z": bottom,
            "hole_profile": regular_polygon(shape, width).tolist(),
            "gap": gap,
            "chamfer": chamfer,
        }
    base = wooden_box(
        f"sorter-base-{scene.split}-{width}", [*(high - low), 0.006], split=scene.split
    )
    add_body(
        scene,
        "sorter_base",
        base,
        [*((low + high) / 2), bottom - 0.003],
        static=True,
        tags=["sorter"],
    )
    for axis, count in [(0, 1), (1, len(shapes))]:
        for index in range(count + 1):
            size = [*(high - low), top - bottom - lid_thickness / 2]
            size[axis] = 0.004
            # Cross dividers meet the continuous longitudinal panels at faces.
            if axis == 0:
                size[1] -= 0.008
            pos = [*((low + high) / 2), bottom + size[2] / 2]
            pos[axis] = low[axis] + index * pitch
            if index == 0:
                pos[axis] += 0.002
            elif index == count:
                pos[axis] -= 0.002
            wall = wooden_box(
                f"sorter-panel-{scene.split}-{axis}-{index}-{width}",
                size,
                split=scene.split,
            )
            add_body(
                scene,
                f"sorter_panel_{axis}_{index}",
                wall,
                pos,
                static=True,
                tags=["sorter"],
            )
    scene.metadata["sorter_bounds_xy"] = [low.tolist(), high.tolist()]
    return cells
