"""Printed base mat: the bottom layer's footprint drawn under each build.

The mat is one static 1 mm sheet whose size and position are shared by both
builds of a level, so the physical scene does not depend on the goal; only
its printed outline follows the selected goal. Bottom-layer bricks are scored
against their absolute footprint (``base_mat_tolerance_m``).
"""

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from sim_exam.core.scene import add_body, canonical_hash, primitive_asset
from sim_exam.core.station import TABLE_TOP_Z
from sim_exam.tasks.config import source_id

THICKNESS = 0.001
MARGIN = 0.03
PIXELS_PER_M = 4000
TOLERANCE = 0.02
"""Bottom bricks count only within 20 mm (XY) of their printed position."""


def footprints(scene, goal):
    """Contact polygons (world XY) of each bottom-layer brick of a goal.

    Only collision parts touching the brick's own bottom are drawn, so an
    arch prints its two feet rather than its whole outline.
    """
    from sim_exam.core.assets import geometry_mesh

    result = []
    for target in goal["targets"]:
        if target["supports"]:
            continue
        asset = scene.assets[target["asset_id"]]
        rotation = Rotation.from_quat(target["quaternion"])
        parts = [
            rotation.apply(geometry_mesh(part).vertices) + target["position"]
            for part in asset["collision"]
        ]
        lowest = min(float(points[:, 2].min()) for points in parts)
        polygons = []
        for points in parts:
            bottom = points[points[:, 2] < lowest + 0.001][:, :2]
            if len(bottom) >= 3 and np.ptp(bottom, axis=0).min() > 1e-4:
                polygons.append(bottom[ConvexHull(bottom).vertices])
        result.append({"body": target["body"], "polygons": polygons})
    return result


def mat_geometry(scene):
    points = np.concatenate(
        [
            poly
            for goal in scene.goals
            for footprint in footprints(scene, goal)
            for poly in footprint["polygons"]
        ]
    )
    low, high = points.min(axis=0) - MARGIN, points.max(axis=0) + MARGIN
    return {
        "size": [*(high - low).tolist(), THICKNESS],
        "center": ((low + high) / 2).tolist(),
    }


def mat_image(scene, goal):
    geometry = scene.metadata["base_mat"]
    sx, sy = geometry["size"][:2]
    cx, cy = geometry["center"]
    width, height = round(sx * PIXELS_PER_M), round(sy * PIXELS_PER_M)
    image = Image.new("RGB", (width, height), "#f6f1e6")
    draw = ImageDraw.Draw(image)

    def pixel(point):
        # Texture rows run from +Y (top) to -Y; columns from -X to +X.
        return (
            (point[0] - cx) / sx * width + width / 2,
            height / 2 - (point[1] - cy) / sy * height,
        )

    line = max(4, round(0.0012 * PIXELS_PER_M))
    draw.rectangle(
        (line, line, width - line, height - line), outline="#8e8778", width=line
    )
    for footprint in footprints(scene, goal):
        for polygon in footprint["polygons"]:
            draw.polygon(
                [pixel(p) for p in polygon],
                fill="#d9d2c2",
                outline="#3d4a44",
                width=line,
            )
    # A small arrow on the robot-facing edge (-X) marks the build's front.
    tip = pixel([cx - sx / 2 + 0.004, cy])
    size = 0.008 * PIXELS_PER_M
    draw.polygon(
        [
            tip,
            (tip[0] + size, tip[1] - size * 0.6),
            (tip[0] + size, tip[1] + size * 0.6),
        ],
        fill="#3d4a44",
    )
    return image


def mat_path(scene, index):
    goal = scene.goals[index]
    digest = canonical_hash(
        {
            "mat": scene.metadata["base_mat"],
            "footprints": [
                {
                    "body": f["body"],
                    "polygons": [np.round(p, 6).tolist() for p in f["polygons"]],
                }
                for f in footprints(scene, goal)
            ],
            "revision": "a1-base-mat-v1",
        }
    )[:12]
    return f"cards/{source_id(scene.task)}-L{scene.level}-{scene.split}-mat-{index}-{digest}.png"


def add_base_mat(scene):
    """Static printed sheet for the selected goal; physics is goal-independent."""
    geometry = scene.metadata["base_mat"]
    size = geometry["size"]
    path = mat_path(scene, scene.selected_goal)
    asset = primitive_asset(
        f"{source_id(scene.task)}-L{scene.level}-{scene.split}-base-mat",
        size,
        "#f6f1e6",
        texture={"image": path},
        uv_axes=[0, 1],
        uv_scale=[1 / size[0], -1 / size[1]],
        uv_offset=[0.5, 0.5],
    )
    add_body(
        scene,
        "base_mat",
        asset,
        [*geometry["center"], TABLE_TOP_Z + THICKNESS / 2],
        static=True,
        tags=["goal_card", "base_mat"],
    )
    for index, goal in enumerate(scene.goals):
        goal["base_mat_image"] = mat_path(scene, index)
        goal["base_mat_tolerance_m"] = TOLERANCE
