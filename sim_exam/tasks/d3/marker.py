"""Visual-only exit marker of the maze tray.

Kept apart from geometry.py: the released maze catalog records that file's
digest as part of its recipe, and the marker does not change the maze.
"""

from sim_exam.tasks.d3.geometry import FLOOR_RADIUS, WALL_THICKNESS, _radial_box


def exit_marker_parts(layout, spec):
    """Visual-only exit marker (task.yaml ``layout.exit_marker``).

    One strip on the floor from the outer corridor's inner wall out through
    the rim exit to the floor edge. It is never collision geometry.
    """
    rim = len(layout.walls)
    strip = spec["strip_thickness_m"]
    part = _radial_box(
        layout.corridor_bounds(rim)[0] + WALL_THICKNESS / 2,
        FLOOR_RADIUS,
        layout.gaps[-1][1],
        strip,
        strip / 2,
        thickness=spec["strip_width_ratio"] * layout.width,
    )
    return [{**part, "color": spec["color"], "name": "exit_marker", "overlay": True}]
