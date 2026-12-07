"""Concentric labyrinth geometry for the E2 disk maze.

The tray is a round wooden labyrinth: ring corridors separated by thin ring
walls, radial stop walls, one hub, one rim with a single exit opening. The
three authored baseline layouts (task.yaml: layout.mazes) bound the generated
catalog's corridor widths and path-length budgets. Episodes select published
generated layouts by seed; visuals and collision solids use the same Layout.

All lengths are metres in the disk's local frame. The floor top is z = 0.
Angles in the layout tables are degrees, counter-clockwise from local +x.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.tasks import config

CONFIG = config.load(__file__)

FLOOR_RADIUS = 0.130
FLOOR_THICKNESS = 0.008
RIM_INNER = 0.121
RIM_OUTER = 0.128
RIM_HEIGHT = 0.022
WALL_THICKNESS = 0.004
WALL_HEIGHT = 0.012
BALL_DIAMETER = 0.012
# Openings are the corridor width plus this clearance.
GAP_CLEARANCE = 0.004
COVER_RADIUS = 0.125
COVER_THICKNESS = 0.003
COVER_Z = RIM_HEIGHT + COVER_THICKNESS / 2
HANDLE_RADIUS = 0.140
HANDLE_TUBE = 0.020
HANDLE_Z = 0.040
LUG_ANGLES_DEG = (0.0, 120.0, 240.0)
EXIT_ROUTE_RADIUS = 0.140
ARC_SEGMENT_DEG = 5.0


@dataclass
class Layout:
    level: int
    width: float
    hub_radius: float
    corridors: list[float]
    walls: list[float]
    start_deg: float
    # Route openings in order: (wall index, centre angle). The last entry
    # uses wall index len(walls) and is the rim exit.
    gaps: list[tuple[int, float]]
    # Travel direction inside each corridor along the route: +1 CCW, -1 CW.
    directions: list[int]
    # Radial stop walls: (corridor index, centre angle).
    stops: list[tuple[int, float]] = field(default_factory=list)
    # Blind openings off the route: (wall index, centre angle).
    traps: list[tuple[int, float]] = field(default_factory=list)

    @property
    def wall_radius(self):
        return [*self.walls, (RIM_INNER + RIM_OUTER) / 2]

    def opening_half_deg(self, wall):
        radius = self.wall_radius[wall]
        return np.degrees((self.width + GAP_CLEARANCE) / 2 / radius)

    def corridor_bounds(self, index):
        inner = self.hub_radius if index == 0 else self.walls[index - 1]
        outer = self.walls[index] if index < len(self.walls) else RIM_INNER
        return inner, outer


def _stop_deg(layout, wall, gap_deg, side):
    """Angle of a stop wall whose face meets the opening edge on ``side``."""
    radius = layout.wall_radius[wall]
    edge = gap_deg + side * layout.opening_half_deg(wall)
    return edge + side * np.degrees(WALL_THICKNESS / 2 / radius)


def _stop(layout, stop):
    """``(corridor, angle)`` of a stop wall: at an angle or beside an opening."""
    if "deg" in stop:
        return (stop["corridor"], stop["deg"])
    wall, gap_deg = layout.gaps[stop["beside_opening"]]
    return (stop["corridor"], _stop_deg(layout, wall, gap_deg, stop["side"]))


def layout(level):
    """The level's maze (task.yaml: ``layout.mazes`` plus the level's traps)."""
    if level not in CONFIG["levels"]:
        raise ValueError(f"E2 has no level {level}")
    spec = config.level_layout(CONFIG, level)
    maze = spec["mazes"][spec["maze"]]
    plan = Layout(
        level=level,
        width=maze["corridor_width_m"],
        hub_radius=maze["hub_radius_m"],
        corridors=maze["corridor_radii_m"],
        walls=maze["wall_radii_m"],
        start_deg=maze["start_deg"],
        gaps=[tuple(gap) for gap in maze["openings"]],
        directions=maze["directions"],
    )
    plan.stops = [_stop(plan, stop) for stop in maze["stops"]]
    plan.traps = [tuple(trap) for trap in spec.get("traps", [])]
    return plan


def _wrap(deg):
    return float(np.mod(deg, 360.0))


def wall_openings(layout, wall):
    """Centre angles and half widths of all openings in a ring wall."""
    openings = [g for w, g in layout.gaps if w == wall]
    openings += [g for w, g in layout.traps if w == wall]
    half = layout.opening_half_deg(wall)
    return [(_wrap(g), half) for g in openings]


def closed_arcs(openings):
    """Closed angular intervals (deg) of a ring wall between its openings."""
    if not openings:
        return [(0.0, 360.0)]
    spans = sorted((_wrap(c - h), _wrap(c + h)) for c, h in openings)
    arcs = []
    for index, (_, end) in enumerate(spans):
        start = spans[(index + 1) % len(spans)][0]
        if start <= end:
            start += 360.0
        arcs.append((end, start))
    return arcs


def _arc_boxes(radius, thickness, height, arcs, z):
    parts = []
    for start, end in arcs:
        count = max(1, int(np.ceil((end - start) / ARC_SEGMENT_DEG)))
        step = (end - start) / count
        chord = 2 * (radius + thickness / 2) * np.tan(np.radians(step) / 2)
        for k in range(count):
            angle = np.radians(start + (k + 0.5) * step)
            parts.append(
                dict(
                    shape="box",
                    size=[thickness, chord + 0.0004, height],
                    position=[radius * np.cos(angle), radius * np.sin(angle), z],
                    quaternion=Rotation.from_euler("z", angle).as_quat().tolist(),
                )
            )
    return parts


def _radial_box(inner, outer, deg, height, z, thickness=WALL_THICKNESS):
    angle = np.radians(deg)
    mid = (inner + outer) / 2
    return dict(
        shape="box",
        size=[outer - inner, thickness, height],
        position=[mid * np.cos(angle), mid * np.sin(angle), z],
        quaternion=Rotation.from_euler("z", angle).as_quat().tolist(),
    )


def collision_parts(layout):
    """Convex tray parts: floor, hub, ring/stop walls, rim, cover, handle."""
    parts = [
        dict(
            shape="cylinder",
            size=[2 * FLOOR_RADIUS, 2 * FLOOR_RADIUS, FLOOR_THICKNESS],
            position=[0, 0, -FLOOR_THICKNESS / 2],
        ),
        dict(
            shape="cylinder",
            size=[2 * layout.hub_radius, 2 * layout.hub_radius, WALL_HEIGHT],
            position=[0, 0, WALL_HEIGHT / 2],
        ),
    ]
    for wall, radius in enumerate(layout.walls):
        parts += _arc_boxes(
            radius,
            WALL_THICKNESS,
            WALL_HEIGHT,
            closed_arcs(wall_openings(layout, wall)),
            WALL_HEIGHT / 2,
        )
    for corridor, deg in layout.stops:
        inner, outer = layout.corridor_bounds(corridor)
        parts.append(
            _radial_box(
                inner - WALL_THICKNESS / 2,
                outer + WALL_THICKNESS / 2,
                deg,
                WALL_HEIGHT,
                WALL_HEIGHT / 2,
            )
        )
    parts += _arc_boxes(
        (RIM_INNER + RIM_OUTER) / 2,
        RIM_OUTER - RIM_INNER,
        RIM_HEIGHT,
        closed_arcs(wall_openings(layout, len(layout.walls))),
        RIM_HEIGHT / 2,
    )
    parts.append(
        dict(
            shape="cylinder",
            size=[2 * COVER_RADIUS, 2 * COVER_RADIUS, COVER_THICKNESS],
            position=[0, 0, COVER_Z],
        )
    )
    parts += handle_parts()
    return parts


def handle_parts():
    """Integral ring handle on three lugs; box segments for grasp contacts."""
    parts = []
    for deg in LUG_ANGLES_DEG:
        parts.append(
            _radial_box(
                RIM_INNER,
                HANDLE_RADIUS,
                deg,
                HANDLE_Z - RIM_HEIGHT,
                (HANDLE_Z + RIM_HEIGHT) / 2,
                thickness=0.016,
            )
        )
    parts += _arc_boxes(
        HANDLE_RADIUS, HANDLE_TUBE, HANDLE_TUBE, [(0.0, 360.0)], HANDLE_Z
    )
    return parts


def route_xy(layout):
    """Corridor centre-line polyline from the start to just outside the exit."""
    points = []
    angle = layout.start_deg
    for corridor, (radius, (wall, gap), direction) in enumerate(
        zip(layout.corridors, layout.gaps, layout.directions)
    ):
        sweep = _wrap(direction * (gap - angle))
        count = max(2, int(np.ceil(sweep / 4.0)) + 1)
        for k in range(count):
            a = np.radians(angle + direction * sweep * k / (count - 1))
            points.append([radius * np.cos(a), radius * np.sin(a)])
        angle = gap
        if corridor + 1 < len(layout.corridors):
            a = np.radians(gap)
            points.append(
                [
                    layout.corridors[corridor + 1] * np.cos(a),
                    layout.corridors[corridor + 1] * np.sin(a),
                ]
            )
    a = np.radians(layout.gaps[-1][1])
    points.append([EXIT_ROUTE_RADIUS * np.cos(a), EXIT_ROUTE_RADIUS * np.sin(a)])
    return np.array(points)


def segment_graph(layout):
    """Corridor segments between stop walls and the openings joining them.

    Nodes are ``(corridor, segment)``; ``"exit"`` is the rim opening. The
    result is used to prove that the authored maze has exactly one route and
    to count blind branches.
    """
    segments = {}
    for corridor in range(len(layout.corridors)):
        stops = sorted(_wrap(d) for c, d in layout.stops if c == corridor)
        if not stops:
            segments[corridor] = [(0.0, 360.0)]
            continue
        segments[corridor] = [
            (
                stops[i],
                stops[(i + 1) % len(stops)] + (360.0 if i + 1 == len(stops) else 0),
            )
            for i in range(len(stops))
        ]

    def locate(corridor, deg):
        for index, (start, end) in enumerate(segments[corridor]):
            if start <= _wrap(deg) < end or start <= _wrap(deg) + 360.0 < end:
                return (corridor, index)
        raise ValueError(f"Angle {deg} is not inside corridor {corridor}")

    edges = []
    for wall, deg in [*layout.gaps, *layout.traps]:
        if wall == len(layout.walls):
            edges.append((locate(wall, deg), "exit"))
        else:
            edges.append((locate(wall, deg), locate(wall + 1, deg)))
    nodes = {n for c in segments for n in [(c, i) for i in range(len(segments[c]))]}
    nodes.add("exit")
    return nodes, edges, locate(0, layout.start_deg)


def unique_route_report(layout):
    """Count simple start-to-exit paths and blind branches of the maze graph."""
    nodes, edges, start = segment_graph(layout)
    adjacency = {n: set() for n in nodes}
    for a, b in edges:
        adjacency[a].add(b)
        adjacency[b].add(a)

    paths = []

    def walk(node, path):
        if node == "exit":
            paths.append(path)
            return
        for nxt in adjacency[node]:
            if nxt not in path:
                walk(nxt, [*path, nxt])

    walk(start, [start])
    route = paths[0] if len(paths) == 1 else None
    branches = 0
    if route is not None:
        for node in route[:-1]:
            branches += len(adjacency[node] - set(route))
    reachable, frontier = {start}, [start]
    while frontier:
        node = frontier.pop()
        for nxt in adjacency[node]:
            if nxt not in reachable:
                reachable.add(nxt)
                frontier.append(nxt)
    return {
        "paths": len(paths),
        "blind_branches": branches,
        "route_segments": len(route) - 1 if route else None,
        "sealed_segments": len(nodes - reachable),
    }
