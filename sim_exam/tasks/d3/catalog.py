"""Seeded ring-maze construction and a disjoint, published layout catalog."""

import copy
import json
from dataclasses import asdict
from functools import lru_cache

import numpy as np

from sim_exam.core.scene import canonical_hash
from sim_exam.paths import asset_path
from sim_exam.tasks.common.randomization import stream
from sim_exam.tasks.d3 import geometry as g

ROOT = "tasks/e2/catalog"


def wall_polygons(plan):
    """Physical walls intersecting the ball's height, projected onto the tray."""
    from scipy.spatial.transform import Rotation
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    walls = []
    for part in g.collision_parts(plan):
        if (
            part["shape"] != "box"
            or part["position"][2] - part["size"][2] / 2 >= g.BALL_DIAMETER
        ):
            continue
        x, y = np.asarray(part["size"][:2]) / 2
        corners = np.array([[-x, -y, 0], [x, -y, 0], [x, y, 0], [-x, y, 0]])
        vertices = (
            Rotation.from_quat(part.get("quaternion", [0, 0, 0, 1])).apply(corners)
            + part["position"]
        )
        walls.append(Polygon(vertices[:, :2]))
    return unary_union(walls)


def route_clearance(plan):
    """Swept ball clearance against the actual wall polygons, not graph labels."""
    from shapely.geometry import LineString

    return float(LineString(g.route_xy(plan)).distance(wall_polygons(plan)))


def channel_report(plan):
    """Prove connectivity and measure blind arms with a collision-tested graph.

    Split each ring at 2 degree intervals and at every physical opening. An
    edge exists only if the swept steel ball clears the authored collision
    polygons. Unlike the coarse segment graph, this retains the corridor
    tails behind entrances and can measure their actual dead-end lengths.
    """
    from shapely.geometry import LineString

    obstacles = wall_polygons(plan)
    points, edges, rings = {}, {}, []
    openings = [*plan.gaps, *plan.traps]
    for corridor, radius in enumerate(plan.corridors):
        angles = {float(a) for a in np.arange(0, 360, 2)}
        angles.update(
            float(a % 360) for w, a in openings if w in (corridor - 1, corridor)
        )
        if corridor == 0:
            angles.add(float(plan.start_deg % 360))
        ring = []
        for angle in sorted(angles):
            node = (corridor, angle)
            points[node] = radius * np.array(
                [np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))]
            )
            edges[node] = {}
            ring.append(node)
        rings.append(ring)
    points["exit"] = g.route_xy(plan)[-1]
    edges["exit"] = {}

    def connect(a, b, kind):
        line = LineString([points[a], points[b]])
        if line.distance(obstacles) >= g.BALL_DIAMETER / 2 - 1e-10:
            edges[a][b] = edges[b][a] = (float(line.length), kind)

    for ring in rings:
        for a, b in zip(ring, [*ring[1:], ring[0]]):
            connect(a, b, "corridor")
    for wall, angle in openings:
        a = (wall, float(angle % 360))
        b = "exit" if wall == len(plan.walls) else (wall + 1, float(angle % 360))
        connect(a, b, "opening")
    start = (0, float(plan.start_deg % 360))
    parents, frontier = {start: None}, [start]
    while frontier:
        node = frontier.pop()
        for nxt in edges[node]:
            if nxt not in parents:
                parents[nxt] = node
                frontier.append(nxt)
    if "exit" not in parents:
        return {"paths": 0, "blind_spurs": 0, "trap_branches": 0}
    # Each reachable component must be a tree; a cycle permits alternative
    # paths or a loop shortcut. Keep this stricter than endpoint reachability.
    edge_count = sum(len(edges[n]) for n in parents) // 2
    if edge_count != len(parents) - 1:
        return {"paths": 2, "blind_spurs": 0, "trap_branches": 0}
    route, node = set(), "exit"
    while node is not None:
        route.add(node)
        node = parents[node]
    spurs, traps, lengths = 0, 0, []
    for junction in route:
        for neighbor, (distance, kind) in edges[junction].items():
            if neighbor in route:
                continue
            branch = [(neighbor, junction, distance, kind == "opening")]
            longest, crosses = 0.0, False
            while branch:
                node, previous, length, crossing = branch.pop()
                longest, crosses = max(longest, length), crosses or crossing
                for nxt, (step, edge_kind) in edges[node].items():
                    if nxt != previous:
                        branch.append(
                            (
                                nxt,
                                node,
                                length + step,
                                crossing or edge_kind == "opening",
                            )
                        )
            if crosses:
                traps += 1
            elif longest > 2 * g.BALL_DIAMETER:
                spurs += 1
                lengths.append(longest)
    return {
        "paths": 1,
        "blind_spurs": spurs,
        "trap_branches": traps,
        "spur_lengths_m": sorted(lengths),
    }


def blind_spurs(plan):
    """Measure dead-end extensions behind each route entry in angular space."""
    count = 0
    entries = [plan.start_deg, *(a for _, a in plan.gaps[:-1])]
    for i, (entry, direction, radius) in enumerate(
        zip(entries, plan.directions, plan.corridors)
    ):
        angles = [(direction * (entry - a)) % 360 for c, a in plan.stops if c == i]
        extension = (
            np.deg2rad(min(angles)) * radius - (g.WALL_THICKNESS + g.BALL_DIAMETER) / 2
        )
        if extension > 2 * g.BALL_DIAMETER:
            count += 1
    return count


def identity(plan):
    """Ignore global rotation and reflection when deduplicating exam layouts."""

    def normalized(sign):
        data = asdict(plan)
        data["start_deg"] = 0
        for key in ("gaps", "stops", "traps"):
            data[key] = sorted(
                (i, round((sign * (a - plan.start_deg)) % 360, 4)) for i, a in data[key]
            )
        data["directions"] = [sign * d for d in data["directions"]]
        return canonical_hash(data)

    return min(normalized(1), normalized(-1))


def generate(level, rng):
    spec = g.CONFIG["layout"]["generation"]
    baseline = g.layout(level)
    nominal = np.linalg.norm(np.diff(g.route_xy(baseline), axis=0), axis=1).sum()
    for _ in range(spec["max_attempts"]):
        plan = copy.deepcopy(baseline)
        plan.start_deg = float(rng.uniform(0, 360))
        plan.directions = rng.choice([-1, 1], len(plan.corridors)).tolist()
        plan.gaps, plan.stops, plan.traps = [], [], []
        entry = plan.start_deg
        for i, direction in enumerate(plan.directions):
            sweep = float(rng.uniform(*spec["leg_degrees"]))
            angle = (entry + direction * sweep) % 360
            plan.gaps.append((i, angle))
            plan.stops.append((i, g._stop_deg(plan, i, angle, direction)))
            blind = level >= 2 and i in (1, 3)
            clearance = (
                float(rng.uniform(*spec["blind_degrees"]))
                if blind
                else (
                    spec["start_backstop_deg"]
                    if i == 0
                    else plan.opening_half_deg(i - 1)
                    + spec["entry_backstop_margin_deg"]
                )
            )
            plan.stops.append((i, (entry - direction * clearance) % 360))
            entry = angle
        length = np.linalg.norm(np.diff(g.route_xy(plan), axis=0), axis=1).sum()
        if (
            not nominal * spec["length_ratio"][0]
            <= length
            <= nominal * spec["length_ratio"][1]
        ):
            continue
        if g.unique_route_report(plan)["paths"] != 1:
            continue
        if level == 3:
            for wall in (0, 2):
                candidates = rng.permutation(np.arange(0, 360, 5)).tolist()
                for angle in candidates:
                    if any(
                        abs((angle - a + 180) % 360 - 180)
                        < 2 * plan.opening_half_deg(wall)
                        + spec["trap_opening_margin_deg"]
                        for w, a in [*plan.gaps, *plan.traps]
                        if w == wall
                    ):
                        continue
                    if any(
                        abs((angle - a + 180) % 360 - 180)
                        < spec["trap_stop_margin_deg"]
                        for c, a in plan.stops
                        if c in (wall, wall + 1)
                    ):
                        continue
                    plan.traps.append((wall, float(angle)))
                    report = g.unique_route_report(plan)
                    if report["paths"] == 1 and report["blind_branches"] == len(
                        plan.traps
                    ):
                        break
                    plan.traps.pop()
            if len(plan.traps) != 2:
                continue
        if blind_spurs(plan) != (0 if level == 1 else 2):
            continue
        if route_clearance(plan) < g.BALL_DIAMETER / 2:
            continue
        report = channel_report(plan)
        if (report["paths"], report["blind_spurs"], report["trap_branches"]) != (
            1,
            0 if level == 1 else 2,
            2 if level == 3 else 0,
        ):
            continue
        return plan
    raise ValueError(f"Could not construct a qualified ring maze at level {level}")


@lru_cache(maxsize=1)
def catalog():
    return json.loads(asset_path(f"{ROOT}/manifest.json").read_text())


def select(level, seed, split):
    entries = [
        entry
        for entry in catalog()["entries"]
        if entry["level"] == level and entry["split"] == split
    ]
    if not entries:
        raise ValueError(f"No published mazes for level {level}, split {split}")
    entry = entries[int(stream(seed, "D3", level, "layout").integers(len(entries)))]
    return g.Layout(**entry["layout"]), entry
