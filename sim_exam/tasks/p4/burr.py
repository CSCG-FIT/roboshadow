"""Six-piece burr (Luban lock) generation and pure-translation disassembly analysis.

Sticks are ``2 x 2 x LENGTH`` unit bars. Three mutually perpendicular pairs
occupy the assembly frame (X forward, Y left, Z up; unit cubes are indexed by
their minimum corner):

* ``KX`` / ``LX``: along X, ``y in [-1, 1]``, stacked at ``z in [0, 2]`` (top)
  and ``z in [-2, 0]``.
* ``V1`` / ``V2``: vertical, ``x in [-1, 1]``, side by side at ``y in [0, 2]``
  and ``y in [-2, 0]``.
* ``H1`` / ``H2``: along Y, ``z in [-1, 1]``, side by side at ``x in [0, 2]``
  and ``x in [-2, 0]``.

Every unit cell of the union belongs to exactly one piece (a solid burr): a
notch is a cell a stick gives up to another stick. The assembly rests in a
cradle (base under the vertical sticks, pads under the ends of the horizontal
sticks). A design is accepted when exactly one piece can move in the
assembled state, and every piece afterwards leaves by one straight pull that
a top- or side-grasping arm can execute, with all remaining pieces still
supported by the cradle or by other pieces.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

UNIT_M = 0.012
LENGTH = 10
HALF = LENGTH // 2
CORE = 2
"""Half extent (units) of the notchable central region along a stick."""

STICKS = {
    # name: (axis along the stick, separation axis, side of the pair)
    "KX": (0, 2, +1),
    "LX": (0, 2, -1),
    "V1": (2, 1, +1),
    "V2": (2, 1, -1),
    "H1": (1, 0, +1),
    "H2": (1, 0, -1),
}
ORDER = tuple(STICKS)
LABELS = {
    "KX": "upper bar",
    "LX": "lower bar",
    "V1": "left post",
    "V2": "right post",
    "H1": "front bar",
    "H2": "rear bar",
}
DIRECTIONS = {
    "-x": (-1, 0, 0),
    "+x": (1, 0, 0),
    "-y": (0, -1, 0),
    "+y": (0, 1, 0),
    "+z": (0, 0, 1),
    "-z": (0, 0, -1),
}
# Pull directions the dual-arm station can execute for each stick: X sticks
# slide toward the robots or lift, vertical sticks lift, Y sticks slide toward
# either arm (side grasp) or lift.
ALLOWED = {
    "KX": ("-x", "+z"),
    "LX": ("-x", "+z"),
    "V1": ("+z",),
    "V2": ("+z",),
    "H1": ("+y", "+z"),
    "H2": ("-y", "+z"),
}
STAGGER = {"H1": 2, "H2": -2}
"""Offset (units) of a stick along its own axis. The two Y sticks share a face,
so each is shifted so that one end protrudes beyond its sibling: a top grasp
across X only fits there. The notchable core is unchanged."""
PRIORITY = ("KX", "H1", "H2", "LX", "V1", "V2")
"""Removal preference within a stage: vertical sticks last."""
PAD_HEIGHT = {"LX": 2, "H1": 4, "H2": 4}
"""Cradle pads (units tall) under the outermost unit of these sticks' ends."""


def span(name):
    """Extent of a stick along its axis, in units (min inclusive, max exclusive)."""
    offset = STAGGER.get(name, 0)
    return -HALF + offset, HALF + offset


def pad_ends(name):
    """Stick end cells (units) that get a cradle pad: both ends of a centred
    stick, only the protruding end of a staggered one (its other end rests on
    the assembly, and a pad there would box in the vertical sticks)."""
    lo, hi = span(name)
    offset = STAGGER.get(name, 0)
    if offset > 0:
        return (hi - 1,)
    if offset < 0:
        return (lo,)
    return (lo, hi - 1)


def full_cells(name):
    axis, sep, side = STICKS[name]
    third = 3 - axis - sep
    cells = []
    for a in range(*span(name)):
        for s in (0, 1) if side > 0 else (-2, -1):
            for t in (-1, 0):
                cell = [0, 0, 0]
                cell[axis], cell[sep], cell[third] = a, s, t
                cells.append(tuple(cell))
    return frozenset(cells)


@lru_cache(maxsize=None)
def cradle_cells():
    """Static support cells: a base plane and end pads, in assembly units."""
    cells = set()
    plane = range(-HALF - 4, HALF + 4)
    for x in plane:
        for y in plane:
            cells.add((x, y, -HALF - 1))
    for name, height in PAD_HEIGHT.items():
        axis, sep, side = STICKS[name]
        third = 3 - axis - sep
        bottom = -HALF
        for end in pad_ends(name):
            for s in (0, 1) if side > 0 else (-2, -1):
                for t in (-1, 0):
                    for z in range(bottom, bottom + height):
                        cell = [0, 0, 0]
                        cell[axis], cell[sep], cell[third] = end, s, t
                        cell[2] = z
                        cells.add(tuple(cell))
    return frozenset(cells)


def pad_boxes():
    """(center, size) of the cradle pads in assembly units, for scene assets."""
    boxes = []
    for name, height in PAD_HEIGHT.items():
        axis, sep, side = STICKS[name]
        third = 3 - axis - sep
        for end in pad_ends(name):
            center = [0.0, 0.0, 0.0]
            size = [0.0, 0.0, 0.0]
            center[axis], size[axis] = end + 0.5, 1
            center[sep], size[sep] = (1 if side > 0 else -1), 2
            center[third], size[third] = 0, 2
            center[2], size[2] = -HALF + height / 2, height
            boxes.append((center, size))
    return boxes


@dataclass(frozen=True)
class Design:
    pieces: dict[str, frozenset]
    sequence: tuple[tuple[str, str, int, int], ...]
    """(piece, direction, units to pull before lifting, units to lift)."""
    stages: tuple[tuple[str, ...], ...]

    def to_dict(self):
        return {
            "pieces": {n: sorted(map(list, c)) for n, c in self.pieces.items()},
            "sequence": [list(s) for s in self.sequence],
            "stages": [list(s) for s in self.stages],
            "unit_m": UNIT_M,
            "length_units": LENGTH,
        }


def connected(cells):
    cells = set(cells)
    start = next(iter(cells))
    seen, stack = {start}, [start]
    while stack:
        x, y, z = stack.pop()
        for d in DIRECTIONS.values():
            n = (x + d[0], y + d[1], z + d[2])
            if n in cells and n not in seen:
                seen.add(n)
                stack.append(n)
    return len(seen) == len(cells)


def shifted(cells, direction, k):
    d = DIRECTIONS[direction]
    return {(c[0] + k * d[0], c[1] + k * d[1], c[2] + k * d[2]) for c in cells}


def can_shift(cells, direction, obstacles):
    return not (shifted(cells, direction, 1) & obstacles)


def pull_free(cells, direction, obstacles):
    """Cells can translate to infinity along ``direction`` without collision."""
    d = DIRECTIONS[direction]
    axis = next(i for i in range(3) if d[i])
    for c in cells:
        for o in obstacles:
            if all(o[i] == c[i] for i in range(3) if i != axis) and (
                (o[axis] - c[axis]) * d[axis] > 0
            ):
                return False
    return True


def _above(cells, others):
    return any(
        o[0] == c[0] and o[1] == c[1] and o[2] > c[2] for c in cells for o in others
    )


def lift_units(cells, others):
    """Units to raise the piece so it clears everything near its footprint.

    ``others`` excludes the same-axis sibling: the arm carries away from it.
    """
    xs = {c[0] for c in cells}
    ys = {c[1] for c in cells}
    near = [
        o
        for o in others
        if min(xs) - 1 <= o[0] <= max(xs) + 1 and min(ys) - 1 <= o[1] <= max(ys) + 1
    ]
    if not near:
        return 1
    return max(1, max(o[2] for o in near) + 1 - min(c[2] for c in cells))


def pull_distance(cells, direction, others):
    """Units of straight pull before a vertical lift path is free."""
    if direction == "+z":
        return 0
    for k in range(0, 3 * LENGTH):
        moved = shifted(cells, direction, k)
        if not (moved & others) and not _above(moved, others):
            return k
    raise ValueError("Piece never clears the assembly")


def supported(cells, support):
    """At least one cell rests on ``support`` and the centroid is over it."""
    below = [c for c in cells if (c[0], c[1], c[2] - 1) in support]
    if not below:
        return False
    xy = np.array([c[:2] for c in below], float) + 0.5
    centroid = np.array([c[:2] for c in cells], float).mean(axis=0) + 0.5
    lower, upper = xy.min(axis=0) - 0.5, xy.max(axis=0) + 0.5
    return bool(np.all(centroid >= lower - 1e-9) and np.all(centroid <= upper + 1e-9))


def analyse(pieces, first):
    """Stages and one gravity-safe sequence, or None if the design is invalid."""
    cradle = cradle_cells()
    remaining = set(pieces)

    def obstacles(name, present):
        return set().union(cradle, *(pieces[p] for p in present if p != name))

    for name in pieces:
        for direction in DIRECTIONS:
            if can_shift(pieces[name], direction, obstacles(name, remaining)):
                if name != first:
                    return None
    stages, sequence = [], []
    while remaining:
        stage = []
        for name in sorted(remaining, key=PRIORITY.index):
            for direction in ALLOWED[name]:
                if pull_free(pieces[name], direction, obstacles(name, remaining)):
                    stage.append((name, direction))
                    break
        if not stage:
            return None
        if not stages and [n for n, _ in stage] != [first]:
            return None
        stages.append(tuple(n for n, _ in stage))
        # Vertical sticks stay standing on the base until everything else is
        # gone: lifting one out of the interlock needs 6 units of travel, too
        # long a straight lift from a top grasp; alone they lift out in one.
        if any(STICKS[n][0] != 2 for n, _ in stage):
            stage = [(n, d) for n, d in stage if STICKS[n][0] != 2]
        for name, direction in stage:
            others = obstacles(name, remaining) - cradle
            pull = pull_distance(pieces[name], direction, others)
            if direction == "+z":
                sibling = {
                    p
                    for p in remaining
                    if p != name and STICKS[p][0] == STICKS[name][0]
                }
                lift = lift_units(
                    pieces[name],
                    others - set().union(*(pieces[p] for p in sibling))
                    if sibling
                    else others,
                )
            else:
                lift = 1
            if STICKS[name][0] == 2 and lift > 2:
                return None
            sequence.append((name, direction, pull, lift))
            remaining.discard(name)
            support = set().union(cradle, *(pieces[p] for p in remaining))
            for other in remaining:
                if not supported(pieces[other], support - pieces[other]):
                    return None
    return tuple(stages), tuple(sequence)


def assignment(order, yields):
    """Contested cells go to the earliest piece in ``order``; a lifted piece
    may yield the lowest ``yields[(piece, x, y)]`` cells of that column."""
    rank = {name: i for i, name in enumerate(order)}
    cells = {}
    for name in STICKS:
        for cell in full_cells(name):
            cells.setdefault(cell, []).append(name)
    pieces = {name: set() for name in STICKS}
    for cell, owners in sorted(cells.items()):
        owner = min(owners, key=rank.get)
        depth = yields.get((owner, cell[0], cell[1]), 0)
        if depth and len(owners) > 1:
            low = min(c[2] for c in full_cells(owner) if c[:2] == cell[:2])
            if cell[2] - low < depth:
                owner = min([o for o in owners if o != owner], key=rank.get)
        pieces[owner].add(cell)
    return {n: frozenset(c) for n, c in pieces.items()}


def random_design(rng):
    """Order-driven assignment: contested cells go to the earlier piece, except
    a lifted horizontal stick may yield the lower cells of a column."""
    order = list(ORDER)
    rng.shuffle(order)
    if rng.random() < 0.7:
        order.remove("KX")
        order.insert(0, "KX")
    lifted = [n for n in ("KX", "LX", "H1", "H2") if rng.random() < 0.5]
    yields = {}
    for name in lifted:
        for cell in full_cells(name):
            if -CORE <= cell[STICKS[name][0]] < CORE:
                yields.setdefault((name, cell[0], cell[1]), int(rng.integers(3)))
    pieces = assignment(order, yields)
    if not all(connected(c) for c in pieces.values()):
        return None
    result = analyse(pieces, order[0])
    if result is None:
        return None
    stages, sequence = result
    return Design(pieces, sequence, stages)


def search(count=2, min_stages=4, seed=20260926, max_tries=200000):
    """Sample accepted designs with at least ``min_stages`` stages (slow)."""
    rng = np.random.default_rng(seed)
    designs, seen = [], set()
    for _ in range(max_tries):
        design = random_design(rng)
        if design is None or len(design.stages) < min_stages:
            continue
        signature = tuple(tuple(sorted(design.pieces[n])) for n in ORDER)
        if signature in seen:
            continue
        seen.add(signature)
        designs.append(design)
        if len(designs) >= count:
            break
    return tuple(designs)


CATALOG_PATH = Path(__file__).with_name("burr_catalog.json")


@lru_cache(maxsize=None)
def catalog():
    """Accepted designs from the checked-in catalog, re-verified on load."""
    data = json.loads(CATALOG_PATH.read_text())
    if data.get("length_units") != LENGTH or data.get("unit_m") != UNIT_M:
        raise ValueError("Burr catalog was generated for different stick dimensions")
    designs = []
    for entry in data["designs"]:
        pieces = {n: frozenset(map(tuple, c)) for n, c in entry["pieces"].items()}
        result = analyse(pieces, entry["sequence"][0][0])
        if result is None or [list(s) for s in result[1]] != entry["sequence"]:
            raise ValueError("Burr catalog entry no longer passes analysis")
        designs.append(Design(pieces, result[1], result[0]))
    return tuple(designs)


def write_catalog(path=CATALOG_PATH, **kwargs):
    designs = search(**kwargs)
    path.write_text(
        json.dumps(
            {
                "schema": "sim_exam.b4-burr-catalog.v1",
                "unit_m": UNIT_M,
                "length_units": LENGTH,
                "designs": [d.to_dict() for d in designs],
            },
            indent=1,
        )
    )
    return designs


def boxes(cells, axis_first):
    """Greedy maximal axis-aligned boxes; long runs along the stick axis first."""
    cells = set(cells)
    order = [axis_first] + [i for i in range(3) if i != axis_first]
    result = []
    while cells:
        c = min(cells)
        extent = [1, 1, 1]
        for axis in order:
            while True:
                probe = list(extent)
                probe[axis] += 1
                if _block(c, probe) <= cells:
                    extent = probe
                else:
                    break
        cells -= _block(c, extent)
        result.append((c, tuple(extent)))
    return result


def _block(c, extent):
    return {
        (c[0] + i, c[1] + j, c[2] + k)
        for i in range(extent[0])
        for j in range(extent[1])
        for k in range(extent[2])
    }


def piece_parts(cells, axis, gap_m, unit_m=UNIT_M):
    """Box parts in the assembly frame; only outer faces recede by ``gap_m / 2``."""
    cells = set(cells)
    parts = []
    for corner, extent in boxes(cells, axis):
        lower = np.array(corner, float) * unit_m
        upper = (np.array(corner) + np.array(extent)) * unit_m
        for i in range(3):
            for sign, bound in ((-1, lower), (1, upper)):
                if not _face_cells(corner, extent, i, sign) <= cells:
                    bound[i] -= sign * gap_m / 2
        parts.append(
            {
                "shape": "box",
                "size": (upper - lower).tolist(),
                "position": ((lower + upper) / 2).tolist(),
            }
        )
    return parts


def _face_cells(corner, extent, axis, sign):
    """Cells just outside one face of a block."""
    ranges = [range(corner[i], corner[i] + extent[i]) for i in range(3)]
    ranges[axis] = [corner[axis] + extent[axis] if sign > 0 else corner[axis] - 1]
    return {(i, j, k) for i in ranges[0] for j in ranges[1] for k in ranges[2]}


def canonical(cells):
    """Short stable identifier of a piece's cell set."""
    import hashlib

    return hashlib.sha1(json.dumps(sorted(cells)).encode()).hexdigest()[:10]
