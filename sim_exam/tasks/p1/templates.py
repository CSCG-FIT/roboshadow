"""Authored builds from the scanned brick set (brick_000–brick_006).

The builds are data in task.yaml (each level's ``layout``: pile, turned,
distractors, builds; the format is described there). ``templates()`` turns
them into the tuples ``build()`` reads. A slot places one pile piece:

    (piece id, x, y, yaw, orientation, supports, semantic part[, after])

``x``/``y`` are unscaled metres relative to the work area and ``yaw`` is in
radians. Templates face -Y; ``build()`` turns them so the front faces the
robots.
"""

from dataclasses import dataclass, field

import numpy as np

from sim_exam.tasks import config

CONFIG = config.load(__file__)


@dataclass(frozen=True)
class Level:
    pile: list
    """(piece id, brick kind, colour[, staging lane index])."""
    builds: list
    """(goal id, display name, slots)."""
    turned: set = field(default_factory=set)
    """Pile ids that start on a side face and must be turned over."""
    distractors: list = field(default_factory=list)
    """(brick kinds, colour, size factor); the kind is drawn from the tuple."""
    shapes: list = field(default_factory=list)
    """(group name, pile ids, kinds): one kind per seed for all the pieces."""
    color_schemes: list = field(default_factory=list)
    """Authored colour -> paint colour maps; one per seed, the first authored."""


def _slot(slot):
    x, y = slot["xy_m"]
    return (
        slot["piece"],
        x,
        y,
        float(np.deg2rad(slot["yaw_deg"])),
        slot["orientation"],
        slot["supports"],
        slot["part"],
        *([slot["after"]] if "after" in slot else []),
    )


def templates(level):
    layout = config.level_layout(CONFIG, level)
    return Level(
        [
            (entry["id"], entry["kind"], entry["color"])
            + ((entry["lane"],) if "lane" in entry else ())
            for entry in layout["pile"]
        ],
        [
            (build["id"], build["name"], [_slot(slot) for slot in build["slots"]])
            for build in layout["builds"]
        ],
        turned=set(layout["turned"]),
        distractors=[
            (
                (entry["kind"], *entry.get("alternatives", [])),
                entry["color"],
                entry["size_scale"],
            )
            for entry in layout["distractors"]
        ],
        shapes=_shapes(layout),
        color_schemes=_color_schemes(layout),
    )


def _color_schemes(layout):
    authored = {e["color"] for e in [*layout["pile"], *layout["distractors"]]}
    schemes = layout.get("color_schemes") or [{c: c for c in authored}]
    for scheme in schemes:
        paints = list(scheme.values())
        near = {c for c in scheme if c.startswith("near_")}
        if (
            set(scheme) != authored
            or len(set(paints)) != len(paints)
            or any(scheme[c] != f"near_{scheme[c[5:]]}" for c in near)
        ):
            raise ValueError(f"P1 colour scheme {scheme} breaks the colour roles")
    if any(c != p for c, p in schemes[0].items()):
        raise ValueError("The first P1 colour scheme must be the authored colours")
    return [dict(scheme) for scheme in schemes]


def _shapes(layout):
    pile = {entry["id"]: entry["kind"] for entry in layout["pile"]}
    groups = []
    for name, group in (layout.get("shapes") or {}).items():
        kinds = tuple(group["kinds"])
        if any(pile[identity] != kinds[0] for identity in group["pieces"]):
            raise ValueError(f"P1 shape group {name} must list the pile kind first")
        groups.append((name, tuple(group["pieces"]), kinds))
    return groups
