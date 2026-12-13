"""P4 Interlocking Puzzles: three unlocking puzzles of increasing depth and precision.

L1 take-apart (one family per seed: bayonet peg, keyhole pin or drawer bar),
L2 sequential movement (wooden trick lock, gated keyhole or catch drawer),
L3 interlocking (six-piece burr). Every level shares the same primitives:
find the one free degree of freedom, move a captured part along it, and
put the released part on a mat.
"""

from sim_exam.core.scene import Scene
from sim_exam.core.station import add_station
from sim_exam.tasks import config
from sim_exam.tasks.common.object_geometry import PALETTE
from sim_exam.tasks.common.randomization import record, stream
from sim_exam.tasks.common.wood_appearance import apply_wood_appearance
from sim_exam.tasks.p4 import bayonet, drawer, keyhole, lockbox, luban
from sim_exam.tasks.p4.common import CONFIG
from sim_exam.tasks.p4.instructions import add_instruction_cards
from sim_exam.tasks.p4.scoring import (
    PuzzleContacts,
    aligned,
    all_removed,
    beyond,
    cleared_above,
    displaced,
    in_slot,
    in_window,
    quality,
    removed,
    resting,
    rotated,
)

# A level's clearance gap between the puzzle's parts is its position tolerance.
GAPS = {level: spec["tolerance_m"] for level, spec in CONFIG["levels"].items()}
BUILDERS = {
    "bayonet": bayonet.build,
    "keyhole": keyhole.build,
    "drawer": drawer.build,
    "lockbox": lockbox.build,
    "gate": keyhole.build,
    "catch": drawer.build,
    "luban": luban.build,
}


def families(level):
    """The puzzle families of L1/L2, in task.yaml order."""
    return list(config.level_layout(CONFIG, level).get("families", {}))


def build(level_config, seed, split, rng):
    level = level_config["level"]
    layout = config.level_layout(CONFIG, level)
    scene = Scene("P4", level, seed, split, level_config["name"], level_config)
    add_station(scene)
    if level < 3:
        names = families(level)
        family = names[int(stream(seed, "P4", level, "family").integers(len(names)))]
        layout = config.merge(
            {k: v for k, v in layout.items() if k != "families"},
            layout["families"][family],
        )
        layout["puzzle"] = family
        templates = layout["templates"]
        layout["dimensions"] = templates[
            int(stream(seed, "P4", level, "structure").integers(len(templates)))
        ]
        record(scene, family=family, structure=layout["dimensions"])
    station = set(scene.metadata)
    BUILDERS[layout["puzzle"]](
        scene, stream(seed, "P4", level, "layout"), GAPS[level], split, layout
    )
    colors = stream(seed, "P4", level, "appearance")
    assignments = {}
    for body in scene.bodies:
        if not {"puzzle_piece", "puzzle_part"} & set(body["tags"]):
            continue
        color = str(colors.choice(layout["color_names"]))
        asset = scene.assets[body["asset_id"]]
        asset["color"] = PALETTE[color]
        asset["color_name"] = color
        apply_wood_appearance(asset, color, finish="stain")
        assignments[body["id"]] = color
    # The puzzle's own plan, not the station's rendering metadata.
    mechanism = {k: v for k, v in scene.metadata.items() if k not in station}
    record(scene, piece_colors=assignments, mechanism=mechanism)
    add_instruction_cards(scene, layout)
    scene.metadata.update(task_revision="P4-v0.1-design", gap_ladder_m=GAPS)
    return scene


TASK = config.definition(
    CONFIG,
    build=build,
    mechanisms=lambda scene: [PuzzleContacts(scene)],
    predicates={
        "aligned": aligned,
        "in_slot": in_slot,
        "in_window": in_window,
        "cleared_above": cleared_above,
        "rotated": rotated,
        "displaced": displaced,
        "beyond": beyond,
        "resting": resting,
        "removed": removed,
        "all_removed": all_removed,
    },
    metrics={"puzzle_force": quality},
)
