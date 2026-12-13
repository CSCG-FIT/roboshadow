"""P3: snap-fit stud-brick assembly (spec section P3).

Bricks attach only when pressed home: ``SnapFit`` (a BrickSim port) connects
a brick after its body presses on the studs below with the level's snap force
while aligned to the stud grid, and a clutch whose friction capacity is
exceeded lets go again. L1 stacks two DUPLO bricks, L2 builds a two-layer
staggered wall of four LEGO 2x4 bricks, L3 three staggered layers of six
small LEGO bricks with a 2x2 overhanging by one row (two studs held).

This is the documented exception to physical-contact-only placement in
AGENTS.md: grasping, carrying and alignment stay physical, and the connection
itself is a measured, breakable constraint.
"""

from dataclasses import asdict

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.scene import Checkpoint, Scene, add_body
from sim_exam.core.station import TABLE_TOP_Z, add_station, reference_view
from sim_exam.tasks import config
from sim_exam.tasks.common.randomization import record, stream
from sim_exam.tasks.p3.objects import (
    COLOR_LABELS,
    brick_asset,
    footprint_cells,
    grid_pose,
)
from sim_exam.tasks.p3.scoring import SnapFit, complete, quality, snapped

CONFIG = config.load(__file__)
LAYOUT = CONFIG["layout"]
PLATE_CENTER = tuple(LAYOUT["plate_center_m"])
COLOR_ORDER = LAYOUT["colors"]


NUMBER_WORDS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight")


def _listing(words):
    words = list(words)
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def inventory_text(system, inventory):
    """The loose bricks as the prompt names them: counts, sizes and colours."""
    sizes = {}
    for _, dims, *_rest in inventory:
        size = f"{min(dims)}x{max(dims)}"
        sizes[size] = sizes.get(size, 0) + 1
    counts = _listing(f"{NUMBER_WORDS[n]} {size}" for size, n in sizes.items())
    colors = _listing(COLOR_ORDER[: len(inventory)])
    return f"{counts} {system.upper()} bricks ({colors})"


def corner_text(markers):
    """The baseplate's corner marks, e.g. ``red near-right``."""
    return ", ".join(
        f"{color} {corner.replace('_', '-')}"
        for corner, color in markers["colors"].items()
    )


def _template(bricks):
    # body, (length, width), layer, footprint min cell, long side along, supports
    return [
        (
            brick["body"],
            tuple(brick["size"]),
            brick["layer"],
            tuple(brick["cell"]),
            brick["along"],
            brick["supports"],
        )
        for brick in bricks
    ]


TEMPLATES = {
    level: [
        (template["id"], template["name"], _template(template["bricks"]))
        for template in config.level_layout(CONFIG, level)["templates"]
    ]
    for level in CONFIG["levels"]
}
LEVEL_SETUP = {
    # system, baseplate studs, staging (x, y) per brick
    level: (
        layout["system"],
        layout["baseplate_studs"],
        [tuple(xy) for xy in layout["staging_xy_m"]],
    )
    for level, layout in (
        (level, config.level_layout(CONFIG, level)) for level in CONFIG["levels"]
    )
}


def _align_robot_colliders(scene):
    for robot in scene.robots:
        # Newton's default 100 mm proximity gap turns the compound fingers
        # into thousands of separated contacts; use the task's contact gap.
        robot.setdefault("contact", {})["gap"] = scene.config["params"].get(
            "contact_gap", 0.0001
        )


def _rotate(template, plate_studs):
    """The same structure turned 90 degrees about the baseplate centre."""
    rotated = []
    for body, dims, layer, cell, along, supports in template:
        extent = dims if along == "x" else (dims[1], dims[0])
        new_cell = (plate_studs - cell[1] - extent[1], cell[0])
        rotated.append(
            (body, dims, layer, new_cell, "y" if along == "x" else "x", supports)
        )
    return rotated


def _mirror(template, plate_studs):
    """The same structure mirrored across the baseplate's x axis."""
    mirrored = []
    for body, dims, layer, cell, along, supports in template:
        extent = dims if along == "x" else (dims[1], dims[0])
        mirrored.append(
            (
                body,
                dims,
                layer,
                (cell[0], plate_studs - cell[1] - extent[1]),
                along,
                supports,
            )
        )
    return mirrored


def _grip_faces(template, index):
    """Brick sides the fingers may close on without touching a neighbour.

    Returns ``"length"`` (fingers on the two short end faces), ``"width"``
    (fingers on the long faces), or both, judged on the brick's own layer
    against every brick placed before it.
    """
    body, dims, layer, cell, along, _ = template[index]
    extent = dims if along == "x" else (dims[1], dims[0])
    own = set(footprint_cells(cell, extent))
    occupied = set()
    for other in template[:index]:
        _, o_dims, o_layer, o_cell, o_along, _ = other
        if o_layer != layer:
            continue
        o_extent = o_dims if o_along == "x" else (o_dims[1], o_dims[0])
        occupied.update(footprint_cells(o_cell, o_extent))
    blocked_x = any((i + d, j) in occupied for i, j in own for d in (-1, 1))
    blocked_y = any((i, j + d) in occupied for i, j in own for d in (-1, 1))
    faces = []
    # Fingers closing along world x touch the faces normal to x.
    if not blocked_x:
        faces.append("length" if along == "x" else "width")
    if not blocked_y:
        faces.append("width" if along == "x" else "length")
    return faces


def build(level_config, seed, split, rng):
    level = level_config["level"]
    system, plate_studs, staging = LEVEL_SETUP[level]
    layout = config.level_layout(CONFIG, level)
    scene = Scene("P3", level, seed, split, level_config["name"], level_config)
    placement_rng = stream(seed, "P3", level, "staging") if level < 3 else rng
    if layout.get("shuffle_staging"):
        staging = placement_rng.permutation(staging).tolist()
    add_station(scene)
    _align_robot_colliders(scene)

    plate_asset = brick_asset(
        system, plate_studs, plate_studs, 1, "baseplate", baseplate=True
    )
    plate_asset["corner_markers"] = layout["corner_markers"]
    plate_position = [*PLATE_CENTER, TABLE_TOP_Z]
    plate_rotation = Rotation.identity()
    add_body(
        scene,
        "baseplate",
        plate_asset,
        plate_position,
        static=True,
        tags=["b3_baseplate"],
    )

    view = layout["reference_view"]
    templates = list(TEMPLATES[level])
    if len(templates) == 1:
        # One authored structure, turned so its layer-1 neighbours sit along
        # world y, plus that layout's mirror image.
        identity, name, template = templates[0]
        turned = _rotate(template, plate_studs)
        templates = [
            (identity, name, turned),
            (
                identity + "_mirrored",
                name + " (mirrored)",
                _mirror(turned, plate_studs),
            ),
        ]
    # Shift the whole structure on the plate; every seed keeps it inside.
    shift_limit = layout["structure_shift_cells"]
    shift = rng.integers(-shift_limit, shift_limit + 1, size=2)
    colors = list(rng.permutation(COLOR_ORDER[: len(templates[0][2])]))

    inventory = templates[0][2]
    occupied = []
    for index, (body, dims, *_rest) in enumerate(inventory):
        asset = brick_asset(system, dims[0], dims[1], 3, colors[index])
        x, y = staging[index]
        # Staged long side along y.
        yaw_jitter = layout["staging_yaw_jitter_rad"]
        jitter = layout["staging_jitter_m"]
        radius = float(np.linalg.norm(asset["size"][:2]) / 2)
        for _ in range(layout.get("staging_attempts", 1)):
            yaw = np.pi / 2 + (
                placement_rng.uniform(-yaw_jitter, yaw_jitter) if yaw_jitter else 0.0
            )
            xy = np.asarray([x, y]) + placement_rng.uniform(-jitter, jitter, 2)
            if all(
                np.linalg.norm(xy - other)
                >= radius + other_radius + layout.get("staging_clearance_m", 0.0)
                for other, other_radius in occupied
            ):
                break
        else:
            raise ValueError("No separated P3 staging positions")
        occupied.append((xy, radius))
        add_body(
            scene,
            body,
            asset,
            [
                *xy.tolist(),
                TABLE_TOP_Z + layout["staging_lift_m"],
            ],
            quaternion=Rotation.from_euler("z", yaw).as_quat().tolist(),
            tags=["b3_brick", "required"],
        )
    body_colors = {body: colors[i] for i, (body, *_rest) in enumerate(inventory)}
    record(
        scene,
        staging={
            b["id"]: {"position": b["position"], "quaternion": b["quaternion"]}
            for b in scene.bodies
            if "b3_brick" in b.get("tags", [])
        },
    )
    asset_ids = {b["id"]: b["asset_id"] for b in scene.bodies}

    max_layer = max(entry[2] for entry in inventory)
    prompt = {
        "bricks": inventory_text(system, inventory),
        "mark": layout["corner_markers"]["size_studs"],
        "corners": corner_text(layout["corner_markers"]),
        "snap_force_n": level_config["params"]["snap_force_n"],
    }
    for identity, name, template in templates:
        template = [
            (
                body,
                dims,
                layer,
                (cell[0] + int(shift[0]), cell[1] + int(shift[1])),
                along,
                supports,
            )
            for body, dims, layer, cell, along, supports in template
        ]
        targets = []
        for index, (body, dims, layer, cell, along, supports) in enumerate(template):
            position, quaternion, extent = grid_pose(
                (np.asarray(plate_position), plate_rotation),
                plate_asset,
                dims[0],
                dims[1],
                layer=layer,
                cell=cell,
                along=along,
            )
            targets.append(
                {
                    "body": body,
                    "asset_id": asset_ids[body],
                    "position": position,
                    "quaternion": quaternion,
                    "layer": layer,
                    "cells": [list(c) for c in footprint_cells(cell, extent)],
                    "supports": supports,
                    "along": along,
                    "grip_faces": _grip_faces(template, index),
                }
            )
            if (
                not all(0 <= c < plate_studs for cc in targets[-1]["cells"] for c in cc)
                and layer == 0
            ):
                raise ValueError("P3 template leaves the baseplate")
        raw = {t["body"]: max_layer + 1 - t["layer"] for t in targets}
        checkpoints = [
            Checkpoint(
                f"snap_{t['body']}",
                raw[t["body"]] / sum(raw.values()),
                "brick_snapped",
                {"target": i},
                stage=f"layer_{t['layer']}",
                requires=[f"snap_{s}" for s in t["supports"]],
            )
            for i, t in enumerate(targets)
        ]
        plate_reference = {
            "body": "baseplate",
            "asset_id": plate_asset["id"],
            "position": plate_position,
            "quaternion": [0, 0, 0, 1],
        }
        scene.goals.append(
            {
                "id": identity,
                "instruction": layout["instruction"].format(
                    **prompt,
                    structure=layout["reference_card"]["labels_en"][identity],
                ),
                "targets": targets,
                "reference_objects": [plate_reference, *targets],
                "build_order": [t["body"] for t in targets],
                "checkpoints": [
                    {
                        **asdict(c),
                        "label": f"Layer {targets[c.args['target']]['layer'] + 1} · "
                        + COLOR_LABELS[body_colors[targets[c.args["target"]]["body"]]]
                        + " brick snapped",
                        "description": "The brick is pressed onto the studs shown in "
                        "the reference picture and stays snapped after release.",
                    }
                    for c in checkpoints
                ],
                "quality": {"metric": "snap_alignment"},
                "success_conditions": [{"predicate": "assembly_complete", "args": {}}],
                "views": [
                    {
                        **reference_view(
                            target=[*PLATE_CENTER, view["target_z_m"]],
                            eye=view["eye_m"],
                        ),
                        "orthographic_width": layout["reference_view_width_m"],
                    }
                ],
                "name": name,
            }
        )
    scene.metadata.update(
        task_revision="P3-v0.1.0",
        brick_system=system,
        baseplate_studs=plate_studs,
        structure_shift=[int(v) for v in shift],
        preview_focus=[*PLATE_CENTER, 0.03],
        preview_distance=0.9,
        snap_model="BrickSim port (simphysica.runtime.snap_fit)",
    )
    from sim_exam.tasks.p3.appearance import apply_appearance

    apply_appearance(scene)
    return scene


def finalize_scene(scene):
    from sim_exam.tasks.p3.reference_card import add_reference_card

    layout = config.level_layout(CONFIG, scene.level)
    return add_reference_card(scene, layout["reference_card"])


TASK = config.definition(
    CONFIG,
    # The clutch preload makes a fully overlapped 2x4 (24 friction points,
    # mu 0.2) hold F_hold.
    derive=lambda level, params: {
        "clutch_preload_n": params["hold_force_n"] / (24 * 0.2)
    },
    build=build,
    finalize_scene=finalize_scene,
    mechanisms=lambda scene: [SnapFit(scene)],
    predicates={"brick_snapped": snapped, "assembly_complete": complete},
    metrics={"snap_alignment": quality},
)
