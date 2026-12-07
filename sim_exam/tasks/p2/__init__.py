"""P2: geometric shape insertion with independent finite cavities."""

from dataclasses import asdict

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.scene import Checkpoint, Scene, add_body
from sim_exam.core.station import TABLE_TOP_Z, add_station, reference_view
from sim_exam.tasks import config
from sim_exam.tasks.common.randomization import distinct_orders, record, stream
from sim_exam.tasks.p2.objects import COLORS, SHAPE_LABELS, SHAPES, add_sorter, block
from sim_exam.tasks.p2.scoring import (
    SorterContacts,
    complete,
    inserted,
    oversized_left,
    quality,
)

CONFIG = config.load(__file__)


def build(level_config, seed, split, rng):
    level = level_config["level"]
    layout = config.level_layout(CONFIG, level)
    width = layout["block_width_m"]
    gap = layout["hole_gap_m"]
    chamfer = layout["hole_chamfer_m"]
    shapes = SHAPES[: layout["shape_count"]]
    scene = Scene("P2", level, seed, split, level_config["name"], level_config)
    add_station(scene)
    scene.regions = add_sorter(scene, shapes, width, gap, chamfer, layout["sorter_x_m"])
    jitter = layout["staging_jitter_m"]
    lift = layout["staging_lift_m"]
    yaw_jitter = float(np.deg2rad(layout["staging_yaw_jitter_deg"]))
    rng = stream(seed, "P2", level, "layout")
    orientation_rng = stream(seed, "P2", level, "orientation")
    slots = rng.permutation(layout["staging_xy_m"][: len(shapes)]).tolist()
    orders = distinct_orders(stream(seed, "P2", level, "goals"), list(shapes))
    record(scene, staging_slots=slots, insertion_orders=orders)
    targets = []
    for shape, color, (x, y) in zip(shapes, COLORS, slots):
        asset = block(
            shape,
            width,
            width,
            color,
            split,
            grasp_tilts_deg=layout["grasp_tilts_deg"][shape],
            grasp_preload_n=layout["grasp_preload_n"][shape],
        )
        yaw = orientation_rng.uniform(-yaw_jitter, yaw_jitter) if yaw_jitter else 0
        add_body(
            scene,
            f"block_{shape}",
            asset,
            [
                x + rng.uniform(-jitter, jitter),
                y + rng.uniform(-jitter, jitter),
                TABLE_TOP_Z + width / 2 + lift,
            ],
            quaternion=Rotation.from_euler("z", yaw).as_quat().tolist(),
            tags=["sorter_piece", "required"],
        )
        region = scene.regions[shape]
        targets.append(
            {
                "body": f"block_{shape}",
                "asset_id": asset["id"],
                "position": [*region["center"][:2], region["floor_z"] + width / 2],
                "quaternion": [0, 0, 0, 1],
                "cavity": shape,
            }
        )
    for piece in layout.get("oversized", []):
        shape = piece["shape"]
        asset = block(
            shape,
            width * layout["oversized_scale"],
            width,
            COLORS[SHAPES.index(shape)],
            split,
            True,
            grasp_tilts_deg=layout["grasp_tilts_deg"][shape],
            grasp_preload_n=layout["grasp_preload_n"][shape],
        )
        yaw = orientation_rng.uniform(-yaw_jitter, yaw_jitter) if yaw_jitter else 0
        distractor = add_body(
            scene,
            f"oversized_{shape}",
            asset,
            [*piece["xy_m"], TABLE_TOP_Z + width / 2 + lift],
            quaternion=Rotation.from_euler("z", yaw).as_quat().tolist(),
            tags=["sorter_piece", "oversized"],
        )
        # Prevent the locations from revealing which instance to skip. The
        # twin's slot is drawn with the others, so this does not keep the two
        # on the same side of the table.
        if rng.integers(2):
            required = next(b for b in scene.bodies if b["id"] == f"block_{shape}")
            required_xy = required["position"][:2]
            required["position"][:2] = distractor["position"][:2]
            distractor["position"][:2] = required_xy
    for variant, order in enumerate(orders):
        checkpoints = []
        for i, shape in enumerate(order):
            previous = [f"insert_{order[i - 1]}"] if i else []
            # A grasp counts only for the block that is next in the order.
            checkpoints.append(
                Checkpoint(
                    f"grasp_{shape}",
                    0.4 / len(shapes),
                    "held",
                    {"body": f"block_{shape}"},
                    requires=previous,
                    stage="grasp",
                )
            )
            requires = [f"grasp_{shape}", *previous]
            checkpoints.append(
                Checkpoint(
                    f"insert_{shape}",
                    (0.5 if level == 3 else 0.6) / len(shapes),
                    "in_cavity",
                    {"body": f"block_{shape}", "shape": shape},
                    requires=requires,
                    strict_order=True,
                    stage="insert",
                )
            )
        if level == 3:
            checkpoints.append(
                # Leaving the look-alikes alone counts only after a block is in.
                Checkpoint(
                    "skip_oversized",
                    0.1,
                    "oversized_left",
                    {},
                    requires=[f"insert_{order[0]}"],
                    terminal_only=True,
                )
            )
        fixture = [
            {
                "body": b["id"],
                **{k: b[k] for k in ["asset_id", "position", "quaternion"]},
            }
            for b in scene.bodies
            if "sorter" in b["tags"]
        ]
        scene.goals.append(
            {
                "id": f"sequence_{variant}",
                "instruction": layout["instruction"].format(
                    order=", then ".join(
                        f"{COLORS[SHAPES.index(shape)]} {layout['shape_names'][shape]}"
                        for shape in order
                    ),
                    count=len(shapes),
                    oversized_count=len(layout.get("oversized", [])),
                    oversized_percent=100 * (layout.get("oversized_scale", 1) - 1),
                    force_n=level_config["params"]["force_ref"],
                ),
                "targets": targets,
                "reference_objects": fixture + targets,
                "insertion_order": order,
                "checkpoints": [
                    {
                        **asdict(c),
                        "label": (
                            "Leave the oversized distractors"
                            if c.id == "skip_oversized"
                            else (
                                "Grasp the {}"
                                if c.id.startswith("grasp_")
                                else "Insert the {} into its hole"
                            ).format(SHAPE_LABELS[c.id.split("_", 1)[1]])
                        ),
                        "description": (
                            "Once at least one block is in, the oversized "
                            "distractors rest on the table and were never tried "
                            "in the sorter."
                            if c.id == "skip_oversized"
                            else "The block that is next in the order is held firmly."
                            if c.id.startswith("grasp_")
                            else "In order, the block drops into its compartment "
                            "and rests there after release."
                        ),
                    }
                    for c in checkpoints
                ],
                "quality": {
                    "metric": "insertion_force",
                    "irreversible": "peak_force_quality",
                },
                "requires_insertion_order": True,
                "success_conditions": [{"predicate": "sorter_complete", "args": {}}],
                "views": [
                    reference_view(
                        target=layout["reference_view"]["target_m"],
                        eye=layout["reference_view"]["eye_m"],
                    )
                ],
                "name": layout["goal_name"].format(number=variant + 1),
            }
        )
    scene.metadata.update(
        task_revision="P2-v0.3.4",
        width_m=width,
        gap_m=gap,
        chamfer_m=chamfer,
        preview_focus=[0.26, 0, 0.04],
        preview_distance=1.1,
    )
    from sim_exam.tasks.p2.appearance import apply_appearance

    apply_appearance(scene)
    return scene


def finalize_scene(scene):
    from sim_exam.tasks.p2.cards import add_cards

    add_cards(scene, config.level_layout(CONFIG, scene.level)["goal_card"])
    return scene


TASK = config.definition(
    CONFIG,
    build=build,
    finalize_scene=finalize_scene,
    mechanisms=lambda scene: [SorterContacts(scene)],
    predicates={
        "in_cavity": inserted,
        "oversized_left": oversized_left,
        "sorter_complete": complete,
    },
    metrics={"insertion_force": quality},
    # Q rates the insertions achieved, by peak forces that only grow.
    quality_settled={"insertion_force": lambda ev, state: True},
)
