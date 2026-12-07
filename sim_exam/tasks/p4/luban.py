"""P4 L3: six-piece burr (Luban lock) in a cradle, disassembled piece by piece."""

import numpy as np

from sim_exam.core.scene import add_body
from sim_exam.tasks.p4 import burr, common
from sim_exam.tasks.p4.common import Z

BASE_SIZE = (0.20, 0.20, 0.015)
COLORS = {
    "KX": "red",
    "LX": "orange",
    "V1": "yellow",
    "V2": "green",
    "H1": "blue",
    "H2": "purple",
}
U = burr.UNIT_M


def grasp_sites(name, cells):
    """Grasp-site hints stored in a stick's asset."""
    axis = burr.STICKS[name][0]
    cells = np.array(sorted(cells))
    lo = cells.min(axis=0)
    hi = cells.max(axis=0) + 1
    center = (lo + hi) / 2 * U
    end_offset = (burr.HALF - 1.5) * U
    sites = []
    if axis == 0:  # top grasp across y at either end, or balanced once free
        for name_, offset in (
            ("near", -end_offset),
            ("far", end_offset),
            ("center", 0.0),
        ):
            sites.append(
                {
                    "name": name_,
                    "position": [offset, center[1], center[2] + U - 0.012],
                    "closing_axis": [0, 1, 0],
                    "width_m": 2 * U,
                    "opening_m": 0.050,
                    "tilts_deg": [0, 20, 35, 50],
                }
            )
    elif axis == 2:  # top grasp across x on the exposed upper end
        for name_, depth in (("top", 0.012), ("upper", 0.030)):
            sites.append(
                {
                    "name": name_,
                    "position": [center[0], center[1], burr.HALF * U - depth],
                    "closing_axis": [1, 0, 0],
                    "width_m": 2 * U,
                    "opening_m": 0.050,
                    "tilts_deg": [0, 20, 35, 50],
                }
            )
    else:  # top grasp across x on the end that protrudes beyond the sibling
        lo, hi = burr.span(name)
        end_y = (hi - 1.5) * U if burr.STAGGER[name] > 0 else (lo + 1.5) * U
        for name_, y in (
            (("left" if burr.STAGGER[name] > 0 else "right"), end_y),
            ("center", center[1]),
        ):
            sites.append(
                {
                    "name": name_,
                    "position": [center[0], y, center[2] + U - 0.012],
                    "closing_axis": [1, 0, 0],
                    "width_m": 2 * U,
                    "opening_m": 0.050,
                    "tilts_deg": [0, 20, 35, 50],
                }
            )
    return sites


def cradle_asset(split):
    parts = [
        {
            "shape": "box",
            "size": list(BASE_SIZE),
            "position": [0, 0, -burr.HALF * U - BASE_SIZE[2] / 2],
        }
    ]
    for center, size in burr.pad_boxes():
        parts.append(
            {
                "shape": "box",
                "size": (np.array(size) * U).tolist(),
                "position": (np.array(center) * U).tolist(),
            }
        )
    return common.puzzle_asset(
        "b4-l3-cradle",
        parts,
        [BASE_SIZE[0], BASE_SIZE[1], BASE_SIZE[2] + 2 * burr.HALF * U],
        "cream",
        split,
        mass=2.0,
        friction=0.4,
    )


def build(scene, rng, gap, split, layout):
    common.add_mats(scene)
    designs = burr.catalog()
    design = designs[int(rng.integers(len(designs)))]
    x, y = layout["cradle_xy_m"]
    jitter = layout["cradle_jitter_m"]
    center = [
        x + common.jitter(rng, jitter),
        y + common.jitter(rng, jitter),
        Z + BASE_SIZE[2] + burr.HALF * U,
    ]
    add_body(
        scene,
        "cradle",
        cradle_asset(split),
        center,
        static=True,
        tags=["puzzle_fixture"],
    )
    pieces = []
    for name in burr.ORDER:
        cells = design.pieces[name]
        parts = burr.piece_parts(cells, burr.STICKS[name][0], gap)
        cells_array = np.array(sorted(cells))
        extent = ((cells_array.max(axis=0) + 1 - cells_array.min(axis=0)) * U).tolist()
        asset = common.puzzle_asset(
            f"b4-l3-{name}-{split}-{gap:.4f}-{burr.canonical(cells)}",
            parts,
            extent,
            COLORS[name],
            split,
            # Grip-force hint: a 150 mm stick held at one end pivots in the
            # jaws at 4 N.
            grasp_preload_n=9.0,
            # Finished hardwood: a stick pulled by its top end pitches up into
            # the cells above it when its underside drags at wood-on-wood 0.8.
            friction=0.4,
            grasp_sites=grasp_sites(name, cells),
            grasp_ik_attempts=6,
            piece=name,
            cells=sorted(map(list, cells)),
        )
        add_body(
            scene,
            f"burr_{name}",
            asset,
            center,
            tags=["puzzle_piece", "required"],
        )
        pieces.append(f"burr_{name}")
    scene.regions["assembly"] = {
        "center": center,
        "half_size": [0.11, 0.11, burr.HALF * U + 0.02],
    }
    mats = ["rest_left", "rest_right"]

    def make_goal(variant, side):
        checkpoints = []
        key_body = f"burr_{design.sequence[0][0]}"
        for name, direction, pull, lift in design.sequence:
            body = f"burr_{name}"
            is_key = body == key_body
            # A piece counts only once it lies apart from all the others, so
            # carrying the whole assembly onto a mat removes nothing.
            checkpoints.append(
                common.checkpoint(
                    f"removed_{name}",
                    0.15 if is_key else 0.12,
                    "removed",
                    (
                        "Find and remove the key piece, the {}"
                        if is_key
                        else "Remove the {}"
                    ).format(burr.LABELS[name]),
                    "The stick is fully out of the burr, apart from the other "
                    "sticks, and rests still on a mat after release"
                    + ("." if is_key else ", with the key piece also apart."),
                    args=(
                        {"body": body, "regions": [f"rest_{side}"], "pieces": pieces}
                        if is_key
                        else {
                            "body": body,
                            "regions": mats,
                            "pieces": pieces,
                            "key": key_body,
                        }
                    ),
                    stage="disassemble",
                )
            )
        checkpoints.append(
            common.checkpoint(
                "all_placed",
                0.25,
                "all_removed",
                "All six sticks apart",
                "All six sticks lie apart from each other, still on the mats and "
                "untouched by the robots, for 2 s.",
                args={"bodies": pieces, "regions": mats},
                requires=[c["id"] for c in checkpoints],
                terminal_only=True,
            )
        )
        key = design.sequence[0][0]
        return {
            "instruction": layout["instruction"].format(mat=common.MAT_PROMPTS[side]),
            "name": layout["goal_name"].format(mat=common.MAT_LABELS[side]),
            "targets": common.region_targets(
                scene,
                f"burr_{key}",
                side,
                [
                    common.MAT_CENTERS[side][0],
                    common.MAT_CENTERS[side][1],
                    Z + common.MAT_SIZE[2] + U,
                ],
            ),
            "reference_objects": [],
            "checkpoints": checkpoints,
            "success_conditions": [
                {
                    "predicate": "all_removed",
                    "args": {"bodies": pieces, "regions": mats},
                }
            ],
            "demonstration": {
                "sequence": [list(s) for s in design.sequence],
                "note": "One demonstration of the removal order is allowed for L3 (spec P4).",
            },
        }

    view = layout["reference_view"]
    common.add_goals(scene, make_goal, view["target_m"], view["eye_m"])
    scene.metadata.update(
        puzzle="six_piece_burr",
        gap_m=gap,
        unit_m=U,
        stick_length_units=burr.LENGTH,
        design=design.to_dict(),
        assembly_center=center,
        preview_focus=[0.35, 0, 0.09],
        preview_distance=1.1,
    )
