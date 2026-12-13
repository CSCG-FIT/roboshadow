"""V3 S2: copybook scenes and a measured-pose pressure brush (no soft hair)."""

import copy
import json
from dataclasses import asdict

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.scene import (
    Checkpoint,
    Scene,
    add_body,
    primitive_asset,
)
from sim_exam.core.station import TABLE_TOP_Z, add_station, reference_view
from sim_exam.paths import asset_root
from sim_exam.tasks import config
from sim_exam.tasks.common.drawings import card as printed_card
from sim_exam.tasks.common.randomization import record, stream
from sim_exam.tasks.s2.glyphs import paper_recipe, stroke_order_recipe
from sim_exam.tasks.s2.objects import (
    MAX_TILT_DEG,
    brush_asset,
    holder_asset,
    paper_surface_z,
    rack_asset,
)

CONFIG = config.load(__file__)
# A returned brush must stay released and still this long (L3).
RETURN_SETTLE_S = 1.0


def characters(text, side, centers):
    result = []
    for char, center in zip(text, centers):
        center = list(center)
        data = json.loads(
            (asset_root() / f"tasks/c1/handwriting/{ord(char):04x}.json").read_text()
        )
        # Keep font proportions in a fixed metric frame, x points up the page.
        strokes = [
            [
                [
                    center[0] + (p[1] - 450) / 1024 * side * 0.8,
                    center[1] - (p[0] - 512) / 1024 * side * 0.8,
                ]
                for p in line
            ]
            for line in data["medians"]
        ]
        result.append(
            {
                "char": char,
                "center": center,
                "side_m": side,
                "strokes": strokes,
                "source": f"tasks/c1/handwriting/{ord(char):04x}.json",
            }
        )
    return result


def brush_mechanisms(scene):
    from sim_exam.tasks.s2.brush import Brush

    return [Brush(scene)]


def stroke_ok(ev, state, index):
    brush = state.get("mechanisms", {}).get("brush", {})
    values = brush.get("stroke_coverage", [])
    excess = brush.get("stroke_excess", [])
    return (
        index < len(values)
        and values[index] >= 0.8
        and index < len(excess)
        and excess[index] <= 0.2
        and not brush.get("contact", True)
        and brush.get("tip_clear_of_paper", False)
        and brush.get("ink_quiet_s", 0) >= 0.5
    )


def in_box(ev, state, index):
    values = state.get("mechanisms", {}).get("brush", {}).get("char_in_box", [])
    return index < len(values) and values[index] >= 0.95


def order_ok(ev, state, index):
    values = state.get("mechanisms", {}).get("brush", {}).get("stroke_order_tau", [])
    return index < len(values) and values[index] >= 0.8


def quality(ev, state):
    data = state.get("mechanisms", {}).get("brush", {})
    values = data.get("char_quality", [])
    return float(np.mean(values)) if values else 0.0, data


def brush_returned(ev, state):
    """A written brush rests handle-down inside the holder, released for 1 s."""
    from sim_exam.core.contacts import robot_contact_bodies

    feedback = state.get("mechanisms", {}).get("brush", {})
    total = sum(len(c["strokes"]) for c in ev.goal["characters"])
    coverage = feedback.get("stroke_coverage", [])
    if len(coverage) != total or any(value < 0.8 for value in coverage):
        return False
    if "brush" in robot_contact_bodies(state):
        return False
    brush, holder = state["bodies"]["brush"], state["bodies"]["brush_holder"]
    rotation = Rotation.from_quat(brush["quaternion"])
    holder_rotation = Rotation.from_quat(holder["quaternion"])
    axis = holder_rotation.inv().apply(rotation.apply([0, 0, 1]))
    tail = holder_rotation.inv().apply(
        np.asarray(brush["position"]) + rotation.apply([0, 0, 0.1]) - holder["position"]
    )
    # A thin handle naturally leans against the wide wooden mouth after
    # release. Check containment at both ends of the cavity, not exact upright.
    if axis[2] > -0.75 or abs(tail[2] + 0.025) > 0.004:
        return False
    mouth = tail + axis * ((0.030 - tail[2]) / axis[2])
    if max(np.linalg.norm(tail[:2]), np.linalg.norm(mouth[:2])) > 0.020:
        return False
    supported = any(
        {c["a"], c["b"]} == {"brush", "brush_holder"}
        and np.linalg.norm(c.get("force", [0] * 6)[:3]) > 1e-5
        for c in state.get("contacts", [])
    )
    return supported and ev.stable(["brush"], RETURN_SETTLE_S, state, released=True)


def decorate_paper(paper, chars, tracing, *, stroke_color="#b7b1a6"):
    paper["visual"] = paper["visual"][:1]
    paper["texture"] = {
        "image": paper_recipe(chars, paper["size"], tracing, stroke_color)
    }
    return paper


def finalize_scene(scene):
    decorate_paper(
        scene.assets["rice_paper"], scene.goal["characters"], scene.level < 3
    )
    for index, goal in enumerate(scene.goals):
        identity = f"copybook_reference_{index}"
        asset = primitive_asset(identity, [0.24, 0.26, 0.002], "#efe8d4")
        scene.assets[identity] = decorate_paper(
            asset,
            goal["characters"],
            True,
            stroke_color="#28231f" if scene.level == 3 else "#b7b1a6",
        )
        goal["reference_objects"] = [
            {
                "body": "paper",
                "asset_id": identity,
                "position": [0.3, 0, TABLE_TOP_Z + 0.001],
                "quaternion": [0, 0, 0, 1],
            }
        ]
        if scene.level == 2:
            goal["views"][0]["target_indices"] = [0]
            total = sum(len(char["strokes"]) for char in goal["characters"])
            for step in range(1, total + 1):
                partial = copy.deepcopy(goal["characters"])
                remaining = step
                for char in partial:
                    n = min(max(remaining, 0), len(char["strokes"]))
                    char["strokes"] = char["strokes"][:n]
                    char["stroke_colors"] = ["#aaa299"] * n
                    if 0 < remaining <= n:
                        char["stroke_colors"][-1] = "#263d70"
                    remaining -= n
                identity = f"copybook_{index}_stroke_{step}"
                card = primitive_asset(identity, [0.24, 0.26, 0.002], "#efe8d4")
                scene.assets[identity] = decorate_paper(card, partial, True)
                goal["reference_objects"].append(
                    {
                        "body": "paper",
                        "asset_id": identity,
                        "position": [0.3, 0, TABLE_TOP_Z + 0.001],
                        "quaternion": [0, 0, 0, 1],
                    }
                )
                goal["views"].append(
                    {
                        **reference_view(),
                        "id": f"stroke-{step}",
                        "diagram": True,
                        "target_indices": [step],
                    }
                )
    layout = config.level_layout(CONFIG, scene.level)
    if scene.level == 2:
        # The stroke order, printed on the table for the selected text only:
        # the ordinary cameras show it, the paper's grey tracing does not.
        spec = layout["stroke_card"]
        printed_card(
            scene,
            "stroke_order_card",
            stroke_order_recipe(
                scene.goal["characters"], spec["size_m"], spec["labels"]
            ),
            spec["size_m"],
            spec["xy_m"],
            np.deg2rad(spec["yaw_deg"]),
        )
        scene.metadata["stroke_card_body"] = "stroke_order_card"
    if scene.level == 3:
        # A real tabletop reference, visible to the policy's ordinary cameras.
        # Only the selected copybook is printed; the writing sheet stays blank.
        add_body(
            scene,
            "copybook",
            scene.assets[f"copybook_reference_{scene.selected_goal}"],
            [*layout["copybook_xy_m"], TABLE_TOP_Z + 0.001],
            static=True,
            tags=("goal_card",),
        )
        scene.metadata["copybook_body"] = "copybook"
    return scene


def build(level_config, seed, split, rng):
    scene = Scene(
        "S2", level_config["level"], seed, split, level_config["name"], level_config
    )
    add_station(scene)
    layout = config.level_layout(CONFIG, scene.level)
    level = scene.level
    side = level_config["params"]["box_side_m"]
    goals_rng = stream(seed, "S2", level, "goals")
    position_rng = stream(seed, "S2", level, "layout")
    pool = layout[f"texts_{split}"] if level == 3 else layout["texts"]
    counts = json.loads(
        (asset_root() / "tasks/c1/handwriting/manifest.json").read_text()
    )["characters"]
    if level == 2:
        pool = [a + b for a in pool for b in pool if a != b]
    low, high = layout["stroke_budget"]
    pool = [
        text for text in pool if low <= sum(counts[c]["strokes"] for c in text) <= high
    ]
    if len(pool) < 2:
        raise ValueError(
            "Writing pool needs two distinct texts within the stroke budget"
        )
    texts = [pool[int(i)] for i in goals_rng.choice(len(pool), 2, replace=False)]
    shift = position_rng.uniform(
        -layout["center_jitter_m"], layout["center_jitter_m"], 2
    )
    centers = (np.asarray(layout["char_centers_m"]) + shift).tolist()
    record(scene, texts=texts, char_centers_m=centers)
    paper = primitive_asset("rice_paper", [0.24, 0.26, 0.002], "#efe8d4")
    add_body(scene, "paper", paper, [0.3, 0, TABLE_TOP_Z + 0.001], static=True)
    storage = layout["brush_storage_xy_m"]
    if level == 1:
        add_body(
            scene,
            "brush_rack",
            rack_asset(),
            [*storage, TABLE_TOP_Z],
            quaternion=Rotation.from_euler("z", -90, degrees=True).as_quat().tolist(),
            static=True,
        )
        brush_position = [*storage, TABLE_TOP_Z + 0.120]
        brush_rotation = Rotation.from_euler("x", 90, degrees=True).as_quat().tolist()
    else:
        add_body(
            scene,
            "brush_holder",
            holder_asset(),
            [*storage, TABLE_TOP_Z + 0.030],
            static=True,
        )
        brush_position = [*storage, TABLE_TOP_Z + 0.1055]
        brush_rotation = [1, 0, 0, 0]
    # Handle down in the open holder; the hair points upwards. The physical
    # tail rests on the 5mm floor and is withdrawn before turning the brush.
    add_body(
        scene,
        "brush",
        brush_asset(split),
        brush_position,
        quaternion=brush_rotation,
        tags=("tool",),
    )
    for variant, text in enumerate(texts):
        chars = characters(text, side, centers)
        cps, stroke_index = [], 0
        for i, char in enumerate(chars):
            order_weight = 0.3 if level >= 2 else 0
            # The box and the order rate a written character: both require
            # all of its strokes, so stray ink or a scribble with the right
            # stroke count earns nothing (listed after the strokes, so the
            # same terminal pass can grant them).
            strokes = [
                f"stroke_{stroke_index + k}" for k in range(len(char["strokes"]))
            ]
            for _ in char["strokes"]:
                cps.append(
                    Checkpoint(
                        f"stroke_{stroke_index}",
                        (0.9 - order_weight) / len(chars) / len(char["strokes"]),
                        "brush_stroke",
                        {"index": stroke_index},
                        terminal_only=True,
                    )
                )
                stroke_index += 1
            cps.append(
                Checkpoint(
                    f"box_{i}",
                    0.1 / len(chars),
                    "brush_in_box",
                    {"index": i},
                    requires=strokes,
                    terminal_only=True,
                )
            )
            if order_weight:
                cps.append(
                    Checkpoint(
                        f"order_{i}",
                        order_weight / len(chars),
                        "brush_order",
                        {"index": i},
                        requires=strokes,
                        terminal_only=True,
                    )
                )
        if level == 3:
            cps = [Checkpoint(**{**asdict(c), "weight": c.weight * 0.9}) for c in cps]
            cps.append(
                Checkpoint(
                    "brush_returned", 0.1, "brush_returned", {}, terminal_only=True
                )
            )
        scene.goals.append(
            {
                "id": f"copybook_{variant}",
                "instruction": layout["instruction"].format(
                    text=text,
                    max_tilt_deg=MAX_TILT_DEG,
                    depth_mm=level_config["params"]["writing_depth_m"] * 1000,
                    settle_s=RETURN_SETTLE_S,
                ),
                "targets": [],
                "characters": chars,
                "reference_objects": [],
                "checkpoints": [asdict(c) for c in cps],
                "quality": {"metric": "brush_quality"},
                "success_conditions": [{"predicate": "brush_returned"}]
                if level == 3
                else [],
                "views": [{**reference_view(), "diagram": True}],
            }
        )
    scene.metadata.update(
        paper_z=paper_surface_z(scene),
        brush_model="simphysica.runtime.BrushSimulation; GPU reduced bristle bundles, friction memory and constant full ink",
        ink_supply="constant_full; depletion disabled",
        brush_storage="horizontal_wood_rack"
        if level == 1
        else "handle_down_wood_holder",
        return_required=level == 3,
        glyph_provenance={
            "manifest": "tasks/c1/handwriting/manifest.json",
            "license": "Arphic Public License",
            "derivation": "fixed upstream stroke medians converted to metres",
        },
    )
    return scene


TASK = config.definition(
    CONFIG,
    build=build,
    mechanisms=brush_mechanisms,
    predicates={
        "brush_stroke": stroke_ok,
        "brush_in_box": in_box,
        "brush_order": order_ok,
        "brush_returned": brush_returned,
    },
    metrics={"brush_quality": quality},
    finalize_scene=finalize_scene,
)
