"""V3 M2: visually identical opaque cups, scripted shuffle, first-lift scoring."""

from dataclasses import replace

import numpy as np

from sim_exam.core.scene import Scene, add_body, primitive_asset
from sim_exam.core.station import TABLE_TOP_Z as Z
from sim_exam.core.station import add_station
from sim_exam.tasks import config
from sim_exam.tasks.common.randomization import record, stream
from sim_exam.tasks.d2.common import bowl, compound, cp, goals, ring, target
from sim_exam.tasks.m2.appearance import apply_appearance

CONFIG = config.load(__file__)
BOWL_RADIUS = 0.07
BOWL_HEIGHT = 0.049
# Cup origin height above the tabletop at rest, and the height at which the
# first lift after the shuffle is recorded (mechanism.py).
CUP_REST_Z_M = 0.041
FIRST_LIFT_Z_M = 0.061
# in_bowl needs the released ball still for this long.
BALL_SETTLE_S = 1.0
# Planner attempts per swap, the first with the drawn pairs (shuffle_plan).
SWAP_ATTEMPTS = 8


def build(level_config, seed, split, rng):
    level_config["control"]["interpolation"] = "linear"
    level = level_config["level"]
    layout = config.level_layout(CONFIG, level)
    scene = Scene("M2", level, seed, split, level_config["name"], level_config)
    add_station(scene)
    scene.metadata["offline_project"]["renderer"]["rtxMaxBounces"] = layout[
        "render_max_bounces"
    ]
    positions = layout["slots_xy_m"]
    count = len(positions)
    bowl_xy = layout["bowl_xy_m"]
    if "slot_jitter_m" in layout:
        from sim_exam.tasks.m2.shuffle_paths import SETTINGS

        positions_rng = stream(seed, "M2", level, "positions")
        nominal = np.asarray(positions)
        for _ in range(layout["position_attempts"]):
            positions = nominal + positions_rng.uniform(
                -layout["slot_jitter_m"], layout["slot_jitter_m"], nominal.shape
            )
            bowl_xy = np.asarray(layout["bowl_xy_m"]) + positions_rng.uniform(
                -layout["bowl_jitter_m"], layout["bowl_jitter_m"], 2
            )
            cup_gaps = [
                np.linalg.norm(a - b)
                for i, a in enumerate(positions)
                for b in positions[i + 1 :]
            ]
            if min(cup_gaps) >= SETTINGS["cup_clearance_m"] and np.all(
                np.linalg.norm(positions - bowl_xy, axis=1)
                >= SETTINGS["bowl_clearance_m"]
            ):
                break
        else:
            raise ValueError("No separated M2 cup and bowl layout")
        positions, bowl_xy = positions.tolist(), bowl_xy.tolist()
        record(scene, initial_positions=positions, bowl_xy_m=bowl_xy)
    parts = [
        *ring(0.033, 0.08, 0.004),
        dict(shape="cylinder", size=[0.07, 0.07, 0.004], position=[0, 0, 0.038]),
        dict(shape="cylinder", size=[0.045, 0.045, 0.012], position=[0, 0, 0.046]),
    ]
    cup = compound(
        "e4_identical_cup",
        [0.07, 0.07, 0.092],
        "#d5d6d2",
        parts,
        0.09,
        grasp_axes=[0, 1],
        grasp_offset_m=[0, 0, 0.046],
        grasp_from_top_m=0.006,
        grasp_tilts_deg=[0, 20, 35],
    )
    cup["color"] = "#eee7d9"
    cup["grasp_sites"] = [
        {
            "name": "paper_bottom_rim",
            "position": [0, 0, 0.049],
            "closing_axis": axis,
            "width_m": 0.0475,
            "tilts_deg": [35, 50],
        }
        for axis in ([0, 1, 0], [1, 0, 0])
    ]
    cup["symmetry_axis"] = [0, 0, 1]
    cup["friction"] = 0.9
    cup["grasp_preload_n"] = 2.0
    cup["grasp_opening_step_m"] = 0.00005
    cup["grasp_low_force_samples"] = 3
    cup["contact_dimension"] = 6
    cup["grasp_clearance_check_m"] = 0.04
    cup["torsional_friction"] = 0.003
    cup["visual"] = [
        {
            "shape": "annulus",
            "inner_radius": 0.031,
            "outer_radius": 0.035,
            "height": 0.08,
            "segments": 96,
        },
        {"shape": "cylinder", "size": [0.07, 0.07, 0.004], "position": [0, 0, 0.038]},
        {"shape": "cylinder", "size": [0.045, 0.045, 0.012], "position": [0, 0, 0.046]},
    ]
    cup["pbr"] = {
        "roughness": 0.25,
        "texture_scale_m": 0.05,
        "metallic": 0.0,
        "tint_with_asset_color": True,
    }
    apply_appearance(cup, "paper_cup", [0.07, 0.07, 0.092], position=[0, 0, 0.006])
    for i, xy in enumerate(positions):
        add_body(
            scene,
            f"cup_{i}",
            cup,
            [*xy, Z + CUP_REST_Z_M],
            kinematic=True,
            tags=["required"],
        )
    hidden = int(stream(seed, "M2", level, "hidden").integers(count))
    rng = stream(seed, "M2", level, "exchange")
    xy = positions[hidden]
    add_body(
        scene,
        "ball",
        primitive_asset(
            "e4_ball",
            [0.025] * 3,
            "#ce4c54",
            shape="sphere",
            mass=0.012,
            particle_radius=0.0125,
            orientation_symmetries="SO(3)",
            contact_dimension=6,
            rolling_friction=0.002,
            torsional_friction=0.002,
        ),
        [*xy, Z + 0.013],
        kinematic=True,
        tags=["required"],
    )
    add_body(
        scene,
        "bowl",
        bowl(
            "e4_receiving_bowl", radius=BOWL_RADIUS, height=BOWL_HEIGHT, color="#6c96b6"
        ),
        [*bowl_xy, Z + BOWL_HEIGHT / 2],
        static=True,
    )
    apply_appearance(scene.assets["e4_ball"], "red_ball", [0.025] * 3)
    apply_appearance(
        scene.assets["e4_receiving_bowl"],
        "glass_bowl",
        [2 * BOWL_RADIUS, 2 * BOWL_RADIUS, BOWL_HEIGHT],
    )
    swaps = [
        draw_pairs(rng, count, 2 if layout.get("simultaneous_pairs") and i % 2 else 1)
        for i in range(layout["swaps"])
    ]
    scene.metadata.update(
        hidden_cup=hidden,
        initial_slots=positions,
        swaps=swaps,
        speed_m_s=layout["speed_mps"],
        shuffle_intervals_s=[
            float(rng.uniform(*layout["swap_pause_s"])) for _ in swaps
        ],
        random_baseline=1 / count,
        external_script_permission="cups and hidden ball during reveal/shuffle only",
        path_seeds=stream(seed, "M2", level, "paths")
        .integers(0, 2**31, len(swaps))
        .tolist(),
    )
    goals(
        scene,
        "hidden_ball_to_bowl",
        [
            target(scene, f"cup_{hidden}", [*positions[hidden], Z + 0.16]),
            target(scene, "ball", [*bowl_xy, Z + 0.014]),
        ],
        layout["instruction"].format(
            cups=count,
            lift_cm=round((FIRST_LIFT_Z_M - CUP_REST_Z_M) * 100, 6),
            centre_mm=round(level_config["tolerance"]["position_m"] * 1000, 6),
            settle_s=BALL_SETTLE_S,
            budget_s=layout["timeout_after_shuffle_s"],
        ),
        [
            cp("first_lift_correct", 0.5, "first_lift_correct"),
            # Fetching the ball pays only after the right first guess, so
            # lifting cup after cup earns nothing (see README).
            replace(
                cp("ball_grasped", 0.2, "held", body="ball"),
                requires=["first_lift_correct"],
            ),
            replace(
                cp("ball_in_bowl", 0.3, "ball_in_bowl"),
                requires=["first_lift_correct"],
            ),
        ],
        metric="ball_placement_quality",
    )
    scene.metadata["appearance"] = {"e4_identical_cup": cup["pbr"]}
    stages, finish, final = shuffle_plan(scene)
    scene.metadata["swaps"] = [stage[4] for stage in stages]
    record(
        scene,
        hidden_cup=hidden,
        stages=[
            {
                "start": start,
                "end": end,
                "before": before.tolist(),
                "after": after.tolist(),
                "pairs": pairs,
                "points": route[0].tolist(),
                "times": route[1].tolist(),
            }
            for start, end, before, after, pairs, route in stages
        ],
        shuffle_end=finish,
        final_slots=final.tolist(),
    )
    scene.mechanisms.append(
        {
            "id": "cup_shuffle",
            "kind": "scripted_cup_shuffle",
            "initial_slots": positions,
            **scene.config["randomization"],
        }
    )
    scene.config["limits"]["timeout_s"] = finish + layout["timeout_after_shuffle_s"]
    if "side_choices" in layout:
        side = str(
            stream(seed, "M2", level, "bowl_side").choice(layout["side_choices"])
        )
        record(scene, bowl_side=side)
        if side == "right":
            # Reflect the already clearance-checked planar exchange together
            # with its bowl obstacle. These circular props have no handedness.
            def reflect(points):
                values = np.asarray(points, dtype=float).copy()
                values[..., 1] *= -1
                return values.tolist()

            for prop in scene.bodies:
                if prop["id"] in {"ball", "bowl"} or prop["id"].startswith("cup_"):
                    prop["position"] = reflect(prop["position"])
            for goal in scene.goals:
                for target_ in goal["targets"]:
                    target_["position"] = reflect(target_["position"])
            scene.metadata["initial_slots"] = reflect(scene.metadata["initial_slots"])
            for settings in (scene.config["randomization"], scene.mechanisms[-1]):
                for key in ("initial_positions", "bowl_xy_m"):
                    if key in settings:
                        settings[key] = reflect(settings[key])
                settings["final_slots"] = reflect(settings["final_slots"])
                settings["stages"] = [
                    {
                        **stage,
                        **{
                            key: reflect(stage[key])
                            for key in ("before", "after", "points")
                        },
                    }
                    for stage in settings["stages"]
                ]
            scene.mechanisms[-1]["initial_slots"] = reflect(
                scene.mechanisms[-1]["initial_slots"]
            )
    return scene


def first_lift(ev, state):
    report = state["mechanisms"].get("cup_shuffle", {})
    hidden = next(m for m in ev.scene.mechanisms if m["id"] == "cup_shuffle")[
        "hidden_cup"
    ]
    return report.get("first_lift") == hidden


def in_bowl(ev, state):
    from sim_exam.core.contacts import held_by

    p = np.array(state["bodies"]["ball"]["position"])
    receiving = next(b for b in ev.scene.bodies if b["id"] == "bowl")
    size = ev.scene.assets[receiving["asset_id"]]["size"]
    center = np.asarray(receiving["position"])
    ball_radius = ev.scene.assets["e4_ball"]["size"][0] / 2
    return bool(
        np.linalg.norm(p[:2] - center[:2]) < size[0] / 2 - 0.004 - ball_radius
        and center[2] - size[2] / 2 < p[2] < center[2] + size[2] / 2 - ball_radius
        and held_by("ball", state) is None
        and ev.stable(["ball"], BALL_SETTLE_S, state, released=True)
    )


def quality(ev, state):
    from sim_exam.core.reward import tolerance_kernel

    error = float(
        np.linalg.norm(
            np.subtract(
                state["bodies"]["ball"]["position"][:2],
                state["bodies"]["bowl"]["position"][:2],
            )
        )
    )
    return tolerance_kernel(error, ev.tolerance["position_m"]), {
        "ball_center_error_m": error,
        "random_baseline": ev.scene.metadata["random_baseline"],
    }


def mechanisms(scene):
    from .mechanism import Shuffle

    return [Shuffle(scene)]


TASK = config.definition(
    CONFIG,
    build=build,
    mechanisms=mechanisms,
    metrics={"ball_placement_quality": quality},
    predicates={"first_lift_correct": first_lift, "ball_in_bowl": in_bowl},
    # The shuffle is scripted; only the time after it is the robot's.
    time_budget=lambda scene: config.level_layout(CONFIG, scene.level)[
        "timeout_after_shuffle_s"
    ],
)


def draw_pairs(rng, count, number):
    """``number`` disjoint random cup pairs; the first keeps its drawn order."""
    pairs = [rng.choice(count, 2, replace=False).tolist()]
    for _ in range(number - 1):
        rest = [i for i in range(count) if all(i not in pair for pair in pairs)]
        pairs.append(sorted(rng.choice(rest, 2, replace=False).tolist()))
    return pairs


def shuffle_plan(scene):
    saved = next((m for m in scene.mechanisms if m["id"] == "cup_shuffle"), {})
    if "stages" in saved:
        return (
            [
                (
                    s["start"],
                    s["end"],
                    np.asarray(s["before"]),
                    np.asarray(s["after"]),
                    s["pairs"],
                    (np.asarray(s["points"]), np.asarray(s["times"])),
                )
                for s in saved["stages"]
            ],
            saved["shuffle_end"],
            np.asarray(saved["final_slots"]),
        )
    from .shuffle_paths import safe_exchange

    slots = np.array(scene.metadata["initial_slots"])
    bowl_xy = tuple(next(b["position"][:2] for b in scene.bodies if b["id"] == "bowl"))
    count = len(slots)
    stages = []
    clock = 2.0
    retry = stream(scene.seed, "M2", scene.level, "exchange_retry")
    for index, (pairs, pause) in enumerate(
        zip(scene.metadata["swaps"], scene.metadata["shuffle_intervals_s"])
    ):
        seed = scene.metadata["path_seeds"][index]
        for _ in range(SWAP_ATTEMPTS):
            try:
                waypoints, distances = safe_exchange(
                    tuple(map(tuple, slots)), tuple(map(tuple, pairs)), seed, bowl_xy
                )
                break
            except ValueError:
                # A few simultaneous exchanges on the hexagon have no path the
                # planner finds. Redraw as many pairs and a path seed from a
                # separate stream, so plans that never fail stay unchanged.
                pairs, seed = (
                    draw_pairs(retry, count, len(pairs)),
                    int(retry.integers(0, 2**31)),
                )
        else:
            raise ValueError("No collision-free M2 exchange path found")
        end = slots.copy()
        for a, b in pairs:
            end[a], end[b] = slots[b].copy(), slots[a].copy()
        times = distances / scene.metadata["speed_m_s"]
        duration = float(times[-1])
        route = (waypoints, times)
        stages.append((clock, clock + duration, slots.copy(), end.copy(), pairs, route))
        clock += duration + pause
        slots = end
    return stages, clock, slots
