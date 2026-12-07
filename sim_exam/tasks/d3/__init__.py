"""V3 D3: a freely dynamic, covered round labyrinth tray with a unique route."""

from dataclasses import asdict

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.scene import Scene, add_body, primitive_asset
from sim_exam.core.station import TABLE_TOP_Z as Z
from sim_exam.core.station import add_station
from sim_exam.paths import asset_root
from sim_exam.tasks import config
from sim_exam.tasks.common.randomization import record
from sim_exam.tasks.d2.common import cp, goals, target
from sim_exam.tasks.d3 import geometry, marker

CONFIG = config.load(__file__)
APPEARANCE_REVISION = "labyrinth-v1"
APPEARANCE_FOLDER = f"tasks/e2/{APPEARANCE_REVISION}"
FLOOR_COLOR = "#d3b283"
WALL_COLOR = "#66452b"
COVER_EDGE_COLOR = "#dfe7ec"
BALL_COLOR = "#b9c1c8"
# maze_time scores the exit time against reference_time_s times this factor;
# exits later than that have quality below 1 and cannot succeed.
TIME_TOLERANCE_FACTOR = 1.5


def layout(level, seed=0, split="test"):
    from sim_exam.tasks.d3.catalog import select

    return select(level, seed, split)[0]


def fallback_visual(parts):
    """Two-tone primitives when the baked wood GLB is absent (preview only)."""
    visual = []
    for part in parts:
        if part["shape"] == "cylinder" and part["position"][2] == geometry.COVER_Z:
            visual.append(
                dict(
                    shape="annulus",
                    inner_radius=geometry.RIM_INNER,
                    outer_radius=geometry.COVER_RADIUS,
                    height=geometry.COVER_THICKNESS,
                    position=part["position"],
                    color=COVER_EDGE_COLOR,
                )
            )
            continue
        light = part["shape"] == "cylinder" and part["position"][2] < 0
        visual.append({**part, "color": FLOOR_COLOR if light else WALL_COLOR})
    return visual


def baked_visual(name):
    path = f"{APPEARANCE_FOLDER}/{name}.glb"
    if not (asset_root() / path).is_file():
        return None
    return [
        {
            "shape": "mesh",
            "path": path,
            "preserve_material": True,
            "preserve_material_groups": True,
        }
    ]


def maze_asset(level, seed=0, split="test"):
    from sim_exam.tasks.d3.catalog import ROOT, select

    plan, entry = select(level, seed, split)
    parts = geometry.collision_parts(plan)
    asset = primitive_asset(
        f"e2_{entry['id']}",
        [2 * geometry.HANDLE_RADIUS + geometry.HANDLE_TUBE] * 2
        + [geometry.HANDLE_Z + geometry.HANDLE_TUBE / 2 + geometry.FLOOR_THICKNESS],
        WALL_COLOR,
        mass=0.25,
    )
    asset.update(
        visual=fallback_visual(parts),
        collision=parts,
        allow_vertical_grasp=True,
        grasp_require_open_clearance=True,
        grasp_ik_attempts=6,
        grasp_opening_step_m=0.0001,
        grasp_close_steps=100,
        grasp_low_force_samples=3,
        grasp_release_force_n=6.0,
        grasp_sites=[
            {
                "name": side,
                "position": [0, y, geometry.HANDLE_Z],
                "closing_axis": [0, 1, 0],
                "width_m": geometry.HANDLE_TUBE,
                "opening_m": 0.030,
                "tilts_deg": [35, 45, 50, 65],
            }
            for side, y in [
                ("left", geometry.HANDLE_RADIUS),
                ("right", -geometry.HANDLE_RADIUS),
            ]
        ],
        provenance={
            "physics": "procedural concentric labyrinth; analytic convex parts",
            "appearance": None,
        },
    )
    baked = [
        {
            "shape": "mesh",
            "path": f"{ROOT}/{entry['file']}",
            "preserve_material": True,
            "preserve_material_groups": True,
        }
    ]
    exit_marker = marker.exit_marker_parts(
        plan, config.level_layout(CONFIG, level)["exit_marker"]
    )
    asset["visual_source"] = asset["visual"]
    asset["visual"] = baked + exit_marker
    asset["preserve_material"] = True
    asset["provenance"]["appearance"] = {
        "layout_identity": entry["canonical"],
        "manifest": f"{ROOT}/manifest.json",
        "physics": "Baked wood visual and collision parts use the same catalog layout",
        "exit_marker": "visual-only overlay parts; not in the collision list",
    }
    return asset, plan


def ball_asset():
    asset = primitive_asset(
        "e2_steel_ball",
        [geometry.BALL_DIAMETER] * 3,
        BALL_COLOR,
        shape="sphere",
        mass=0.007,
        particle_radius=geometry.BALL_DIAMETER / 2,
        rolling_friction=0.00005,
    )
    baked = baked_visual("steel-ball")
    if baked:
        asset["visual_source"] = asset["visual"]
        asset["visual"] = baked
        asset["preserve_material"] = True
    return asset


def instruction(spec, entry, plan):
    notes = spec["maze_notes"].format(
        dead_ends=entry["channel_proof"]["blind_spurs"], traps=len(plan.traps)
    )
    return spec["instruction"].format(
        maze_notes=f"{notes} " if notes else "",
        deadline_s=spec["reference_time_s"] * TIME_TOLERANCE_FACTOR,
    )


def build(level_config, seed, split, rng):
    level = level_config["level"]
    spec = config.level_layout(CONFIG, level)
    scene = Scene("D3", level, seed, split, level_config["name"], level_config)
    add_station(scene)
    asset, plan = maze_asset(level, seed, split)
    from sim_exam.tasks.d3.catalog import select

    entry = select(level, seed, split)[1]
    route = geometry.route_xy(plan)
    record(
        scene,
        maze=asdict(plan),
        catalog_id=entry["id"],
        route_xy=route.tolist(),
        reference_time_s=spec["reference_time_s"],
    )
    x = spec["maze_x_m"]
    stand = spec["stand_size_m"]
    disk_z = Z + stand[2] + geometry.FLOOR_THICKNESS
    add_body(scene, "maze_disk", asset, [x, 0, disk_z], tags=["required"])
    add_body(
        scene,
        "base",
        primitive_asset("e2_base", stand, "#556777"),
        [x, 0, Z + stand[2] / 2],
        static=True,
    )
    start = [
        x + route[0, 0],
        route[0, 1],
        disk_z + geometry.BALL_DIAMETER / 2 + 0.0005,
    ]
    add_body(scene, "ball", ball_asset(), start, tags=["required"])
    goals(
        scene,
        "ball_out_of_exit",
        [target(scene, "ball", [x + route[-1, 0], route[-1, 1], Z + 0.008])],
        instruction(spec, entry, plan),
        [
            cp("lifted", 0.1, "lifted", body="maze_disk", height=0.015),
            *[
                cp(f"path_{i}", weight, "maze_section", section=i)
                for i, weight in enumerate([0.1, 0.15, 0.2, 0.2, 0.25])
            ],
        ],
        metric="maze_time",
    )
    for goal in scene.goals:
        goal["failure_conditions"] = [
            {"predicate": "maze_dropped", "reason": "maze_dropped"}
        ]
        for i, checkpoint in enumerate(goal["checkpoints"]):
            if i:
                checkpoint["requires"] = [goal["checkpoints"][i - 1]["id"]]
    report = geometry.unique_route_report(plan)
    scene.metadata.update(
        route_xy=route.tolist(),
        maze_style="concentric labyrinth tray",
        corridor_radii_m=list(plan.corridors),
        ring_wall_radii_m=list(plan.walls),
        wall_thickness_m=geometry.WALL_THICKNESS,
        wall_height_m=geometry.WALL_HEIGHT,
        corridor_width_m=plan.width,
        start_deg=plan.start_deg,
        route_openings_deg=[[w, g] for w, g in plan.gaps],
        stop_walls_deg=[[c, round(float(d), 2)] for c, d in plan.stops],
        dead_ends=[[w, g] for w, g in plan.traps],
        side_exits=len(plan.traps),
        blind_spurs=entry["channel_proof"]["blind_spurs"],
        unique_exit_path=report["paths"] == 1,
        generator="published disjoint generated ring-maze catalog",
        maze_layout_seed=seed,
        cover="acrylic plate on the rim; collision cylinder, visual edge ring",
        reference_time_s=spec["reference_time_s"],
    )
    return scene


def section(ev, state, section):
    disk = state["bodies"]["maze_disk"]
    ball = state["bodies"]["ball"]
    local = (
        Rotation.from_quat(disk["quaternion"])
        .inv()
        .apply(np.subtract(ball["position"], disk["position"]))
    )

    scoring = ev.scene.config["randomization"]
    route = np.array(scoring["route_xy"])
    if section == 4:
        # Test the swept crossing below the floor at the actual exit aperture.
        # The first 10 Hz sample below the disk can already be centimetres
        # beyond the route endpoint under gravity; endpoint proximity loses it.
        previous = next(
            (s for s in reversed(ev.history) if s["time"] < state["time"] - 1e-8), None
        )
        if previous is None:
            return False
        old_disk = previous["bodies"]["maze_disk"]
        old_ball = previous["bodies"]["ball"]
        old = (
            Rotation.from_quat(old_disk["quaternion"])
            .inv()
            .apply(np.subtract(old_ball["position"], old_disk["position"]))
        )
        plane = -geometry.FLOOR_THICKNESS
        if not old[2] >= plane > local[2]:
            return False
        alpha = (plane - old[2]) / (local[2] - old[2])
        crossing = old + alpha * (local - old)
        outward = route[-1] / np.linalg.norm(route[-1])
        tangent = np.array([-outward[1], outward[0]])
        radial = crossing[:2] @ outward
        lateral = abs(crossing[:2] @ tangent)
        return bool(
            0.124 <= radial <= 0.16
            and lateral <= scoring["maze"]["width"] / 2
            and local[:2] @ outward > old[:2] @ outward
        )
    distance = np.linalg.norm(np.diff(route, axis=0), axis=1)
    lengths = np.r_[0, np.cumsum(distance)]
    milestone = lengths[-1] * (section + 1) / 5
    index = min(np.searchsorted(lengths, milestone, side="right") - 1, len(route) - 2)
    position = (
        route[index]
        + (route[index + 1] - route[index])
        * (milestone - lengths[index])
        / distance[index]
    )
    return bool(np.linalg.norm(local[:2] - position) < 0.018)


def time_quality(ev, state):
    from sim_exam.core.reward import tolerance_kernel

    completed = "path_4" in ev.first_achieved
    t_ref = ev.scene.config["randomization"]["reference_time_s"] * TIME_TOLERANCE_FACTOR
    return (tolerance_kernel(state["time"], t_ref) if completed else 0.0), {
        "reference_time_s": t_ref
    }


def dropped(ev, state):
    return "lifted" in ev.first_achieved and any(
        {c["a"], c["b"]} == {"maze_disk", "table"}
        and np.linalg.norm(c.get("force", [0] * 6)[:3]) > 0.001
        for c in state.get("contacts", [])
    )


TASK = config.definition(
    CONFIG,
    build=build,
    predicates={"maze_section": section, "maze_dropped": dropped},
    metrics={"maze_time": time_quality},
    # maze_time already scores the time against the instruction's deadline.
    time_budget=lambda scene: None,
    # Success requires the steel ball to cross the exit below the tray floor.
    # Its subsequent free motion is recorded while the robot returns the tray.
    completion_released_bodies=("ball",),
)
