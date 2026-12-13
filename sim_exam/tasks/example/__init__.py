"""Example task: pick up a cube and place it on the named pad.

Not part of the benchmark. It is the smallest complete task and the template
for new tasks: task.yaml (levels and layout values), a scene builder with two
goal variants, checkpoints built from generic predicates, and a quality metric.
"""

from dataclasses import asdict

from sim_exam.core.scene import Checkpoint, Scene, add_body, primitive_asset
from sim_exam.core.station import TABLE_TOP_Z, add_station, reference_view
from sim_exam.tasks import config

CONFIG = config.load(__file__)
LAYOUT = CONFIG["layout"]
CUBE = LAYOUT["cube_size_m"]
PAD = LAYOUT["pad_size_m"]
PADS = {name: (pad["color"], pad["xy_m"]) for name, pad in LAYOUT["pads"].items()}


def build(level_config, seed, split, rng):
    scene = Scene(
        "example",
        level_config["level"],
        seed,
        split,
        level_config["name"],
        level_config,
    )
    add_station(scene)
    for name, (color, xy) in PADS.items():
        add_body(
            scene,
            f"{name}_pad",
            primitive_asset(f"{name}_pad", PAD, color),
            [*xy, TABLE_TOP_Z + PAD[2] / 2],
            static=True,
        )
    cube = primitive_asset(
        "cube", [CUBE] * 3, LAYOUT["cube_color"], mass=LAYOUT["cube_mass_kg"]
    )
    start = [
        rng.uniform(*LAYOUT["cube_start_x_m"]),
        rng.uniform(*LAYOUT["cube_start_y_m"]),
        TABLE_TOP_Z + CUBE / 2,
    ]
    add_body(scene, "cube", cube, start)

    for name, (_, xy) in PADS.items():
        target = {
            "body": "cube",
            "asset_id": "cube",
            "position": [*xy, TABLE_TOP_Z + PAD[2] + CUBE / 2],
            "quaternion": [0, 0, 0, 1],
        }
        checkpoints = [
            Checkpoint("grasp", 0.3, "held", {"body": "cube"}),
            Checkpoint("placed", 0.7, "at", {"target": 0}, requires=["grasp"]),
        ]
        pads = [
            {
                "body": b["id"],
                **{k: b[k] for k in ("asset_id", "position", "quaternion")},
            }
            for b in scene.bodies
            if b["id"].endswith("_pad")
        ]
        scene.goals.append(
            {
                "id": name,
                "instruction": LAYOUT["instruction"].format(
                    name=name,
                    side="left" if xy[1] > 0 else "right",
                    tolerance_mm=1000 * level_config["tolerance"]["position_m"],
                ),
                "targets": [target],
                "reference_objects": [*pads, target],
                "checkpoints": [asdict(c) for c in checkpoints],
                "quality": {"metric": "target_pose"},
                "views": [reference_view(target=tuple(LAYOUT["reference_target_m"]))],
            }
        )
    return scene


TASK = config.definition(CONFIG, build=build)
