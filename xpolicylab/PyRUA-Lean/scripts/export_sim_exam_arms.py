"""Export sim-exam's arm geometry for the sim-exam tools' arm gate.

Run with sim-exam importable (its checkout on ``PYTHONPATH``, its assets linked):

    python scripts/export_sim_exam_arms.py src/pyrualean/hosts/data/sim_exam_arms.npz

For each station layout (``r``: R1-R9, from R4; ``bench``: the benchmark tasks, from B3 L2)
and arm it writes the surface points of every moving link's collision geometry in the
link's frame (sim-exam's ``core.arm_gate.link_points``: the URDF's meshes plus the scene's
``collision_additions``, the wrist camera, mount and cable on ``link6``) and the arm's joint
chain, one row per joint ``joint1`` .. ``joint8``: origin xyz, origin rpy, axis.
"""

import json
import sys
import xml.etree.ElementTree as ET

import numpy as np
from sim_exam import generate_scene
from sim_exam.core.arm_gate import link_points
from sim_exam.paths import asset_root

LAYOUTS = {"r": ("R4", 1, 1000), "bench": ("B3", 2, 1000)}


def chain(urdf):
    root = ET.parse(asset_root() / urdf).getroot()
    rows = []
    for number in range(1, 9):
        joint = root.find(f"joint[@name='joint{number}']")
        origin = joint.find("origin")
        rows.append(
            [float(v) for v in origin.get("xyz").split()]
            + [float(v) for v in origin.get("rpy").split()]
            + [float(v) for v in joint.find("axis").get("xyz").split()]
        )
    return np.array(rows)


def main(path):
    out, meta = {}, {"source": "sim-exam core.arm_gate.link_points", "layouts": LAYOUTS}
    for layout, case in LAYOUTS.items():
        for robot in generate_scene(*case).robots:
            side = robot["id"]
            for link, points in link_points(robot).items():
                out[f"{layout}/{side}/{link}"] = points.astype(np.float32)
            out[f"{layout}/{side}/chain"] = chain(robot["urdf"])
            meta[f"{layout}/{side}/urdf"] = robot["urdf"]
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), **out)


if __name__ == "__main__":
    main(sys.argv[1])
