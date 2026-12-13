"""Write sim_exam/core/real-rig.json: the real rig that every task's station uses.

The recordings build_rotate .. holes (R2-R9) were taken on one day with one
rig: the same V100 robot models (joint calibration, 100 mm stroke, convex
parts), arm bases and top camera. This script copies that rig out of the R4
(stack_cups) import, which is also where the delivery fitted the wrist
mounts, and adds:

- the wrist mounts of ``sim_exam/tasks/common/real-replay-cameras.json``;
- the tabletop height, the median of the eight recordings' fits (R4's own);
- the finger contact face of the V100 collision fingers (``finger_contact``):
  the tip face that stands proudest of the finger joint plane, as a convex
  polygon in the finger link frame, and how far it stands proud.

    python scripts/assets/export-real-rig.py [--check]
"""

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sim_exam.core.asset_files import file_sha256  # noqa: E402
from sim_exam.paths import asset_path  # noqa: E402

SOURCE = "tasks/r4/real-replay-v1/scene.json"
SAME_RIG = [f"tasks/r{n}/real-replay-v1/scene.json" for n in range(2, 10)]
CAMERAS = ROOT / "sim_exam/tasks/common/real-replay-cameras.json"
OUTPUT = ROOT / "sim_exam/core/real-rig.json"
ROBOT_FIELDS = (
    "urdf",
    "position",
    "quaternion",
    "joint_limits",
    "joint_dynamics",
    "joint_actuation",
    "joint_mimic",
    "gravity_compensation",
    "collision_materials",
    "collision_hull_vertices",
)
HAND_LINKS = ("link6", "gripper_base", "link7", "link8")
# Collision vertices within this distance of the proudest finger face form
# the contact face (the flat tip face; the face behind it recedes by 2 mm).
FACE_BAND_M = 0.0003


def finger_contact(urdf):
    root = ET.parse(asset_path(urdf)).getroot()
    faces = {}
    for link in root.findall("link"):
        if link.get("name") not in ("link7", "link8"):
            continue
        points = []
        for collision in link.findall("collision"):
            origin = collision.find("origin")
            mesh = trimesh.load(
                asset_path(urdf).parent
                / collision.find("geometry/mesh").get("filename"),
                force="mesh",
            )
            transform = np.eye(4)
            transform[:3, :3] = Rotation.from_euler(
                "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            ).as_matrix()
            transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            points.append(trimesh.transform_points(mesh.vertices, transform))
        points = np.vstack(points)
        proud = points[:, 2].min()
        band = points[points[:, 2] < proud + FACE_BAND_M][:, :2]
        hull = ConvexHull(band)
        vertices = band[hull.vertices]
        faces[link.get("name")] = {
            "proud_m": float(-proud),
            "vertices_m": [[float(x), float(y), float(proud)] for x, y in vertices],
            "faces": [[0, i, i + 1] for i in range(1, len(vertices) - 1)],
            "normal_in_finger": [0.0, 0.0, -1.0],
            "center_in_finger_m": [*map(float, vertices.mean(axis=0)), float(proud)],
            "area_m2": float(hull.volume),
        }
    if faces["link7"]["proud_m"] != faces["link8"]["proud_m"]:
        raise ValueError("The two V100 fingers stand proud by different amounts")
    return {
        "total_thickness_m": 2 * faces["link7"]["proud_m"],
        "contact_faces": {
            link: {k: v for k, v in face.items() if k != "proud_m"}
            for link, face in faces.items()
        },
    }


def rig():
    data = json.loads(asset_path(SOURCE).read_text())
    for other in SAME_RIG:
        record = json.loads(asset_path(other).read_text())
        for side in ("left", "right"):
            for key in ("position", "quaternion", "joint_offsets_rad"):
                if record["robots"][side][key] != data["robots"][side][key]:
                    raise ValueError(f"{other}: {side} {key} differs from {SOURCE}")
        if (
            record["cameras"]["top"]["camera_to_world"]
            != data["cameras"]["top"]["camera_to_world"]
        ):
            raise ValueError(f"{other}: top camera differs from {SOURCE}")
    heights = sorted(
        json.loads(asset_path(p).read_text())["tabletop_z_m"] for p in SAME_RIG
    )
    fitted = json.loads(CAMERAS.read_text())
    cameras = {}
    for identity in ("top", "left", "right"):
        camera = dict(data["cameras"][identity])
        if identity in fitted["wrist"]:
            wrist = fitted["wrist"][identity]
            if camera["serial"] != wrist["serial"]:
                raise ValueError(f"{identity} wrist camera is not the fitted one")
            camera["mount_transform"] = wrist["flange_from_camera"]
            camera.pop("camera_to_world")
        cameras[identity] = camera
    robots = {}
    for side in ("left", "right"):
        imported = data["robots"][side]
        robot = {key: imported[key] for key in ROBOT_FIELDS}
        robot["visual_overrides"] = {
            link: imported["visual_overrides"][link] for link in HAND_LINKS
        }
        robots[side] = robot
    return {
        "schema": "sim_exam.real-rig.v1",
        "source": {
            "recording": SOURCE,
            "recording_sha256": file_sha256(SOURCE),
            "same_rig": SAME_RIG,
            "wrist_mounts": "sim_exam/tasks/common/real-replay-cameras.json",
            "tabletop": "median tabletop_z_m of the same-rig recordings",
        },
        "tabletop_z_m": heights[len(heights) // 2],
        "table_contact": {
            (
                f"contact_{k.split('_', 1)[1]}"
                if k.endswith(("_solref", "_solref_mode", "_solimp", "_priority"))
                else k
            ): v
            for k, v in data["table_contact"].items()
        },
        "robots": robots,
        "cameras": cameras,
        "finger_contact": finger_contact(robots["left"]["urdf"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = json.dumps(rig(), indent=1) + "\n"
    if args.check:
        if OUTPUT.read_text() != text:
            sys.exit(f"{OUTPUT} is stale; rerun {Path(__file__).name}")
        return
    OUTPUT.write_text(text)
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
