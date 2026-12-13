"""Write the R tasks' calibrated arms next to their finite-pad URDFs.

For each R task and arm, ``finite-pads/<side>/<side>-calibrated.urdf`` is the
finite-pad URDF with the rig calibration of
``sim_exam/tasks/common/real-rig-calibration.json`` applied:

- joint1-6 take the nominal Piper origins and limits; the delivered URDFs
  carry per-arm joint offsets (up to 1.5 deg on the right joint1) that the
  real calibration does not support;
- both finger joints sit ``finger_joint_z_m`` (0.1423 m) from ``link6``, where
  the closed real fingertips are; the finger links keep their shape.

Every other element, mesh and collision part is unchanged, so the imported
contact pairs and part numbering still apply. Run on a development tree:

    python scripts/assets/calibrate-real-replay-robots.py [--check]
"""

import argparse
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sim_exam.paths import asset_path  # noqa: E402

CALIBRATION = ROOT / "sim_exam/tasks/common/real-rig-calibration.json"
TASKS = [f"r{n}" for n in range(1, 10)]
FINGERS = ("joint7", "joint8")


def numbers(values):
    return " ".join(repr(float(v)) for v in values)


def calibrated(source, calibration):
    """Text of the calibrated URDF for the URDF at ``source``."""
    tree = ET.parse(source)
    root = tree.getroot()
    kinematics = calibration["kinematics"]
    joints = {joint.get("name"): joint for joint in root.findall("joint")}
    for name, spec in kinematics["joints"].items():
        joint = joints[name]
        origin = joint.find("origin")
        origin.set("xyz", numbers(spec["xyz"]))
        origin.set("rpy", numbers(spec["rpy"]))
        limit = joint.find("limit")
        limit.set("lower", repr(float(spec["limit"][0])))
        limit.set("upper", repr(float(spec["limit"][1])))
    for name in FINGERS:
        origin = joints[name].find("origin")
        xyz = [float(v) for v in origin.get("xyz").split()]
        if xyz[:2] != [0.0, 0.0]:
            raise ValueError(f"{source}: {name} is not on the tool axis")
        origin.set("xyz", numbers([0.0, 0.0, kinematics["finger_joint_z_m"]]))
    digest = hashlib.sha256(Path(source).read_bytes()).hexdigest()
    # Only the kinematics enter the URDF: a new hand-eye or base leaves it alone.
    note = hashlib.sha256(json.dumps(kinematics, sort_keys=True).encode()).hexdigest()
    root.insert(
        0,
        ET.Comment(
            f" {Path(__file__).name}: {Path(source).name} (sha256 {digest}) "
            f"with the kinematics of real-rig-calibration.json (sha256 {note}) "
        ),
    )
    ET.indent(tree)
    return ET.tostring(root, encoding="unicode") + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    calibration = json.loads(CALIBRATION.read_text())
    stale = []
    for task in TASKS:
        for side in ("left", "right"):
            folder = f"tasks/{task}/real-replay-v1/robot/finite-pads/{side}"
            text = calibrated(asset_path(f"{folder}/{side}.urdf"), calibration)
            target = asset_path(f"{folder}/{side}-calibrated.urdf")
            if args.check:
                if not target.exists() or target.read_text() != text:
                    stale.append(str(target))
                continue
            if target.is_symlink():
                target.unlink()
            target.write_text(text)
            print(target)
    if stale:
        raise SystemExit("Stale calibrated URDFs:\n" + "\n".join(stale))


if __name__ == "__main__":
    main()
