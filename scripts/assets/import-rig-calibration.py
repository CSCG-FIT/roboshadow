"""Write sim_exam/tasks/common/real-rig-calibration.json: the R tasks' rig.

The source is a calibration package of the real Piper station, kept under
``sources/station/real-rig-calibration/<version>``: ``calibration.json``
(arm bases, top camera, wrist hand-eye, intrinsics, table plane),
``rig.json`` (the ChArUco board) and ``sim-ref/``, still poses with three
simultaneous frames and the joint readings of both arms.

The package's world is the table frame: z = 0 on the tabletop, origin at the
board corner. The R tasks take from it:

- both bases as solved, standing level on the tabletop
  (``constraints.bases_on_table``): x, y and yaw of ``world_from_base``;
- the nominal Piper chain: the calibration verified both arms' joint zeros
  against the firmware FK, which this chain reproduces; the delivered URDFs'
  per-arm joint offsets are dropped. Closed fingertips stand
  ``tcp.<side>.flange_from_tcp`` (142.3 mm) from ``link6`` along the tool
  axis; the URDF's 135.8 mm is short;
- the top camera ``world_from_top``, the wrist ``flange_from_camera`` and
  the 1920 x 1080 intrinsics with their Brown-Conrady k1, k2;
- the far edge of the black mount plate, measured in the top reference frame,
  and the table's far and right edges, measured in the wrist frames of the
  zero pose. The wrist edges are seen at grazing angles; the far edge is the
  mean of the two wrists.

The station frame keeps the recordings' frame: x along the mean base
heading, the base midpoint where the R2-R9 recordings put it; heights stay
relative to each task's tabletop. ``check`` holds the board-corner residuals
of this model in every reference frame: the board lies flat on the table where
the top camera sees it in the same frame (it may have moved since the table
stage), so the wrist rows measure the arm chain and hand-eye against the top
camera.

    python scripts/assets/import-rig-calibration.py [--source DIR] [--check]
"""

import argparse
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sim_exam.paths import asset_path, source_path  # noqa: E402

SOURCE = "station/real-rig-calibration/20261104-v4"
TASK = "8aa9ac5001aa46c2adec38af74b91a93"
# Joint zeros rewritten on the real arms (the package README): when, which
# arm and joint, and the reading at which the zero was written. A reading
# taken before then is ``reading - written`` on the current hardware, which
# ``calibration.json`` describes; v4's sim-ref frames predate the left J6.
ZERO_WRITES = (
    ("2026-10-31 17:21:57", "left", 1, 0.622),
    ("2026-10-31 18:31:44", "right", 4, 0.401),
    ("2026-11-04 02:50:00", "left", 5, -0.947),
)
OUTPUT = ROOT / "sim_exam/tasks/common/real-rig-calibration.json"
# The delivered left chain is nominal apart from a 0.30 deg joint1 offset.
CHAIN = "tasks/r4/real-replay-v1/robot/finite-pads/left/left.urdf"
RECORDED_BASES = "tasks/r4/real-replay-v1/scene-finite-pads.json"
DISTORTION = "opencv_brown_conrady"
TERMINATION = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-12)
CAMERAS = ("top", "left", "right")
# Edge searches in the reference frames: (frame, camera, columns or rows,
# band, polarity). Polarity +1: dark above (or left), bright below.
PLATE_EDGE = ("p0_zero", "top", range(700, 1400, 4), (950, 1040), -1)
FAR_EDGES = (
    ("p0_zero", "left", range(1000, 1900, 4), (420, 640), +1),
    ("p0_zero", "right", range(100, 1380, 4), (520, 640), +1),
)
RIGHT_EDGE = ("p0_zero", "right", range(600, 840, 3))
PLATE_SIZE_M = [0.12, 0.72, 0.008]
# Nominal table envelope in the station frame; the measured edges replace
# its far and right sides.
TABLE = {"size_m": [1.2, 1.6, 0.036], "xy_m": [0.395, 0.0]}


def rounded(values, digits=9):
    values = np.round(np.asarray(values, float), digits)
    return np.where(values == 0, 0.0, values).tolist()


def nominal_chain():
    """Joint origins and limits of joint1-6 without per-arm offsets."""
    root = ET.parse(asset_path(CHAIN)).getroot()
    joints = {}
    for joint in root.findall("joint")[:6]:
        name = joint.get("name")
        rpy = np.fromstring(joint.find("origin").get("rpy"), sep=" ")
        limit = joint.find("limit")
        bounds = np.array([float(limit.get("lower")), float(limit.get("upper"))])
        if name == "joint1":
            bounds += rpy[2]
            rpy[2] = 0.0
        joints[name] = {
            "xyz": np.fromstring(joint.find("origin").get("xyz"), sep=" ").tolist(),
            "rpy": rounded(rpy, 12),
            "limit": rounded(bounds, 9),
        }
    return joints


def forward(chain, q):
    pose = np.eye(4)
    for index, joint in enumerate(chain.values()):
        step = np.eye(4)
        step[:3, 3] = joint["xyz"]
        step[:3, :3] = Rotation.from_euler("xyz", joint["rpy"]).as_matrix()
        turn = np.eye(4)
        turn[:3, :3] = Rotation.from_rotvec([0, 0, q[index]]).as_matrix()
        pose = pose @ step @ turn
    return pose


def level(pose):
    yaw = float(np.arctan2(pose[1, 0], pose[0, 0]))
    out = np.eye(4)
    out[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    out[:2, 3] = pose[:2, 3]
    return out, yaw


def matrix(intrinsics):
    return np.array(
        [
            [intrinsics["fx"], 0, intrinsics["ppx"]],
            [0, intrinsics["fy"], intrinsics["ppy"]],
            [0, 0, 1.0],
        ]
    )


def edge_points(gray, lines, band, polarity, vertical=True):
    """Sub-pixel position of the strongest step along each column (or row)."""
    smooth = cv2.GaussianBlur(gray, (0, 0), 2.0)
    axis = 0 if vertical else 1
    step = polarity * (np.roll(smooth, -1, axis) - np.roll(smooth, 1, axis))
    points = []
    for line in lines:
        lo, hi = band(line) if callable(band) else band
        profile = step[lo:hi, line] if vertical else step[line, lo:hi]
        i = int(np.argmax(profile))
        if not 0 < i < len(profile) - 1 or profile[i] <= 8:
            continue
        a, b, c = profile[i - 1 : i + 2]
        offset = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c else 0.0
        position = lo + i + offset
        points.append((line, position) if vertical else (position, line))
    return np.asarray(points, float)


def straight(points, vertical=True):
    """Points on the robust straight line through ``points`` (pixels)."""
    x, y = (points[:, 0], points[:, 1]) if vertical else (points[:, 1], points[:, 0])
    keep = np.ones(len(points), bool)
    for _ in range(5):
        slope, intercept = np.polyfit(x[keep], y[keep], 1)
        residual = y - (slope * x + intercept)
        keep = np.abs(residual) < 3 * 1.4826 * np.median(np.abs(residual[keep])) + 1e-6
    return points[keep], float(np.std(residual[keep]))


def on_plane(pixels, camera_pose, intrinsics, z):
    normalized = cv2.undistortPointsIter(
        pixels.reshape(-1, 1, 2),
        matrix(intrinsics),
        np.asarray(intrinsics["coeffs"]),
        None,
        None,
        TERMINATION,
    ).reshape(-1, 2)
    rays = np.c_[normalized, np.ones(len(normalized))] @ camera_pose[:3, :3].T
    return camera_pose[:3, 3] + rays * ((z - camera_pose[2, 3]) / rays[:, 2])[:, None]


def table_line(points):
    """Point and unit direction of the least-squares line through ``points``."""
    centre = points[:, :2].mean(axis=0)
    direction = np.linalg.svd(points[:, :2] - centre)[2][0]
    if direction[0] < 0 or (direction[0] == 0 and direction[1] < 0):
        direction = -direction
    return centre, direction


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=None)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    directory = args.source or source_path(SOURCE)
    calibration_bytes = (directory / "calibration.json").read_bytes()
    calibration = json.loads(calibration_bytes)
    board_spec = json.loads((directory / "rig.json").read_text())["board"]
    if (
        not calibration["quality_passed"]
        or calibration["world_frame"] != "table"
        or not calibration["constraints"]["bases_on_table"]
    ):
        raise ValueError("Expected a passed calibration with the bases on the table")
    frames = sorted(p.stem for p in (directory / "sim-ref").glob("p*.json"))
    references = {
        f: json.loads((directory / f"sim-ref/{f}.json").read_text()) for f in frames
    }
    for reference in references.values():
        for when, side, joint, written in ZERO_WRITES:
            if reference["t"] < when:
                reference["arms"][side]["joints_deg"][joint] -= written
    chain = nominal_chain()

    # The chain must be the firmware's: compare the flange poses it reports.
    deviation = 0.0
    for reference in references.values():
        for arm in reference["arms"].values():
            pose = forward(chain, np.deg2rad(arm["joints_deg"]))
            deviation = max(
                deviation,
                np.linalg.norm(
                    pose[:3, 3] - np.asarray(arm["base_from_flange"])[:3, 3]
                ),
            )
    if deviation > 5e-4:
        raise ValueError(
            f"Nominal chain is {deviation * 1000:.2f} mm off the firmware FK"
        )

    bases, yaws, fingers = {}, {}, set()
    for side in ("left", "right"):
        pose = np.asarray(calibration["world_from_base"][side])
        bases[side], yaws[side] = level(pose)
        if not np.allclose(pose, bases[side], atol=1e-9):
            raise ValueError(f"The {side} base does not stand level at z = 0")
        tcp = np.asarray(calibration["tcp"][side]["flange_from_tcp"], float)
        if not np.allclose(tcp[:3, :3], np.eye(3)) or np.any(tcp[:2, 3]):
            raise ValueError(f"The {side} TCP is not on the tool axis")
        fingers.add(float(tcp[2, 3]))
    if len(fingers) != 1:
        raise ValueError(f"The arms' fingertips differ: {sorted(fingers)}")
    (finger,) = fingers
    intrinsics = {c: calibration["cameras"][c]["model"]["intrinsics"] for c in CAMERAS}
    for camera in intrinsics.values():
        if camera["model"] != DISTORTION or any(camera["coeffs"][2:]):
            raise ValueError("Expected radial Brown-Conrady intrinsics (k1, k2)")
    top = np.asarray(calibration["world_from_top"])
    mounts = {
        s: np.asarray(calibration["cameras"][s]["flange_from_camera"])
        for s in ("left", "right")
    }

    def camera_pose(frame, camera):
        if camera == "top":
            return top
        joints = np.deg2rad(references[frame]["arms"][camera]["joints_deg"])
        return bases[camera] @ forward(chain, joints) @ mounts[camera]

    def gray(frame, camera):
        image = cv2.imread(str(directory / f"sim-ref/{frame}-{camera}.png"))
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)

    def measured(spec, z, vertical=True):
        frame, camera, lines, band, polarity = spec
        points = edge_points(gray(frame, camera), lines, band, polarity, vertical)
        kept, rms = straight(points, vertical)
        world = on_plane(kept, camera_pose(frame, camera), intrinsics[camera], z)
        return world, {
            "frame": frame,
            "camera": camera,
            "points": len(kept),
            "image_rms_px": round(rms, 2),
        }

    plate, plate_info = measured(PLATE_EDGE, PLATE_SIZE_M[2])
    far = [measured(spec, 0.0) for spec in FAR_EDGES]
    frame, camera, rows = RIGHT_EDGE
    right, right_info = measured(
        (
            frame,
            camera,
            rows,
            lambda r: (
                int(1360 + (r - 570) * 1.2),
                min(1919, int(1640 + (r - 570) * 1.6)),
            ),
            -1,
        ),
        0.0,
        vertical=False,
    )

    # Station frame: x along the mean base heading, base midpoint as recorded.
    recorded = json.loads(asset_path(RECORDED_BASES).read_text())["robots"]
    midpoint = np.mean([recorded[s]["position"][:2] for s in ("left", "right")], axis=0)
    turn = -float(np.mean(list(yaws.values())))
    station = np.eye(4)
    station[:3, :3] = Rotation.from_euler("z", turn).as_matrix()
    centre = np.mean([bases[s][:2, 3] for s in bases], axis=0)
    station[:2, 3] = midpoint - station[:2, :2] @ centre

    def to_station(points):
        return points @ station[:3, :3].T + station[:3, 3]

    far_points = [to_station(points) for points, _ in far]
    # Each wrist's far edge at the middle of what both see; then their mean.
    middle = np.mean([p[:, 1].mean() for p in far_points])
    far_x = []
    for points in far_points:
        point, direction = table_line(points)
        far_x.append(point[0] + (middle - point[1]) * direction[0] / direction[1])
    right_point, right_direction = table_line(to_station(right))
    plate_point, plate_direction = table_line(to_station(plate))
    table_x = TABLE["xy_m"][0] - TABLE["size_m"][0] / 2, float(np.mean(far_x))
    table_y = float(right_point[1]), TABLE["xy_m"][1] + TABLE["size_m"][1] / 2

    # Board corners through this model, against their detections. The board
    # is wherever the top camera sees it in the same frame (it may have moved
    # since the table stage); the wrists are checked against that pose.
    dictionary = cv2.aruco.getPredefinedDictionary(
        getattr(cv2.aruco, board_spec["dictionary"])
    )
    board = cv2.aruco.CharucoBoard(
        (board_spec["squares_x"], board_spec["squares_y"]),
        board_spec["square_length_m"],
        board_spec["marker_length_m"],
        dictionary,
    )
    detector = cv2.aruco.CharucoDetector(board)
    local = np.asarray(board.getChessboardCorners(), float)
    staged = np.asarray(calibration["table"]["world_from_board"])
    residuals, moved = {}, []
    for frame in frames:
        found = {}
        for camera in CAMERAS:
            image = cv2.imread(str(directory / f"sim-ref/{frame}-{camera}.png"))
            pixels, ids, _, _ = detector.detectBoard(image)
            if ids is not None and len(ids) >= 6:
                found[camera] = (ids.ravel(), pixels.reshape(-1, 2))
        if "top" not in found:
            continue
        ids, pixels = found["top"]

        def placed(params):
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_euler("z", params[2]).as_matrix()
            pose[:2, 3] = params[:2]
            return pose @ staged

        def reprojection(params):
            corners = local[ids] @ placed(params)[:3, :3].T + placed(params)[:3, 3]
            camera = np.linalg.inv(top)
            optical = corners @ camera[:3, :3].T + camera[:3, 3]
            projected, _ = cv2.projectPoints(
                optical,
                np.zeros(3),
                np.zeros(3),
                matrix(intrinsics["top"]),
                np.asarray(intrinsics["top"]["coeffs"]),
            )
            return (projected.reshape(-1, 2) - pixels).ravel()

        # The board lies flat on the table: only x, y and yaw are free.
        world_from_board = placed(least_squares(reprojection, np.zeros(3)).x)
        offset = np.linalg.inv(staged) @ world_from_board
        moved.append(
            (
                np.linalg.norm(offset[:3, 3]),
                np.degrees(Rotation.from_matrix(offset[:3, :3]).magnitude()),
            )
        )
        corners = local @ world_from_board[:3, :3].T + world_from_board[:3, 3]
        for camera, (ids, pixels) in found.items():
            pose = np.linalg.inv(camera_pose(frame, camera))
            optical = corners[ids] @ pose[:3, :3].T + pose[:3, 3]
            projected, _ = cv2.projectPoints(
                optical,
                np.zeros(3),
                np.zeros(3),
                matrix(intrinsics[camera]),
                np.asarray(intrinsics[camera]["coeffs"]),
            )
            error = np.linalg.norm(projected.reshape(-1, 2) - pixels, axis=1)
            residuals[f"{frame}/{camera}"] = {
                "corners": len(ids),
                "median_px": round(float(np.median(error)), 2),
                "max_px": round(float(error.max()), 2),
            }
    moved = np.asarray(moved)

    result = {
        "schema": "sim_exam.real-rig-calibration.v1",
        "source": {
            "package": SOURCE,
            "calibration_sha256": hashlib.sha256(calibration_bytes).hexdigest(),
            "calibration_task": TASK,
            "reference_frames": frames,
            "reference_zero_writes": [
                {
                    "time": when,
                    "arm": side,
                    "joint": f"joint{joint + 1}",
                    "written_at_deg": written,
                }
                for when, side, joint, written in ZERO_WRITES
            ],
            "note": (
                "Real Piper station calibration v4 (2026-11-04): v3 with the left "
                "hand-eye refitted to the finger outline, the left base re-solved "
                "and the left J6 zero rewritten; bases solved on the table"
            ),
        },
        "convention": (
            "a_from_b, metres. Table frame: z = 0 on the tabletop, origin at the "
            "board corner. Station frame: the R tasks' world, z measured from each "
            "task's tabletop. Camera optical frames: x right, y down, z forward."
        ),
        "station_from_table": rounded(station, 12),
        "bases": {
            side: {
                "table_xy_m": rounded(bases[side][:2, 3]),
                "table_yaw_rad": round(yaws[side], 12),
                "position_m": rounded(to_station(bases[side][:3, 3])),
                "yaw_rad": round(yaws[side] + turn, 12),
            }
            for side in ("left", "right")
        },
        "kinematics": {
            "joints": chain,
            "finger_joint_z_m": finger,
            "note": (
                "Nominal Piper chain (the firmware FK, within "
                f"{deviation * 1000:.2f} mm over the reference poses); closed "
                f"fingertips {finger * 1000:.1f} mm from link6, the URDF finger "
                "joints at 135.8 mm"
            ),
        },
        "tcp_offset_m": [0.0, 0.0, finger],
        "cameras": {
            camera: {
                "serial": calibration["cameras"][camera]["model"]["serial"],
                "width": intrinsics[camera]["width"],
                "height": intrinsics[camera]["height"],
                "intrinsics": {
                    "fx": intrinsics[camera]["fx"],
                    "fy": intrinsics[camera]["fy"],
                    "cx": intrinsics[camera]["ppx"],
                    "cy": intrinsics[camera]["ppy"],
                },
                "distortion": {
                    "model": DISTORTION,
                    "coeffs": intrinsics[camera]["coeffs"],
                },
                **(
                    {
                        "table_from_camera": rounded(top, 12),
                        "station_from_camera": rounded(station @ top, 12),
                    }
                    if camera == "top"
                    else {
                        "mount_body": f"{camera}/link6",
                        "flange_from_camera": rounded(mounts[camera], 12),
                    }
                ),
            }
            for camera in CAMERAS
        },
        "mount_plate": {
            "size_m": PLATE_SIZE_M,
            "far_edge_point_m": rounded(plate_point),
            "far_edge_direction": rounded(plate_direction),
            "measured": plate_info,
        },
        "table": {
            "x_m": rounded(table_x),
            "y_m": rounded(table_y),
            "height_m": TABLE["size_m"][2],
            "note": (
                "Far edge: mean of the two wrists' measurements; right edge: right "
                "wrist; near and left edges are the nominal envelope (not seen)"
            ),
            "measured": {
                "far_edge_x_m": [round(float(x), 4) for x in far_x],
                "far_edges": [info for _, info in far],
                "right_edge": right_info,
                "right_edge_direction": rounded(right_direction, 4),
            },
        },
        "check": {
            "board_corners": residuals,
            "board_pose": (
                "flat on the table, x, y and yaw fitted to the top camera in each "
                "frame; the top rows are that fit's own residual"
            ),
            "board_moved_since_table_stage": {
                "translation_mm": round(float(np.median(moved[:, 0])) * 1000, 1),
                "rotation_deg": round(float(np.median(moved[:, 1])), 2),
            },
        },
    }
    text = json.dumps(result, indent=2) + "\n"
    if args.check:
        if OUTPUT.read_text() != text:
            raise SystemExit(f"{OUTPUT} is stale")
        return
    OUTPUT.write_text(text)
    print(OUTPUT)


if __name__ == "__main__":
    main()
