"""Render the R rig at the calibration's reference poses and compare with the real frames.

For every still pose of the calibration package (``sim-ref/pN.json``, both
arms' joint readings) the R task's scene is rendered through its three work
cameras with the same joints, task objects hidden (the package's props are not
in the scene) and the jaws closed. Against the real frame it measures:

- the mount plate's far edge (top) and the table's far edge (wrists), as the
  median row offset of the same edge detector on both images;
- the closed fingers in the wrists: tip row and the pair's left/right edges
  60 and 160 px below the tip (frames where clutter touches the fingers give
  meaningless values; read them with the blends);
- the wood's median CIELAB in a plain patch.

Writes ``OUTPUT/<pose>-<camera>-sim.png`` and ``-blend.jpg``, ``compare.json``
and contact sheets. Needs a GPU and the renderer.

    python scripts/assets/check-rig-calibration.py OUTPUT [--source DIR] [--task R4]
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sim_exam.core.station import robot_link_poses  # noqa: E402
from sim_exam.paths import source_path  # noqa: E402
from sim_exam.tasks.common.real_replay import rig_calibration  # noqa: E402

SOURCE = "station/real-rig-calibration/20261104-v4"
CAMERAS = ("top", "left", "right")
# Edge searches: columns, row band, polarity (+1 dark above, bright below).
PLATE_EDGE = (range(700, 1400, 4), (950, 1040), -1)
FAR_EDGE = {
    "left": (range(1000, 1900, 4), (420, 640), +1),
    "right": (range(100, 1380, 4), (520, 640), +1),
}
WOOD = {
    "top": (1150, 120, 1550, 420),
    "left": (1300, 750, 1700, 950),
    "right": (200, 700, 600, 900),
}


def render(scene, frames, references, output, spp):
    from sim_exam.core.vulkan import OfflineSceneRenderer
    from sim_exam.review.episode_render import recorded_camera, work_lens

    for body in scene.bodies:
        if not body.get("static"):
            body["visible"] = False
    poses = {}
    for frame in frames:
        bodies = {b["id"]: [*b["position"], *b["quaternion"]] for b in scene.bodies}
        for robot in scene.robots:
            joints = np.deg2rad(references[frame]["arms"][robot["id"]]["joints_deg"])
            posed = {
                **robot,
                "joints": {f"joint{i + 1}": float(v) for i, v in enumerate(joints)},
                "gripper_opening": 0.0,
            }
            for link, pose in robot_link_poses(posed).items():
                quaternion = Rotation.from_matrix(pose[:3, :3]).as_quat()
                bodies[f"{robot['id']}/{link}"] = [*pose[:3, 3], *quaternion]
        poses[frame] = bodies
    labels = tuple(k for k in poses[frames[0]] if not k.endswith("gripper_base"))
    for camera in scene.cameras:
        lens = work_lens(camera, camera["width"], camera["height"])
        width, height = lens.canvas_size
        directory = output / f"render-{camera['id']}"
        with OfflineSceneRenderer(
            scene, labels, directory, width=width, height=height
        ) as renderer:
            for frame in frames:
                bodies = {k: poses[frame][k] for k in labels}
                view = recorded_camera(camera, bodies, lens)
                pixels = lens.apply(renderer.capture(bodies, spp=spp, **view))
                path = output / f"{frame}-{camera['id']}-sim.png"
                cv2.imwrite(str(path), cv2.cvtColor(pixels[..., :3], cv2.COLOR_RGB2BGR))


def lab(image):
    return cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def edge_rows(image, columns, band, polarity):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    smooth = cv2.GaussianBlur(gray, (0, 0), 2.0)
    step = polarity * (np.roll(smooth, -1, 0) - np.roll(smooth, 1, 0))
    rows = {}
    for column in columns:
        profile = step[band[0] : band[1], column]
        i = int(np.argmax(profile))
        if 0 < i < len(profile) - 1 and profile[i] > 8:
            a, b, c = profile[i - 1 : i + 2]
            rows[column] = (
                band[0] + i + (0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c else 0)
            )
    return rows


def edge_offset(real, sim, columns, band, polarity):
    """Median row of ``sim``'s edge minus ``real``'s over the shared columns."""
    seen, drawn = (
        edge_rows(real, columns, band, polarity),
        edge_rows(sim, columns, band, polarity),
    )
    shared = sorted(set(seen) & set(drawn))
    if len(shared) < 10:
        return None
    offset = np.array([drawn[c] - seen[c] for c in shared])
    offset = offset[np.abs(offset - np.median(offset)) < 10]
    return {"columns": len(offset), "median_px": round(float(np.median(offset)), 1)}


def fingers(image):
    """Tip row and the closed pair's edges 60 and 160 px below it."""
    lightness = lab(image)[600:1080, 560:1360, 0]
    mask = (lightness < 0.45 * np.median(lightness[:120])).astype(np.uint8)
    _, labels = cv2.connectedComponents(mask)
    ids = [i for i in np.unique(labels[-1, 300:500]) if i]
    if not ids:
        return None
    blob = np.isin(labels, ids)
    tip = int(np.nonzero(blob[:, 300:500].any(axis=1))[0].min())
    result = {"tip": 600 + tip}
    for below in (60, 160):
        if tip + below < blob.shape[0]:
            columns = np.nonzero(blob[tip + below])[0]
            result[below] = (560 + int(columns.min()), 560 + int(columns.max()))
    return result


def finger_offset(real, sim):
    seen, drawn = fingers(real), fingers(sim)
    if seen is None or drawn is None:
        return None
    result = {"tip_row_px": drawn["tip"] - seen["tip"]}
    for below in (60, 160):
        if below in seen and below in drawn:
            result[f"edges_{below}_px"] = [
                drawn[below][k] - seen[below][k] for k in (0, 1)
            ]
    return result


def compare(frames, directory, output):
    report, sheets = {}, []
    for frame in frames:
        row = []
        for camera in CAMERAS:
            real = cv2.imread(str(directory / f"sim-ref/{frame}-{camera}.png"))
            sim = cv2.imread(str(output / f"{frame}-{camera}-sim.png"))
            entry = {}
            if camera == "top":
                entry["plate_far_edge"] = edge_offset(real, sim, *PLATE_EDGE)
            else:
                entry["fingers"] = finger_offset(real, sim)
                entry["table_far_edge"] = edge_offset(real, sim, *FAR_EDGE[camera])
            x0, y0, x1, y1 = WOOD[camera]
            for key, image in (("wood_lab_real", real), ("wood_lab_sim", sim)):
                patch = lab(image)[y0:y1, x0:x1].reshape(-1, 3)
                entry[key] = np.round(np.median(patch, axis=0), 1).tolist()
            report[f"{frame}/{camera}"] = entry
            blend = cv2.addWeighted(real, 0.5, sim, 0.5, 0)
            cv2.imwrite(
                str(output / f"{frame}-{camera}-blend.jpg"),
                blend,
                [cv2.IMWRITE_JPEG_QUALITY, 90],
            )
            row.append(cv2.resize(np.vstack([real, sim, blend]), (480, 810)))
        sheets.append(np.hstack(row))
    for i in range(0, len(sheets), 2):
        sheet = np.vstack(sheets[i : i + 2])
        cv2.imwrite(
            str(output / f"sheet-{i // 2}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85]
        )
    (output / "compare.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--task", default="R4")
    parser.add_argument("--spp", type=int, default=64)
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args(argv)
    directory = args.source or source_path(SOURCE)
    frames = sorted(p.stem for p in (directory / "sim-ref").glob("p*.json"))
    references = {
        f: json.loads((directory / f"sim-ref/{f}.json").read_text()) for f in frames
    }
    # The joint readings on the current zeros, as the import took them.
    for reference in references.values():
        for write in rig_calibration()["source"]["reference_zero_writes"]:
            if reference["t"] < write["time"]:
                arm = reference["arms"][write["arm"]]
                arm["joints_deg"][int(write["joint"][5:]) - 1] -= write[
                    "written_at_deg"
                ]
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.compare_only:
        from sim_exam.tasks import generate_scene

        render(
            generate_scene(args.task, 1, 0), frames, references, args.output, args.spp
        )
    for name, entry in compare(frames, directory, args.output).items():
        print(name, json.dumps(entry))


if __name__ == "__main__":
    main()
