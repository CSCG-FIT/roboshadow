"""Detailed CAD/photograph appearance for the existing station body frames.

Every task, R1-R9 included, wears the real-replay appearance profile
(``PROFILE``): the photographed table wood, the lights, tonemapping and
ceiling emitters fitted to the real booth, and the wrist camera housing finish.
It changes visual meshes and the offline lighting only, never physics.
"""

import copy
import json
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.asset_files import file_sha256
from sim_exam.core.scene import add_body, primitive_asset
from sim_exam.paths import asset_root

DIRECTORY = "station/appearance"
PROFILE = f"{DIRECTORY}/real-replay/profile.json"
FOAM_PADS = "robot/piper/foam-pads-v100/manifest.json"


def _asset_digest(relative):
    digest = file_sha256(relative)
    if digest is None:
        raise FileNotFoundError(asset_root() / relative)
    return digest


@lru_cache(maxsize=1)
def official_piper_visuals():
    manifest = json.loads(
        (asset_root() / "robot/piper/official-photo-v2/manifest.json").read_text()
    )
    return {
        name: {
            "parts": [
                {"path": part["path"], "sha256": part["sha256"]}
                for part in link["parts"]
            ]
        }
        for name, link in manifest["links"].items()
    }


@lru_cache(maxsize=1)
def appearance_profile():
    """The real-replay appearance profile (see the module docstring)."""
    return json.loads((asset_root() / PROFILE).read_text())


def wrist_hardware(side):
    """Visual meshes of ``side``'s wrist camera, mount and cable on ``link6``.

    The profile's camera housing is the station mesh with the fitted finish.
    """
    return (
        appearance_profile()["wrist_cameras"][side],
        f"{DIRECTORY}/{side}_wrist_mount.glb",
        f"{DIRECTORY}/{side}_wrist_cable.glb",
    )


@lru_cache(maxsize=1)
def hardware_rig():
    """Station hardware meshes' collision parts and mounts (``rig-manifest.json``)."""
    return json.loads((asset_root() / f"{DIRECTORY}/rig-manifest.json").read_text())


def hardware_collision(name, mount=np.eye(4)):
    """Collision parts of hardware mesh ``name``, moved by ``mount`` like its visual."""
    path = f"{DIRECTORY}/{name}.glb"
    digest = _asset_digest(path)
    parts = []
    for part in hardware_rig()[name]["collision"]:
        part = {**copy.deepcopy(part), "source_mesh": path, "source_sha256": digest}
        if "position" in part:
            part["position"] = (
                mount[:3, :3] @ part["position"] + mount[:3, 3]
            ).tolist()
            part["quaternion"] = (
                (
                    Rotation.from_matrix(mount[:3, :3])
                    * Rotation.from_quat(part["quaternion"])
                )
                .as_quat()
                .tolist()
            )
        parts.append(part)
    return parts


def wrist_hardware_collision(side, mount):
    """Collision parts of ``side``'s wrist camera, mount and cable on ``link6``."""
    return [
        part
        for kind in ("camera", "mount", "cable")
        for part in hardware_collision(f"{side}_wrist_{kind}", mount)
    ]


def visual_asset(asset, filename, path=None):
    path = path or f"{DIRECTORY}/{filename}.glb"
    asset["visual"] = [
        {
            "shape": "mesh",
            "path": path,
            "preserve_material": True,
            "mesh_sha256": _asset_digest(path),
        }
    ]
    asset["preserve_material"] = True
    return asset


def add_station_appearance(scene, top_housing=None):
    """``top_housing``: where the top camera's housing sits, if not on its view."""
    from sim_exam.core.station import real_rig, station_layout

    layout = station_layout()
    profile = appearance_profile()
    rig = hardware_rig()
    real = real_rig()
    sponge = json.loads((asset_root() / FOAM_PADS).read_text())
    contact = real["finger_contact"]

    visual_asset(scene.assets["table"], "table", profile["table"])
    for name in ["mount_plate", "column"]:
        visual_asset(scene.assets[name], name)
    for robot in scene.robots:
        side = robot["id"]
        # The V100 collision fingertips stand proud of the finger joint
        # planes; the black sponge drawn over them has no collision.
        robot["finger_pad_total_thickness_m"] = contact["total_thickness_m"]
        robot["finger_pad_contact_faces"] = copy.deepcopy(contact["contact_faces"])
        robot["visual_overrides"] = copy.deepcopy(official_piper_visuals())
        robot["visual_overrides"].update(
            copy.deepcopy(real["robots"][side]["visual_overrides"])
        )
        for link, pad in sponge["links"].items():
            robot["visual_overrides"][link]["parts"].append(
                copy.deepcopy(pad["visual"])
            )
        # The wrist hardware meshes are authored on the hand-eye prior mount;
        # move them with the camera onto its finger-fitted mount.
        camera = next(c for c in scene.cameras if c["id"] == side)
        mount = np.asarray(camera["mount_transform"]) @ np.linalg.inv(
            rig[f"{side}_wrist_camera"]["mount_transform"]
        )
        for path in wrist_hardware(side):
            robot["visual_overrides"]["link6"]["parts"].append(
                {
                    "path": path,
                    "sha256": _asset_digest(path),
                    "transform": mount.tolist(),
                }
            )
        robot["collision_additions"] = {"link6": wrist_hardware_collision(side, mount)}

    def decoration(name, mesh, size, xyz, quaternion=(0, 0, 0, 1)):
        collision = (
            hardware_collision(mesh)
            if name in {"top_camera_housing", "top_camera_bracket"}
            else []
        )
        asset = primitive_asset(name, size, "#555555", collision=collision)
        visual_asset(asset, mesh)
        add_body(
            scene,
            name,
            asset,
            xyz,
            quaternion=quaternion,
            static=True,
            tags=["station"] if collision else ["station", "visual_only"],
        )

    column = next(b for b in scene.bodies if b["id"] == "column")
    foot_position = np.asarray(column["position"]) - [
        0,
        0,
        layout["column"]["size_m"][2] / 2,
    ]
    foot_position += layout["column_foot"]["offset_from_column_bottom_m"]
    decoration(
        "column_foot",
        "column_foot",
        layout["column_foot"]["size_m"],
        foot_position.tolist(),
    )
    top = np.asarray(
        top_housing
        or next(c for c in scene.cameras if c["id"] == "top")["camera_to_world"]
    )
    housing_quaternion = Rotation.from_matrix(top[:3, :3]).as_quat().tolist()
    decoration(
        "top_camera_housing",
        "top_camera",
        rig["top_camera"]["size_m"],
        top[:3, 3].tolist(),
        housing_quaternion,
    )
    decoration(
        "top_camera_bracket",
        "top_camera_bracket",
        rig["top_camera_bracket"]["size_m"],
        top[:3, 3].tolist(),
        housing_quaternion,
    )
    decoration("station_cables", "station_cables", [0.30, 0.48, 0.85], [0, 0, 0])
    table = next(b for b in scene.bodies if b["id"] == "table")
    decoration(
        "table_underframe",
        "table_underframe",
        [1.2, 1.6, 0.74],
        [0, table["position"][1], 0],
    )
    # The real cell is closed in black cloth on every side and above; any gap
    # shows the renderer's sky in the wrist cameras. Each panel's cloth spans
    # 2.8 m across and z -0.78..1.8 m; the ceiling lies on top of the walls,
    # above the light emitters (<= 1.75 m).
    for name, x in [("back", 1.11), ("front", -1.15)]:
        decoration(f"curtain_{name}", "curtain", [0.1, 2.8, 2.58], [x, 0, 0])
    for side, y, angle in [("left", 1.15, 90), ("right", -1.15, -90)]:
        decoration(
            f"curtain_{side}",
            "curtain",
            [0.1, 2.8, 2.58],
            [0.25, y, 0],
            Rotation.from_euler("z", angle, degrees=True).as_quat().tolist(),
        )
    # Cloth normal up, its 2.58 m span along x: covers x -1.30..1.28.
    decoration(
        "curtain_top",
        "curtain",
        [0.1, 2.8, 2.58],
        [0.5, 0, 1.82],
        Rotation.from_euler("y", -90, degrees=True).as_quat().tolist(),
    )
    scene.metadata["station_appearance"] = {
        "source": f"{DIRECTORY}/manifest.json",
        "screen": "black",
        "physics": "Shared station colliders plus calibrated camera cases and decomposed rigid mounts; cables, decorative CAD detail and curtains are visual-only",
        "robot_visuals": "Official Piper arm DAE, revision f6642ce0d7872c686f29c99e9e10cd23d1d49313; V100 flange, gripper and fingers of the real rig (real-rig.json)",
        "robot_reflection_profile": "robot/piper/official-photo-v2/manifest.json; qualitative single-photo match, not measured BRDF",
        "robot_collision_qualification": "Real-rig V100 convex parts; camera and mount collision additions fixed to link6 on the finger-fitted mounts",
        "finger_pads": {
            "manifest": FOAM_PADS,
            "physical_model": sponge["physical_model"],
            "appearance_model": sponge["appearance_model"],
        },
        "appearance_profile": PROFILE,
    }
    scene.metadata["offline_project"] = booth_project()
    scene.metadata["offline_world_meshes"] = list(profile["world_meshes"])


def booth_project():
    """Offline project with the lights and tonemapping fitted to the real booth."""
    from sim_exam.core.vulkan import studio_project

    profile = appearance_profile()
    project = studio_project()
    project.update(
        lights=copy.deepcopy(profile["lights"]),
        tonemapping=copy.deepcopy(profile["tonemapping"]),
    )
    return project
