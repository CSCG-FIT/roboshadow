"""Bake large PBR instructional panels for each current B4 geometry template.

These are authored reference illustrations, never execution evidence. Runtime
random colors and mirrored directions remain visible on the actual puzzle.
"""

import argparse
import copy
import io

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from sim_exam.core.asset_files import referenced_asset_files
from sim_exam.core.assets import geometry_mesh
from sim_exam.core.render import save_png
from sim_exam.core.scene import Scene, add_body, canonical_hash, primitive_asset
from sim_exam.core.station import TABLE_TOP_Z
from sim_exam.core.vulkan import (
    EXPORTER_VERSION,
    Z_TO_Y,
    OfflineSceneRenderer,
    studio_project,
)
from sim_exam.io import atomic_bytes, atomic_json
from sim_exam.paths import asset_path, asset_release, cache_root
from sim_exam.tasks import generate_scene
from sim_exam.tasks.common.object_geometry import PALETTE
from sim_exam.tasks.common.wood_appearance import apply_wood_appearance
from sim_exam.tasks.p4.common import LAYOUT, mat_asset
from sim_exam.tasks.p4.instructions import STEPS, expected_keys, reference_key
from sim_exam.tasks.p4.luban import COLORS

SIZE = 1024
HEADER = 128
PHOTO_HEIGHT = SIZE - HEADER - 44
GAP = 16
ROOT = "tasks/b4/instructions"


def geometry_digest(source):
    bodies = [
        body
        for body in source.bodies
        if {"puzzle_fixture", "puzzle_piece", "puzzle_part"} & set(body["tags"])
    ]
    assets = {body["asset_id"]: source.assets[body["asset_id"]] for body in bodies}
    return canonical_hash(
        {"bodies": bodies, "assets": assets, "files": referenced_asset_files(assets)}
    )


def canonical_reference(source):
    """Remove episode translation and color noise from reference photography.

    Physical geometry and every signed motion remain exactly the same. This
    lets matching later panels share a photograph across opposite turn cues.
    """
    source = copy.deepcopy(source)
    anchor = next(body for body in source.bodies if "puzzle_fixture" in body["tags"])
    shift = np.array([*anchor["position"][:2], TABLE_TOP_Z])
    meta = source.metadata
    for body in source.bodies:
        if {"puzzle_fixture", "puzzle_piece", "puzzle_part"} & set(body["tags"]):
            body["position"] = np.round(
                np.asarray(body["position"]) - shift, 12
            ).tolist()
    for name in ("plate_top_z", "body_top_z"):
        if name in source.metadata:
            source.metadata[name] -= shift[2]
    if "assembly_center" in source.metadata:
        source.metadata["assembly_center"] = (
            np.asarray(source.metadata["assembly_center"]) - shift
        ).tolist()
    if "window_xy" in meta:
        meta["window_xy"] = (np.asarray(meta["window_xy"]) - shift[:2]).tolist()
    if "pin_route_xy" in meta:
        meta["pin_route_xy"] = (np.asarray(meta["pin_route_xy"]) - shift[:2]).tolist()
    if "mouth_x" in meta:
        meta["mouth_x"] -= shift[0]
    if meta.get("puzzle") in ("keyhole_pin", "gated_keyhole"):
        # The nominal start, a travel back from the window, with the pin's
        # yaw along the slide (the round pin has no visible yaw).
        peg = next(body for body in source.bodies if body["id"] == "peg")
        start = (
            np.asarray(meta["pin_route_xy"][0])
            if "pin_route_xy" in meta
            else np.asarray(meta["window_xy"])
            - meta["travel_m"] * np.asarray(meta["slide_direction"][:2])
        )
        peg["position"][:2] = start.tolist()
        peg["quaternion"] = (
            Rotation.from_euler("z", meta["slide_yaw_rad"]).as_quat().tolist()
        )
    if meta.get("puzzle") == "bayonet_peg":
        slot = source.metadata["slot_yaw_rad"]
        delta = (slot - source.metadata["peg_yaw_rad"] + np.pi / 2) % np.pi - np.pi / 2
        yaw = slot - np.sign(delta) * np.deg2rad(75)
        peg = next(body for body in source.bodies if body["id"] == "peg")
        peg["position"][:2] = [0.0, 0.0]
        peg["quaternion"] = Rotation.from_euler("z", yaw).as_quat().tolist()
        source.metadata["peg_yaw_rad"] = float(yaw)
    return source


def examples(only=None, level=None, family=None):
    """One canonical source scene per card key, found by scanning seeds."""
    found = {}
    levels = (
        (int(only[1]),)
        if only is not None
        else ((level,) if level is not None else (1, 2, 3))
    )
    for level in levels:
        needed = 2 if level == 3 else len(expected_keys(level, family))
        count = 0
        for seed in range(4096):
            scene = generate_scene("P4", level, seed, split="test", variant=0)
            if (
                family is not None
                and scene.config["randomization"].get("family") != family
            ):
                continue
            identity = reference_key(scene)
            if only is not None:
                if identity == only:
                    return {identity: canonical_reference(scene)}
                continue
            if identity not in found:
                found[identity] = canonical_reference(scene)
                count += 1
            if count == needed:
                break
        else:
            if only is None:
                raise ValueError(f"Incomplete B4 L{level} direction coverage")
    if only is not None:
        raise ValueError(f"No B4 scene has card key {only}")
    return found


def vertices(scene, poses, name):
    body = next(b for b in scene.bodies if b["id"] == name)
    asset = scene.assets[body["asset_id"]]
    v = np.concatenate([geometry_mesh(p).vertices for p in asset["collision"]])
    p = poses[name]
    return Rotation.from_quat(p[3:]).apply(v) + p[:3]


def raised(source, poses, body, plate_top):
    """``poses`` with ``body`` raised 30 mm clear of the plate."""
    lifted = copy.deepcopy(poses)
    lifted[body][2] += plate_top - vertices(source, poses, body)[:, 2].min() + 0.03
    return lifted


def panels(source):
    base = {
        b["id"]: [*b["position"], *b["quaternion"]]
        for b in source.bodies
        if {"puzzle_fixture", "puzzle_piece", "puzzle_part"} & set(b["tags"])
    }
    meta = source.metadata
    puzzle = meta.get("puzzle")
    if puzzle == "bayonet_peg":
        aligned = copy.deepcopy(base)
        aligned["peg"][:2] = base["lock_base"][:2]
        aligned["peg"][3:] = (
            Rotation.from_euler("z", meta["slot_yaw_rad"]).as_quat().tolist()
        )
        lifted = raised(source, aligned, "peg", meta["plate_top_z"])
        placed = {"peg": [0, 0, 0.006, *aligned["peg"][3:]]}
        return [
            ("TURN", base, "peg", "turn"),
            ("ALIGN", aligned, "peg", "align"),
            ("LIFT", lifted, "peg", "up"),
            ("PLACE", placed, "peg", "down"),
        ]
    if puzzle in ("keyhole_pin", "gated_keyhole"):
        opened = copy.deepcopy(base)
        if puzzle == "gated_keyhole":
            opened["slider"][:3] = (
                np.array(base["slider"][:3])
                + np.array(meta["slider_direction"]) * meta["slider_travel_m"]
            ).tolist()
        slid = copy.deepcopy(opened)
        slid["peg"][:2] = meta["window_xy"]
        lifted = raised(source, slid, "peg", meta["plate_top_z"])
        placed = {"peg": [0, 0, 0.006, *base["peg"][3:]]}
        first = (
            [("SLIDE", slid, "peg", "slide"), ("ALIGN", slid, "peg", "align")]
            if puzzle == "keyhole_pin"
            else [
                ("PUSH GATE", opened, "slider", "push"),
                ("SLIDE", slid, "peg", "slide"),
            ]
        )
        return [
            *first,
            ("LIFT", lifted, "peg", "up"),
            ("PLACE", placed, "peg", "down"),
        ]
    if puzzle in ("drawer_bar", "catch_drawer"):
        opened = copy.deepcopy(base)
        if puzzle == "catch_drawer":
            opened["latch"][3:] = (
                (
                    Rotation.from_euler("z", meta["latch_swing_sign"] * np.pi / 2)
                    * Rotation.from_quat(base["latch"][3:])
                )
                .as_quat()
                .tolist()
            )
        pulled = copy.deepcopy(opened)
        pulled["key_bar"][:3] = (
            np.array(pulled["key_bar"][:3])
            + np.array(meta["exit_direction"]) * meta["exit_distance_m"]
        ).tolist()
        lifted = copy.deepcopy(pulled)
        lifted["key_bar"][2] += 0.04
        bar = next(b for b in source.bodies if b["id"] == "key_bar")
        height = source.assets[bar["asset_id"]]["size"][2]
        placed = {"key_bar": [0, 0, height / 2, 0, 0, 0, 1]}
        first = (
            ("GRASP", base, "key_bar", "down")
            if puzzle == "drawer_bar"
            else ("TURN", opened, "latch", "turn")
        )
        return [
            first,
            ("PULL", pulled, "key_bar", "pull"),
            ("LIFT", lifted, "key_bar", "up"),
            ("PLACE", placed, "key_bar", "down"),
        ]
    if source.level == 2:
        opened = copy.deepcopy(base)
        opened["latch"][3:] = (
            Rotation.from_euler("z", meta["latch_swing_sign"] * np.pi / 2)
            .as_quat()
            .tolist()
        )
        slid = copy.deepcopy(opened)
        slid["slider"][:3] = (
            np.array(slid["slider"][:3])
            + np.array(meta["slider_direction"]) * meta["slider_travel_m"]
        ).tolist()
        pulled = copy.deepcopy(slid)
        pulled["key_bar"][:3] = (
            np.array(pulled["key_bar"][:3])
            + np.array(meta["exit_direction"]) * meta["exit_distance_m"]
        ).tolist()
        placed = {"key_bar": [0, 0, 0.0125, 0, 0, 0, 1]}
        return [
            ("TURN", opened, "latch", "turn"),
            (
                "SLIDE",
                slid,
                "slider",
                "right" if meta["slider_direction"][0] > 0 else "left",
            ),
            (
                "PULL",
                pulled,
                "key_bar",
                "right" if meta["exit_direction"][1] > 0 else "left",
            ),
            ("PLACE", placed, "key_bar", "down"),
        ]
    result = []
    current = copy.deepcopy(base)
    for index, (name, direction, pull, lift) in enumerate(meta["design"]["sequence"]):
        body = f"burr_{name}"
        shown = copy.deepcopy(current)
        axis = "xyz".index(direction[-1])
        shown[body][axis] += (-1 if direction[0] == "-" else 1) * (
            max(pull, lift) * meta["unit_m"] + 0.035
        )
        result.append(
            (
                f"{'LIFT' if direction == '+z' else 'PULL'} {LAYOUT['part_labels_en'][name]}",
                shown,
                body,
                "up"
                if direction == "+z"
                else "left"
                if direction.startswith("-")
                else "right",
            )
        )
        del current[body]
        if index in (2, 5):
            removed = meta["design"]["sequence"][: index + 1]
            placed = {
                f"burr_{n}": [
                    i % 3 * 0.10,
                    i // 3 * 0.16,
                    0.075,
                    *base[f"burr_{n}"][3:],
                ]
                for i, (n, *_) in enumerate(removed)
            }
            result.append(
                ("PLACE PARTS" if index == 2 else "ALL PARTS OUT", placed, None, None)
            )
    return result


def world_guides(source, scene, poses, title, active):
    """Reference annotations in world metres, never guessed image directions."""
    if active is None:
        return []
    action = title.split(". ", 1)[-1]
    body = next(body for body in scene.bodies if body["id"] == active)
    asset = scene.assets[body["asset_id"]]
    pose = poses[active]
    rotation = Rotation.from_quat(pose[3:])
    origin = np.asarray(pose[:3], float)
    bounds = vertices(scene, poses, active)
    guides = []
    puzzle = source.metadata.get("puzzle")
    if action.startswith("PLACE"):
        sx, sy = (
            asset["collision"][0]["size"][:2] if active == "peg" else asset["size"][:2]
        )
        # The arrow is beside the body and ends on the real felt plane, near
        # its front corner. Any stable location inside this mat is valid.
        target = np.array([origin[0], origin[1], 0.0008]) + rotation.apply(
            [-sx / 2 - 0.012, -sy / 2 - 0.008, 0]
        )
        guides.append(
            {
                "meaning": "lower vertically onto the actual felt support plane",
                "points": [(target + [0, 0, 0.070]).tolist(), target.tolist()],
                "arrow": True,
            }
        )
        return guides
    if puzzle == "keyhole_pin" and action == "ALIGN":
        base = next(body for body in scene.bodies if body["id"] == "lock_base")
        fixture = scene.assets[base["asset_id"]]
        base_pose = poses["lock_base"]
        turn = Rotation.from_quat(base_pose[3:])
        half = fixture["window_size_m"] / 2
        z = fixture["plate_top_m"] + 0.0008
        corners = [[-half, -half], [half, -half], [half, half], [-half, half]]
        for a, b in zip(corners, corners[1:] + corners[:1]):
            points = turn.apply([[*a, z], [*b, z]]) + base_pose[:3]
            guides.append(
                {
                    "meaning": "actual edge of the keyhole window",
                    "points": points.tolist(),
                    "arrow": False,
                }
            )
        return guides
    if puzzle == "keyhole_pin" and action == "SLIDE":
        route = np.asarray(source.metadata["pin_route_xy"])
        z = source.metadata["plate_top_z"] + 0.0008
        for a, b in zip(route, route[1:]):
            guides.append(
                {
                    "meaning": "follow the real slot through its next corner",
                    "points": [[*a.tolist(), z], [*b.tolist(), z]],
                    "displacement": [*(b - a).tolist(), 0.0],
                    "arrow": True,
                }
            )
        return guides
    if action == "GRASP":
        site = asset["grasp_sites"][0]
        point = origin + rotation.apply(site["position"])
        guides.append(
            {
                "meaning": "descend onto the actual grasp site",
                "points": [
                    (point + [0, 0, 0.080]).tolist(),
                    (point + [0, 0, 0.018]).tolist(),
                ],
                "arrow": True,
            }
        )
        return guides
    if puzzle == "bayonet_peg" and action == "ALIGN":
        base = next(body for body in scene.bodies if body["id"] == "lock_base")
        fixture = scene.assets[base["asset_id"]]
        base_pose = poses["lock_base"]
        turn = Rotation.from_quat(base_pose[3:])
        for side in (-1, 1):
            points = (
                turn.apply(
                    [
                        [
                            -fixture["slot_length_m"] / 2,
                            side * fixture["slot_width_m"] / 2,
                            fixture["plate_top_m"] + 0.0008,
                        ],
                        [
                            fixture["slot_length_m"] / 2,
                            side * fixture["slot_width_m"] / 2,
                            fixture["plate_top_m"] + 0.0008,
                        ],
                    ]
                )
                + base_pose[:3]
            )
            guides.append(
                {
                    "meaning": "actual long edge of the aperture",
                    "points": points.tolist(),
                    "arrow": False,
                }
            )
        return guides
    if action.startswith("TURN"):
        if puzzle == "bayonet_peg":
            theta = float(rotation.as_euler("xyz")[2])
            delta = (
                source.metadata["slot_yaw_rad"] - theta + np.pi / 2
            ) % np.pi - np.pi / 2
            radius = 0.047
            start = theta - np.pi / 2
        else:
            # The arc starts at the knob's authored (closed) world bearing.
            initial = next(b for b in source.bodies if b["id"] == active)
            local = Rotation.from_quat(initial["quaternion"]).apply(
                asset["knob_local_m"]
            )
            theta = float(np.arctan2(local[1], local[0]))
            delta = source.metadata["latch_swing_sign"] * np.pi / 2
            radius = float(np.linalg.norm(local[:2])) + 0.012
            start = theta
        center = origin.copy()
        center[2] = float(bounds[:, 2].max()) + 0.017
        angles = start + np.linspace(0, delta, 49)
        points = center + np.column_stack(
            [radius * np.cos(angles), radius * np.sin(angles), np.zeros(len(angles))]
        )
        guides.append(
            {
                "meaning": "rotation around the real vertical peg/hinge axis",
                "axis_origin": center.tolist(),
                "axis": [0, 0, 1],
                "points": points.tolist(),
                "arrow": True,
            }
        )
        return guides
    if action == "LIFT":
        local = np.concatenate(
            [geometry_mesh(part).vertices for part in asset["collision"]]
        )
        start = origin + rotation.apply([local[:, 0].min() - 0.014, 0, 0.022])
        guides.append(
            {
                "meaning": "extract along world +Z",
                "points": [start.tolist(), (start + [0, 0, 0.044]).tolist()],
                "arrow": True,
            }
        )
        return guides
    original = {
        body["id"]: [*body["position"], *body["quaternion"]] for body in source.bodies
    }
    before = vertices(source, original, active)
    old_center = (before.min(0) + before.max(0)) / 2
    new_center = (bounds.min(0) + bounds.max(0)) / 2
    displacement = new_center - old_center
    if np.linalg.norm(displacement) < 1e-8:
        return guides
    if abs(displacement[2]) > np.linalg.norm(displacement[:2]):
        offset = np.array([0.030, 0.027, 0.0])
    elif active == "peg":
        # A tall pin would hide an arrow at its middle: draw it above the cap.
        offset = np.array([0, 0, bounds[:, 2].max() - old_center[2] + 0.020])
    else:
        offset = np.array([0, 0, 0.030])
    guides.append(
        {
            "meaning": "actual signed mechanism/removal displacement",
            "displacement": displacement.tolist(),
            "points": [
                (old_center + offset + displacement * 0.25).tolist(),
                (old_center + offset + displacement * 0.82).tolist(),
            ],
            "arrow": True,
        }
    )
    return guides


def fitted_camera(points, action):
    direction = np.array(
        [0.4, -0.6, 1.4]
        if action.endswith(("ALIGN", "PUSH GATE"))
        else [1.0, -1.1, 1.15]
    )
    direction /= np.linalg.norm(direction)
    forward = -direction
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    center = (points.min(0) + points.max(0)) / 2
    tan = np.tan(np.deg2rad(42) / 2)
    aspect = SIZE / PHOTO_HEIGHT
    for _ in range(6):
        local = points - center
        depth = local @ forward
        distance = max(
            float(np.max(np.abs(local @ right) / (tan * aspect * 0.94) - depth)),
            float(np.max(np.abs(local @ up) / (tan * 0.94) - depth)),
            float(-depth.min() + 0.03),
        )
        projected_x = (local @ right) / (distance + depth)
        projected_y = (local @ up) / (distance + depth)
        center += right * ((projected_x.min() + projected_x.max()) / 2) * distance
        center += up * ((projected_y.min() + projected_y.max()) / 2) * distance
    local = points - center
    depth = local @ forward
    distance = max(
        float(np.max(np.abs(local @ right) / (tan * aspect * 0.92) - depth)),
        float(np.max(np.abs(local @ up) / (tan * 0.92) - depth)),
        float(-depth.min() + 0.03),
    )
    return center + direction * distance, center, right, up, forward


def draw_world_guides(draw, guides, eye, right, up, forward, photo):
    focal = PHOTO_HEIGHT / (2 * np.tan(np.deg2rad(42) / 2))
    ink = "#177b85"
    pixels = np.asarray(photo).astype(int)
    blue = (pixels[:, :, 2] > pixels[:, :, 0] * 1.3) & (
        pixels[:, :, 2] > pixels[:, :, 1] * 1.1
    )
    for guide in guides:
        vertices_ = np.asarray(guide["points"])
        if not guide["arrow"]:
            vertices_ = np.concatenate(
                [
                    np.linspace(a, b, 100, endpoint=False)
                    for a, b in zip(vertices_, vertices_[1:])
                ]
                + [vertices_[-1:]]
            )
        points = vertices_ - eye
        depth = points @ forward
        xy = np.column_stack(
            [
                SIZE / 2 + focal * (points @ right) / depth,
                HEADER + PHOTO_HEIGHT / 2 - focal * (points @ up) / depth,
            ]
        )
        segments = [[]]
        for point in xy:
            x, y = np.rint(point - [0, HEADER]).astype(int)
            hidden = (
                not guide["arrow"]
                and blue[
                    max(0, y - 1) : min(PHOTO_HEIGHT, y + 2),
                    max(0, x - 1) : min(SIZE, x + 2),
                ].all()
            )
            if hidden:
                if segments[-1]:
                    segments.append([])
            else:
                segments[-1].append(tuple(point))
        for line in segments:
            if len(line) < 2:
                continue
            draw.line(line, fill="#fffdf5", width=9, joint="curve")
            draw.line(line, fill=ink, width=5, joint="curve")
        if guide["arrow"]:
            tip = xy[-1]
            tangent = xy[-1] - xy[-2]
            tangent /= np.linalg.norm(tangent)
            normal = np.array([-tangent[1], tangent[0]])
            outer = [
                tuple(tip + tangent * 8),
                tuple(tip - tangent * 26 + normal * 20),
                tuple(tip - tangent * 26 - normal * 20),
            ]
            inner = [
                tuple(tip + tangent * 3),
                tuple(tip - tangent * 22 + normal * 14),
                tuple(tip - tangent * 22 - normal * 14),
            ]
            draw.polygon(outer, fill="#fffdf5")
            draw.polygon(inner, fill=ink)


def render_panel(source, title, poses, active, arrow, destination):
    scene = Scene("P4", source.level, source.seed, "test", "Authored instruction", {})
    colors = {"peg": "blue", "latch": "yellow", "slider": "green", "key_bar": "red"}
    for body in source.bodies:
        if body["id"] not in poses:
            continue
        asset = copy.deepcopy(source.assets[body["asset_id"]])
        color = colors.get(body["id"], COLORS.get(body["id"].removeprefix("burr_")))
        if color is not None:
            asset["color"] = PALETTE[color]
            asset["color_name"] = color
            apply_wood_appearance(asset, color, finish="stain")
        pose = poses[body["id"]]
        add_body(scene, body["id"], asset, pose[:3], quaternion=pose[3:], static=True)
    points = np.concatenate([vertices(scene, poses, b["id"]) for b in scene.bodies])
    guides = world_guides(source, scene, poses, title, active)
    if guides:
        points = np.concatenate(
            [points, *[np.asarray(guide["points"]) for guide in guides]]
        )
    lo, hi = points.min(0), points.max(0)
    floor = 0.0 if source.level < 3 and "PLACE" in title else lo[2]
    add_body(
        scene,
        "surface",
        primitive_asset(
            "instruction-surface",
            [5, 5, 0.01],
            "#f4eee3",
        ),
        [0, 0, floor - (0.010 if "PLACE" in title or "ALL PARTS" in title else 0.005)],
        static=True,
    )
    if "PLACE" in title or "ALL PARTS" in title:
        add_body(
            scene,
            "felt",
            mat_asset("left"),
            [*(lo[:2] + hi[:2]) / 2, floor - 0.002],
            static=True,
        )
    eye, center, right, up, forward = fitted_camera(points, title)
    project = studio_project()
    for light, strength, radius in zip(
        project["lights"]["assets"], (5.0, 0.65, 0), (0.16, 0.35, 0.3)
    ):
        light.update(intensity=strength, radius=radius)
    for instance, position in zip(
        project["lights"]["instances"],
        ([-0.25, -0.55, 0.85], [0.65, 0.45, 1.1], [0.65, -0.5, 0.45]),
    ):
        instance["translation"] = (Z_TO_Y[:3, :3] @ position).tolist()
    project["renderer"].update(rtxMaxBounces=8, rtxSecondaryRayOffset=0.00002)
    project["tonemapping"]["exposure"] = 1.15
    scene.metadata["offline_project"] = project
    all_poses = {b["id"]: [*b["position"], *b["quaternion"]] for b in scene.bodies}
    photo_key = canonical_hash(
        {
            "bodies": scene.bodies,
            "assets": scene.assets,
            "files": referenced_asset_files(scene.assets),
            "camera": [eye.tolist(), center.tolist(), 42],
            "project": project,
            "spp": 64,
            "size": [SIZE, PHOTO_HEIGHT],
            "exporter": EXPORTER_VERSION,
        }
    )
    photo_path = cache_root() / "b4-instruction-photos" / f"{photo_key}.png"
    local_cached = destination / f"photo-{photo_key}.png"
    if not photo_path.is_file() and local_cached.is_file():
        atomic_bytes(photo_path, local_cached.read_bytes())
    if photo_path.is_file():
        photo = Image.open(photo_path).convert("RGB")
    else:
        with OfflineSceneRenderer(
            scene, tuple(all_poses), destination, width=SIZE, height=PHOTO_HEIGHT
        ) as renderer:
            rgba = renderer.capture(
                all_poses, eye=eye.tolist(), center=center.tolist(), fov=42, spp=64
            )
        photo = Image.fromarray(np.asarray(rgba)[:, :, :3])
        save_png(photo, photo_path)
    panel = Image.new("RGB", (SIZE, SIZE - 44), "#f3f0e8")
    panel.paste(photo, (0, HEADER))
    draw = ImageDraw.Draw(panel)
    font = ImageFont.truetype(str(asset_path("fonts/DejaVuSans.ttf")), 60)
    draw.text((34, HEADER / 2), title, font=font, fill="#163c3d", anchor="lm")
    draw_world_guides(draw, guides, eye, right, up, forward, photo)
    panel.info["reference_guides"] = {
        "title": title,
        "eye": eye.tolist(),
        "center": center.tolist(),
        "fov_deg": 42,
        "guides": guides,
    }
    return panel


def main():
    if asset_release() is not None:
        raise SystemExit("Instruction generation requires an asset development tree")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", help="Rebuild one geometry template/design only")
    parser.add_argument("--level", type=int, choices=(1, 2, 3))
    parser.add_argument(
        "--family",
        choices=("bayonet", "keyhole", "drawer", "lockbox", "gate", "catch"),
        help="Rebuild only one puzzle family",
    )
    parser.add_argument(
        "--missing",
        action="store_true",
        help="Only build keys that have no manifest yet (new families)",
    )
    args = parser.parse_args()
    if args.family is not None and (
        args.level not in (1, 2) or not expected_keys(args.level, args.family)
    ):
        parser.error("--family requires a --level containing that family")
    for identity, source in examples(args.key, args.level, args.family).items():
        if args.key is not None and identity != args.key:
            continue
        if args.missing and asset_path(f"{ROOT}/{identity}/manifest.json").is_file():
            continue
        items = panels(source)
        if source.level < 3:
            titles = [title for title, *_ in items]
            expected = [title for title, _ in STEPS[source.metadata["puzzle"]]]
            if titles != expected:
                raise ValueError(f"{identity}: panels {titles} != {expected}")
        root = asset_path(f"{ROOT}/{identity}")
        records = []
        guide_records = []
        for page_index in range(len(items) // 4):
            canvas = Image.new("RGB", (SIZE * 2 + GAP, SIZE * 2 + GAP), "#f3f0e8")
            for slot, item in enumerate(items[page_index * 4 : page_index * 4 + 4]):
                title, poses, active, arrow = item
                panel = render_panel(
                    source,
                    f"{page_index * 4 + slot + 1}. {title}",
                    poses,
                    active,
                    arrow,
                    cache_root() / f"b4-instructions/{identity}/{page_index}-{slot}",
                )
                guide_records.append(panel.info["reference_guides"])
                canvas.paste(
                    panel.crop((0, 0, SIZE, SIZE - 44)),
                    ((slot % 2) * (SIZE + GAP), (slot // 2) * (SIZE - 44 + GAP)),
                )
            draw = ImageDraw.Draw(canvas)
            font = ImageFont.truetype(str(asset_path("fonts/DejaVuSans.ttf")), 36)
            draw.text(
                (canvas.width // 2, canvas.height - 44),
                "MATCH PIECES BY SHAPE.",
                font=font,
                fill="#163c3d",
                anchor="mm",
            )
            stream = io.BytesIO()
            canvas.save(stream, format="PNG")
            path = root / f"page-{page_index + 1}.png"
            atomic_bytes(path, stream.getvalue())
            records.append(str(path.relative_to(asset_path(ROOT))))
            print(path, flush=True)
        atomic_json(
            root / "manifest.json",
            {
                "kind": "authored_instruction_reference",
                "physics_executed": False,
                "not_execution_evidence": True,
                "source_geometry_hash": geometry_digest(source),
                "reference_guides": guide_records,
                "geometry": source.config["randomization"].get(
                    "structure", source.metadata.get("design")
                ),
                "demonstration": source.goal.get("demonstration"),
                "pages": records,
                "generator": "scripts/assets/prepare-b4-instruction-cards.py",
            },
        )


if __name__ == "__main__":
    main()
