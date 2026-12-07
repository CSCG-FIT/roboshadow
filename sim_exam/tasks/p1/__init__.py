"""P1: builds from wooden bricks with reorientation and structural order."""

from dataclasses import asdict

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.scene import Checkpoint, Scene, add_body, camera_pose
from sim_exam.core.station import TABLE_TOP_Z, add_station, reference_view
from sim_exam.tasks import config
from sim_exam.tasks.common.randomization import assign_slots, record, stream
from sim_exam.tasks.p1.objects import piece
from sim_exam.tasks.p1.scoring import (
    complete,
    placed,
    quality,
    stable,
    turnover_error,
)
from sim_exam.tasks.p1.staging import CATALOG, pose_catalog, sample_position
from sim_exam.tasks.p1.templates import templates

CONFIG = config.load(__file__)
LAYOUT = CONFIG["layout"]
PART_LABELS = LAYOUT["part_labels"]

ORIENTATIONS = {
    "up": Rotation.identity(),
    # Plates lie on their broad face: the scanned thickness (Y) points up.
    "flat": Rotation.from_euler("x", np.pi / 2),
}
PROFILE_KINDS = {"arch", "triangle", "half_cylinder"}
"""Extruded profiles; turned over they lie on an end face."""
STAGING = [tuple(xy) for xy in LAYOUT["staging_lanes_m"]]
"""Staging lanes (x, y) outside the assembly footprint; see task.yaml."""


CARD_SIZE = LAYOUT["goal_card"]["size_m"]
"""Printed goal card (m); placement in task.yaml."""
CARD_POSITION = LAYOUT["goal_card"]["xy_m"]
CARD_YAW = float(np.deg2rad(LAYOUT["goal_card"]["yaw_deg"]))
BUILD_YAW = float(np.deg2rad(LAYOUT["build"]["yaw_deg"]))
"""Builds are authored facing -Y; turned so their front faces the robots (-X)."""
VIEW = LAYOUT["reference_view"]
VIEW_DIRECTION = Rotation.from_euler("z", BUILD_YAW).apply(VIEW["direction"])
VIEW_SIZE = tuple(VIEW["size_px"])


def fitted_view(scene, targets, margin=VIEW["margin"]):
    """Oblique orthographic view whose frame hugs the finished build."""
    corners = []
    for t in targets:
        half = np.asarray(scene.assets[t["asset_id"]]["size"]) / 2
        box = np.array(np.meshgrid(*[[-h, h] for h in half])).reshape(3, -1).T
        corners.append(
            Rotation.from_quat(t["quaternion"]).apply(box) + np.asarray(t["position"])
        )
    corners = np.concatenate(corners)
    middle = (corners.min(0) + corners.max(0)) / 2
    direction = VIEW_DIRECTION / np.linalg.norm(VIEW_DIRECTION)
    pose = np.asarray(camera_pose(middle + direction, middle))
    right, down = pose[:3, 0], pose[:3, 1]
    u, v = (corners - middle) @ right, (corners - middle) @ down
    # Recentre on the projected silhouette rather than the 3D box centre.
    target = middle + right * (u.max() + u.min()) / 2 + down * (v.max() + v.min()) / 2
    width, height = VIEW_SIZE
    extent = max(u.max() - u.min(), (v.max() - v.min()) * width / height)
    return {
        **reference_view(target=target, eye=target + direction),
        "width": width,
        "height": height,
        "orthographic_width": float(extent * margin),
    }


def _vertical_extent(asset, rotation):
    from sim_exam.core.assets import geometry_mesh

    vertices = np.concatenate([geometry_mesh(p).vertices for p in asset["collision"]])
    heights = rotation.apply(vertices)[:, 2]
    return float(heights.min()), float(heights.max())


def _targets(scene, slots, scale, center):
    """World target poses; each height rests on its supports' measured tops."""
    from sim_exam.tasks.p1.mat import THICKNESS

    turn = Rotation.from_euler("z", BUILD_YAW)
    targets, tops = [], {}
    for body, x, y, yaw, orientation, supports, part, *after in slots:
        asset_id = next(b["asset_id"] for b in scene.bodies if b["id"] == body)
        rotation = turn * Rotation.from_euler("z", yaw) * ORIENTATIONS[orientation]
        low, high = _vertical_extent(scene.assets[asset_id], rotation)
        # The bottom layer stands on the printed base mat.
        bottom = max([tops[s] for s in supports], default=THICKNESS)
        tops[body] = bottom + high - low
        offset = turn.apply([x * scale, y * scale, 0])
        targets.append(
            {
                "body": body,
                "asset_id": asset_id,
                "position": (center + offset + [0, 0, bottom - low]).tolist(),
                "quaternion": rotation.as_quat().tolist(),
                "supports": list(supports),
                "after": list(after[0]) if after else [],
                "semantic_part": part,
            }
        )
    return targets


def arm_base_y(scene, y):
    """Lateral base position of the arm on the same side of the table as y."""
    bases = [robot["position"][1] for robot in scene.robots]
    return min(bases, key=lambda base: abs(base - y))


def _staging_rotation(kind, orientation, yaw, turned, side):
    rotation = Rotation.from_euler("z", yaw)
    if not turned:
        return rotation * ORIENTATIONS[orientation]
    if kind == "arch":
        # Standing on a leg's outer face, 60 mm tall on a 30 mm square: a
        # push high on the far leg away from the robots tips it onto both
        # feet. Lying on its face it only slides, because its centre of mass
        # sits towards the crown.
        return rotation * Rotation.from_euler("y", -np.pi / 2)
    if kind in PROFILE_KINDS:
        # Lying on an end face with its top towards -side * Y; pushing the
        # top along +side * Y stands it back upright.
        return rotation * Rotation.from_euler("x", side * np.pi / 2)
    if orientation == "flat":
        # A plate the build lays flat starts standing on its long edge.
        return rotation
    raise ValueError(f"No turned staging pose for {kind} {orientation}")


def draw_shapes(authored, seed, level):
    """Per-seed brick kinds: (group -> kind, pile id -> kind, distractor kinds).

    Each shape group draws one kind for all its pieces, so both builds see
    the same pile. A distractor with alternatives then draws from its kinds
    that the pile does not use, so it never duplicates a build piece.
    """
    rng = stream(seed, "P1", level, "shapes")
    shapes = {name: str(rng.choice(options)) for name, _, options in authored.shapes}
    kinds = {identity: kind for identity, kind, *_ in authored.pile}
    for name, pieces, _ in authored.shapes:
        kinds.update({identity: shapes[name] for identity in pieces})
    distractor_kinds = []
    for options, *_ in authored.distractors:
        if len(options) == 1:
            distractor_kinds.append(options[0])
            continue
        free = [kind for kind in options if kind not in kinds.values()]
        if not free:
            raise ValueError(f"P1 distractor kinds {options} all occur in the pile")
        distractor_kinds.append(str(rng.choice(free)))
    return shapes, kinds, distractor_kinds


def draw_colors(authored, seed, level):
    """Index of the seed's colour scheme (task.yaml ``color_schemes``)."""
    rng = stream(seed, "P1", level, "colors")
    return int(rng.integers(len(authored.color_schemes)))


def catalog_key(identity, kind, default):
    """Staging catalog entry of a pile piece; alternative kinds have their own."""
    return identity if kind == default else f"{identity}:{kind}"


def build(level_config, seed, split, rng):
    level = level_config["level"]
    layout = config.level_layout(CONFIG, level)
    scale = layout["scale"]
    scene = Scene("P1", level, seed, split, level_config["name"], level_config)
    add_station(scene)
    center = np.array([*layout["build"]["center_xy_m"], TABLE_TOP_Z])
    authored = templates(level)
    # A pile piece keeps the pose of the first build that uses it.
    use = {}
    for _, _, slots in authored.builds:
        for body, _, _, yaw, orientation, *_ in slots:
            use.setdefault(body, (yaw, orientation))
    if len(authored.pile) + len(authored.distractors) > len(STAGING):
        raise ValueError("P1 pile does not fit the staging lanes")
    position_rng = stream(seed, "P1", level, "layout")
    orientation_rng = stream(seed, "P1", level, "orientation")
    shapes, kinds, distractor_kinds = draw_shapes(authored, seed, level)
    scheme = draw_colors(authored, seed, level)
    paint = authored.color_schemes[scheme]
    occupied = []
    if level == 1:
        lanes = assign_slots(
            position_rng,
            {
                entry[0]: layout["staging_candidates"]["basic"]
                for entry in authored.pile
            },
        )
        catalog = None
    else:
        lanes = {}
        catalog = pose_catalog()[str(level)]
        scene.metadata["staging_catalog"] = CATALOG
    sampled = {}
    lift = layout["staging_lift_m"]
    for identity, default, color, *_ in authored.pile:
        kind = kinds[identity]
        asset = piece(kind, paint[color], scale, split)
        yaw, orientation = use.get(identity, (0.0, "up"))
        turned = identity in authored.turned
        heading = 0.0 if turned else BUILD_YAW
        if catalog is None:
            x, y = STAGING[lanes[identity]]
            rotation = _staging_rotation(
                kind,
                orientation,
                heading + yaw,
                turned,
                1 if y > arm_base_y(scene, y) else -1,
            )
            xy = sample_position(
                scene, asset, rotation, [x, y], position_rng, layout, occupied
            )
            sampled[identity] = {"xy_m": [x, y], "yaw_rad": 0.0}
        else:
            options = catalog[catalog_key(identity, kind, default)]
            positions = sorted({tuple(option["xy_m"]) for option in options})
            for _ in range(layout["staging_attempts"]):
                x, y = positions[int(position_rng.integers(len(positions)))]
                angles = [
                    option["yaw_rad"] for option in options if option["xy_m"] == [x, y]
                ]
                noise = float(orientation_rng.choice(angles))
                rotation = _staging_rotation(
                    kind,
                    orientation,
                    heading + yaw + noise,
                    turned,
                    1 if y > arm_base_y(scene, y) else -1,
                )
                try:
                    xy = sample_position(
                        scene, asset, rotation, [x, y], position_rng, layout, occupied
                    )
                except ValueError:
                    continue
                sampled[identity] = {"xy_m": [x, y], "yaw_rad": noise}
                break
            else:
                raise ValueError(
                    f"P1 cannot assign a clear verified staging pose for {identity}"
                )
        # Put the lowest real collision point on the table.
        low, _ = _vertical_extent(asset, rotation)
        add_body(
            scene,
            identity,
            asset,
            [*xy, TABLE_TOP_Z - low + lift],
            quaternion=rotation.as_quat().tolist(),
            tags=["construction_piece", "pile"],
        )
    distractor_lanes = []
    for i, (kind, (_, color, size_scale)) in enumerate(
        zip(distractor_kinds, authored.distractors)
    ):
        asset = piece(kind, paint[color], scale, split, size_scale=size_scale)
        rotation = Rotation.identity()
        allowed = layout.get("distractor_lanes")
        for lane in position_rng.permutation(
            len(STAGING) if allowed is None else allowed
        ):
            try:
                xy = sample_position(
                    scene,
                    asset,
                    rotation,
                    STAGING[lane],
                    position_rng,
                    layout,
                    occupied,
                )
            except ValueError:
                continue
            distractor_lanes.append(int(lane))
            break
        else:
            raise ValueError(f"P1 has no clear staging position for distractor {i}")
        low, _ = _vertical_extent(asset, rotation)
        add_body(
            scene,
            f"distractor_{i}",
            asset,
            [*xy, TABLE_TOP_Z - low + lift],
            tags=["construction_piece", "distractor"],
        )
    record(
        scene,
        staging_poses=sampled,
        distractor_lanes=distractor_lanes,
        **({"shapes": shapes} if shapes else {}),
        **(
            {"color_scheme": scheme, "colors": paint}
            if len(authored.color_schemes) > 1
            else {}
        ),
        **(
            {"distractor_kinds": distractor_kinds}
            if any(len(options) > 1 for options, *_ in authored.distractors)
            else {}
        ),
    )
    for identity, name, slots in authored.builds:
        targets = _targets(scene, slots, scale, center)
        depth = {}

        def support_depth(body):
            if body not in depth:
                t = next(t for t in targets if t["body"] == body)
                depth[body] = 1 + max(
                    [support_depth(s) for s in t["supports"]], default=0
                )
            return depth[body]

        raw = {
            t["body"]: (layout["turned_weight"] if t["body"] in authored.turned else 1)
            / support_depth(t["body"])
            for t in targets
        }
        checkpoints = []
        for i, t in enumerate(targets):
            for name_suffix, color_check in [("geometry", False), ("color", True)]:
                checkpoints.append(
                    Checkpoint(
                        f"{t['body']}_{name_suffix}",
                        0.85 * raw[t["body"]] / sum(raw.values()) / 2,
                        "construction_placed",
                        {"target": i, "color": color_check},
                        stage=t["semantic_part"],
                        requires=[
                            f"{p}_geometry" for p in [*t["supports"], *t["after"]]
                        ],
                    )
                )
        checkpoints.append(
            Checkpoint(
                "final_stable",
                0.15,
                "construction_stable",
                {"duration": layout["stable_duration_s"]},
                # Colours too: a build that uses a near-colour distractor is
                # not the pictured build and earns no stability credit.
                requires=[
                    f"{t['body']}_{suffix}"
                    for t in targets
                    for suffix in ["geometry", "color"]
                ],
            )
        )
        used = {t["body"] for t in targets}
        scene.goals.append(
            {
                "id": identity,
                "instruction": layout["instruction"].format(
                    name=name,
                    tolerance_mm=1000 * level_config["tolerance"]["position_m"],
                    tolerance_deg=float(
                        np.rad2deg(level_config["tolerance"]["rotation_rad"])
                    ),
                    stable_s=layout["stable_duration_s"],
                ),
                "targets": targets,
                "reference_body": targets[0]["body"],
                "spare_bodies": [
                    body for body, *_ in authored.pile if body not in used
                ],
                "turnover_bodies": [
                    t["body"]
                    for t in targets
                    if turnover_error(
                        next(
                            b["quaternion"]
                            for b in scene.bodies
                            if b["id"] == t["body"]
                        ),
                        t["quaternion"],
                        scene.assets[t["asset_id"]].get(
                            "orientation_symmetries", [[0, 0, 0, 1]]
                        ),
                    )
                    > level_config["tolerance"]["rotation_rad"]
                ],
                "checkpoints": [
                    {
                        **asdict(c),
                        "label": "Finished build stable"
                        if c.id == "final_stable"
                        else f"{PART_LABELS.get(c.stage, c.stage)} {c.args['target'] + 1} · "
                        + ("colour" if c.args.get("color") else "shape and position"),
                        "description": "After the build is finished, the grippers "
                        "release it and the whole build stays stable for 2 s."
                        if c.id == "final_stable"
                        else (
                            "The block in this place has the colour shown in the "
                            "picture."
                            if c.args.get("color")
                            else "The block has the right shape and size and stands "
                            "in its place relative to the build, as in the picture."
                        ),
                    }
                    for c in checkpoints
                ],
                "quality": {"metric": "construction_quality"},
                "success_conditions": [
                    {"predicate": "construction_complete", "args": {}}
                ],
                "views": [fitted_view(scene, targets)],
                "name": name,
            }
        )
    scene.metadata.update(
        preview_focus=[0.25, 0, 0.06],
        preview_distance=1.8,
        task_revision="P1-v0.6.0",
        brick_set="brick_000-brick_006+procedural",
        scale=scale,
        needs_turnover=sorted(authored.turned),
    )
    from sim_exam.tasks.p1.mat import mat_geometry

    scene.metadata["base_mat"] = mat_geometry(scene)
    return scene


def finalize_scene(scene):
    from sim_exam.tasks.common.goal_cards import add_goal_cards
    from sim_exam.tasks.p1.mat import add_base_mat

    add_goal_cards(
        scene,
        size=CARD_SIZE,
        position=CARD_POSITION,
        yaw=CARD_YAW,
    )
    for goal in scene.goals:
        goal["views"] = [
            {
                "id": "construction_card",
                "diagram": True,
                "image": goal["card_image"],
                "width": 512,
                "height": 512,
            }
        ]
    add_base_mat(scene)
    return scene


TASK = config.definition(
    CONFIG,
    build=build,
    finalize_scene=finalize_scene,
    predicates={
        "construction_placed": placed,
        "construction_stable": stable,
        "construction_complete": complete,
    },
    metrics={"construction_quality": quality},
)
