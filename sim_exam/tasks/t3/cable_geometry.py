"""Flat IGES jacket geometry shared by preview, physics and measured rendering.

The source's ``Kabel`` section is a stadium (flat faces and semicircular edges),
8.8 x 2.5 mm, rather than a round cord. Three particle lanes resolve its width;
their measured separation and orientation drive the rendered section.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.tasks.t3 import geometry

LANE_COUNT = 3


def specification():
    return dict(geometry.plug_manifest()["cable"])


def root_section(spec, *, stand_off=0.0):
    root = np.asarray(spec["root_local_m"], float)
    half = (spec["width_m"] - spec["thickness_m"]) / 2
    points = np.tile(root, (LANE_COUNT, 1))
    points[:, 0] += stand_off
    points[:, 1] += np.linspace(-half, half, LANE_COUNT)
    return points


def rest_sections(plug, table_z, spec, end_plug):
    """Authored initial material coordinates, never recomputed from replay poses."""
    return connected_sections(plug, end_plug, table_z, spec)


def connected_sections(plug, end_plug, table_z, spec):
    """Length-preserving slack layout between two specified connector exits.

    This only authors initial/goal illustrations. Physics consumes the saved
    rest coordinates; it never steers particles onto this curve during a run.
    """
    from scipy.optimize import brentq

    rotations = [Rotation.from_quat(p["quaternion"]) for p in (plug, end_plug)]
    root, tip = [
        np.asarray(p["position"]) + r.apply(spec["root_local_m"])
        for p, r in zip((plug, end_plug), rotations, strict=True)
    ]
    directions = [r.apply([1, 0, 0]) for r in rotations]
    length = spec["flexible_length_m"]
    radius = spec["thickness_m"] / 2
    stand_off = radius + 0.00025
    count = spec["section_count"]
    u = np.linspace(0, 1, 1001)[:, None]
    # Keep slack toward the shared workspace on either side. The old -Y
    # bow sent a swapped right-side cable beyond the outer table edge.
    bow_sign = -1 if root[1] + tip[1] >= 0 else 1

    def bezier(a, b, c, d):
        return (
            (1 - u) ** 3 * a
            + 3 * (1 - u) ** 2 * u * b
            + 3 * (1 - u) * u**2 * c
            + u**3 * d
        )

    def smooth(t):
        t = np.clip(t, 0, 1)
        return t * t * (3 - 2 * t)

    def curve(depth):
        middle = np.array(
            [
                (root[0] + tip[0]) / 2,
                (min(root[1], tip[1]) if bow_sign < 0 else max(root[1], tip[1]))
                + bow_sign * depth,
                table_z,
            ]
        )
        points = np.vstack(
            [
                bezier(
                    root, root + directions[0] * 0.08, middle - [0.10, 0, 0], middle
                ),
                bezier(middle, middle + [0.10, 0, 0], tip + directions[1] * 0.08, tip)[
                    1:
                ],
            ]
        )
        planar_arc = np.r_[
            0, np.cumsum(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1))
        ]
        floor = table_z + radius + 0.0001
        points[:, 2] = (
            floor
            + (root[2] - floor) * (1 - smooth(planar_arc / 0.08))
            + (tip[2] - floor) * (1 - smooth((planar_arc[-1] - planar_arc) / 0.08))
        )
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        return points, arc

    depth = brentq(lambda d: curve(d)[1][-1] - length, 0.005, length)
    points, arc = curve(depth)
    samples = np.linspace(stand_off, length - stand_off, count)
    centers = np.column_stack([np.interp(samples, arc, points[:, k]) for k in range(3)])
    tangent = np.gradient(centers, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    widths = np.cross([0, 0, 1], tangent)
    widths /= np.linalg.norm(widths, axis=1, keepdims=True)
    angles = []
    for i, wanted in [
        (0, rotations[0].apply([0, 1, 0])),
        (-1, rotations[1].apply([0, -1, 0])),
    ]:
        angles.append(
            np.arctan2(
                np.dot(tangent[i], np.cross(widths[i], wanted)),
                np.dot(widths[i], wanted),
            )
        )
    twist = angles[0] * (1 - smooth((samples - stand_off) / 0.06)) + angles[1] * (
        1 - smooth((length - stand_off - samples) / 0.06)
    )
    widths = Rotation.from_rotvec(tangent * twist[:, None]).apply(widths)
    half = (spec["width_m"] - spec["thickness_m"]) / 2
    return (
        centers[:, None]
        + widths[:, None] * np.linspace(-half, half, LANE_COUNT)[None, :, None]
    )


def ribbon_surface(sections, thickness, *, edge_samples=9):
    """Sweep a closed stadium through measured cross sections without pose edits."""
    sections = np.asarray(sections, float)
    if sections.ndim != 3 or sections.shape[1:] != (LANE_COUNT, 3):
        raise ValueError("Flat cable needs [sections, three lanes, xyz]")
    if len(sections) < 2 or not np.isfinite(sections).all():
        raise ValueError("Flat cable needs at least two finite sections")
    center = sections.mean(axis=1)
    tangent = np.gradient(center, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    width = sections[:, -1] - sections[:, 0]
    width -= np.sum(width * tangent, axis=1, keepdims=True) * tangent
    half = np.linalg.norm(width, axis=1) / 2
    width /= np.maximum(2 * half[:, None], 1e-12)
    normal = np.cross(tangent, width)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    angles = np.r_[
        np.linspace(-np.pi / 2, np.pi / 2, edge_samples),
        np.linspace(np.pi / 2, 3 * np.pi / 2, edge_samples),
    ]
    signs = np.repeat([1, -1], edge_samples)
    radius = thickness / 2
    u = half[:, None] * signs + radius * np.cos(angles)
    v = radius * np.sin(angles)
    vertices = (
        center[:, None]
        + u[:, :, None] * width[:, None]
        + v[None, :, None] * normal[:, None]
    )
    normals = (
        np.cos(angles)[None, :, None] * width[:, None]
        + np.sin(angles)[None, :, None] * normal[:, None]
    )
    sides = len(angles)
    faces = []
    for i in range(len(center) - 1):
        for j in range(sides):
            a, b = i * sides + j, i * sides + (j + 1) % sides
            faces.extend([[a, b, a + sides], [b, b + sides, a + sides]])
    # Separate cap vertices preserve the sharp cut at the free end.
    vertices = vertices.reshape(-1, 3)
    normals = normals.reshape(-1, 3)
    for index, sign in [(0, -1), (len(center) - 1, 1)]:
        start = len(vertices)
        ring = vertices[index * sides : (index + 1) * sides]
        vertices = np.vstack([vertices, center[index], ring])
        normals = np.vstack([normals, np.tile(sign * tangent[index], (sides + 1, 1))])
        for j in range(sides):
            face = [start, start + 1 + j, start + 1 + (j + 1) % sides]
            faces.append(face if sign > 0 else face[::-1])
    return (
        vertices.astype(np.float32),
        np.asarray(faces, np.uint32),
        normals.astype(np.float32),
    )


def snapshot_surface(snapshot):
    """Both the attached root and the free material are recorded in each frame."""
    sections = np.asarray(snapshot["section_positions"], float)
    root = np.asarray(snapshot["root_positions"], float)
    if "tip_positions" not in snapshot:
        raise ValueError("Two-ended cable requires measured tip positions")
    tip = np.asarray(snapshot["tip_positions"], float)
    return ribbon_surface(
        np.concatenate([root[None], sections, tip[None]]), snapshot["thickness_m"]
    )


def ribbon_uvs(section_count, length, spec, *, edge_samples=9):
    """Material coordinates stay fixed while the measured geometry bends."""
    radius = spec["thickness_m"] / 2
    flat = spec["width_m"] - spec["thickness_m"]
    arc = np.linspace(0, np.pi * radius, edge_samples)
    around = np.r_[arc, np.pi * radius + flat + arc]
    perimeter = 2 * (np.pi * radius + flat)
    u = np.linspace(0, length / 0.16, section_count)
    v = around / perimeter
    uv = np.stack(np.meshgrid(u, v, indexing="ij"), axis=-1).reshape(-1, 2)
    # Caps get the adjacent material coordinates; no artificial painted end.
    return np.vstack(
        [uv, [u[0], 0.5], uv[: len(v)], [u[-1], 0.5], uv[-len(v) :]]
    ).astype(np.float32)


def jacket_texture(spec):
    directory = spec["material_directory"]
    return {
        "image": f"{directory}/basecolor.png",
        "normal_map": f"{directory}/normal.png",
        "metallic_roughness": f"{directory}/metallic-roughness.png",
        "roughness": 1.0,
    }


def preview_geometry(plug, table_z, spec, end_plug):
    sections = rest_sections(plug, table_z, spec, end_plug)
    rotation = Rotation.from_quat(plug["quaternion"])
    root = rotation.apply(root_section(spec)) + plug["position"]
    # The far connector faces away from the cable; its lane order is reversed.
    tail_rotation = Rotation.from_quat(end_plug["quaternion"])
    tail_position = np.asarray(end_plug["position"])
    tip = tail_rotation.apply(root_section(spec)[::-1]) + tail_position
    vertices, faces, _ = ribbon_surface(
        np.concatenate([root[None], sections, tip[None]]), spec["thickness_m"]
    )
    return sections, root, tip, tail_position, tail_rotation, vertices, faces


def preview_asset(identity, sections, vertices, faces, spec):
    from sim_exam.core.scene import primitive_asset

    return primitive_asset(
        identity,
        np.ptp(vertices, axis=0).tolist(),
        "#" + "".join(f"{c:02x}" for c in spec["color_srgb"]),
        mass=0,
        collision=[],
        bounds=[vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()],
        visual=[
            {"shape": "convex", "vertices": vertices.tolist(), "faces": faces.tolist()}
        ],
        texture=jacket_texture(spec),
        texture_uv=ribbon_uvs(
            len(sections) + 2, spec["flexible_length_m"], spec
        ).tolist(),
        preserve_material=True,
    )


def add_preview(scene, plug, end_plug):
    from sim_exam.core.scene import add_body

    spec = specification()
    spec["flexible_length_m"] = scene.metadata["network_link"]["flexible_length_m"]
    spec["section_count"] = round(spec["flexible_length_m"] / 0.005) + 1
    sections, root, tip, tail_position, tail_rotation, vertices, faces = (
        preview_geometry(plug, scene.metadata["cable_rest_z"], spec, end_plug)
    )
    asset = preview_asset("f2-flat-cable-preview", sections, vertices, faces, spec)
    add_body(
        scene,
        "flat_cable_preview",
        asset,
        [0, 0, 0],
        static=True,
        tags=["initial_state_only"],
    )
    description = {
        "id": "soft_cable",
        "kind": "xpbd_flat_ribbon",
        "revision": 4,
        **spec,
        "section_count": len(sections),
        "lanes": LANE_COUNT,
        "rest_sections": sections.tolist(),
        "preview_body": "flat_cable_preview",
        "end_body": "cable_end_plug",
        "end_fixed": True,
    }
    scene.mechanisms.append(description)
    scene.metadata["soft_cable"] = description.copy()


def add_goal_preview(scene, goal):
    """Authored goal illustration only; never used as simulated evidence."""
    spec = scene.metadata["soft_cable"]
    end_plug = next(b for b in scene.bodies if b["id"] == spec["end_body"])
    sections, root, tip, position, rotation, vertices, faces = preview_geometry(
        goal["targets"][0], scene.metadata["cable_rest_z"], spec, end_plug
    )
    asset = preview_asset(
        f"f2-flat-cable-{goal['id']}", sections, vertices, faces, spec
    )
    scene.assets[asset["id"]] = asset
    goal["targets"].extend(
        [
            {
                "body": "flat_cable_preview",
                "asset_id": asset["id"],
                "position": [0, 0, 0],
                "quaternion": [0, 0, 0, 1],
                "visual_only": True,
            },
            {
                "body": "cable_end_plug",
                "asset_id": goal["targets"][0]["asset_id"],
                "position": position.tolist(),
                "quaternion": rotation.as_quat().tolist(),
                "visual_only": True,
            },
        ]
    )
    target = goal["targets"][0]
    rotation = (
        Rotation.from_quat(target["quaternion"])
        * Rotation.from_quat(geometry.PLUG_IN_JACK_ROTATION).inv()
    )
    socket = next(b for b in scene.bodies if b["id"] == "socket")
    goal["targets"].append(
        {
            "body": "socket",
            "asset_id": socket["asset_id"],
            "position": (
                np.asarray(target["position"])
                - rotation.apply(
                    np.asarray(target["port_offset"]) + [geometry.MATED_X, 0, 0]
                )
            ).tolist(),
            "quaternion": rotation.as_quat().tolist(),
            "visual_only": True,
        }
    )
