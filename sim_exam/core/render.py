"""Goal reference images: deterministic CPU orthographic rendering.

Each goal lists ``views`` (orthographic cameras); ``render_reference`` draws
the goal's ``targets`` (or ``reference_objects``) with a z-buffer and Lambert
shading, and caches the PNG by content hash. No GPU is required.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from sim_exam.core.assets import texture_images, visual_mesh
from sim_exam.core.scene import Scene, canonical_hash
from sim_exam.io import atomic_bytes

LIGHT_DIRECTION = np.array([-0.3, -0.4, 1.0])
LIGHT_DIRECTION /= np.linalg.norm(LIGHT_DIRECTION)


def save_png(image, path):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    atomic_bytes(path, stream.getvalue())


def render_sphere(canvas, depth, instance, asset, camera, scale, light):
    """Exact orthographic sphere depth and normals, including mutual occlusion."""
    height, width = depth.shape
    radius = asset["particle_radius"]
    center = (np.asarray(instance["position"]) - camera[:3, 3]) @ camera[:3, :3]
    pixel = center[:2] * scale + [width / 2, height / 2]
    low = np.maximum(np.floor(pixel - radius * scale).astype(int), [0, 0])
    high = np.minimum(
        np.ceil(pixel + radius * scale).astype(int), [width - 1, height - 1]
    )
    if np.any(high < low):
        return
    yy, xx = np.mgrid[low[1] : high[1] + 1, low[0] : high[0] + 1]
    x, y = (xx + 0.5 - pixel[0]) / scale, (yy + 0.5 - pixel[1]) / scale
    squared = x * x + y * y
    front = np.sqrt(np.maximum(0, radius**2 - squared))
    z = center[2] - front
    previous = depth[low[1] : high[1] + 1, low[0] : high[0] + 1]
    visible = (squared <= radius**2) & (z > 0) & (z < previous)
    normal = np.stack([x, y, -front], axis=-1) @ camera[:3, :3].T / radius
    rgb = np.array([int(asset["color"][i : i + 2], 16) / 255 for i in [1, 3, 5]])
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    shaded = linear * (0.45 + 0.55 * np.maximum(0, normal @ light))[..., None]
    srgb = np.where(
        shaded <= 0.0031308, shaded * 12.92, 1.055 * shaded ** (1 / 2.4) - 0.055
    )
    region = canvas[low[1] : high[1] + 1, low[0] : high[0] + 1]
    region[visible] = np.uint8(np.clip(srgb[visible], 0, 1) * 255)
    previous[visible] = z[visible]


def render_reference(scene: Scene, variant: int, view_index: int, destination: Path):
    goal = scene.goals[variant]
    view = goal["views"][view_index]
    diagram = None
    if view.get("image"):
        from sim_exam.core.assets import _asset_image

        diagram = _asset_image(view["image"])
    fingerprint = canonical_hash(
        {
            "renderer": "cpu-zbuffer-v8",
            "assets": scene.assets,
            "goal": goal,
            "view": view,
            "diagram_pixels": hashlib.sha256(diagram.tobytes()).hexdigest()
            if diagram is not None
            else None,
        }
    )
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f"{fingerprint}.png"
    if path.exists():
        return path
    width, height = view["width"], view["height"]
    if diagram is not None:
        image = diagram
        image.thumbnail((width, height))
        canvas_image = Image.new("RGB", (width, height), "#f4eee3")
        canvas_image.paste(
            image, ((width - image.width) // 2, (height - image.height) // 2)
        )
        save_png(canvas_image, path)
        return path
    rgb = [int(view["background"][i : i + 2], 16) for i in (1, 3, 5)]
    canvas = np.empty((height, width, 3), np.uint8)
    canvas[:] = rgb
    depth = np.full((height, width), np.inf)
    owners = (
        np.full((height, width), -1, dtype=np.int32)
        if view.get("visibility_audit")
        else None
    )
    camera = np.asarray(view["camera_to_world"])
    light_direction = np.array(
        view.get("light_direction", LIGHT_DIRECTION), dtype=float
    )
    light_direction /= np.linalg.norm(light_direction)
    scale = width / view["orthographic_width"]
    instances = goal.get("reference_objects", goal["targets"])
    if "target_indices" in view:
        instances = [instances[i] for i in view["target_indices"]]
    for instance_index, instance in enumerate(instances):
        asset = scene.assets[instance["asset_id"]]
        if "particle_radius" in asset:
            old_depth = depth.copy() if owners is not None else None
            render_sphere(
                canvas, depth, instance, asset, camera, scale, light_direction
            )
            if owners is not None:
                owners[depth < old_depth] = instance_index
            continue
        mesh = visual_mesh(asset)
        texture = normal_texture = None
        if "texture" in asset:
            image, normal = texture_images(asset)
            texture = np.asarray(image, dtype=float) / 255
            if normal is not None:
                normal_texture = np.asarray(normal, dtype=float) / 127.5 - 1
        rotation = Rotation.from_quat(instance["quaternion"])
        world = rotation.apply(mesh.vertices) + instance["position"]
        points = (world - camera[:3, 3]) @ camera[:3, :3]
        pixels = points[:, :2] * scale + [width / 2, height / 2]
        normals = rotation.apply(mesh.face_normals)
        base_color = np.array(
            [int(asset["color"][i : i + 2], 16) / 255 for i in (1, 3, 5)], float
        )
        linear = np.where(
            base_color <= 0.04045,
            base_color / 12.92,
            ((base_color + 0.055) / 1.055) ** 2.4,
        )
        shaded = (
            linear[None, :]
            * (0.45 + 0.55 * np.maximum(0, normals @ light_direction))[:, None]
        )
        srgb = np.where(
            shaded <= 0.0031308, shaded * 12.92, 1.055 * shaded ** (1 / 2.4) - 0.055
        )
        colors = (np.clip(srgb, 0, 1) * 255).astype(np.uint8)
        if (
            texture is None
            and mesh.visual.kind != "texture"
            and any("color" in part for part in asset["visual"])
        ):
            rgb = np.asarray(mesh.visual.face_colors[:, :3], dtype=float) / 255
            linear = np.where(
                rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4
            )
            shaded = (
                linear
                * (0.45 + 0.55 * np.maximum(0, normals @ light_direction))[:, None]
            )
            srgb = np.where(
                shaded <= 0.0031308, shaded * 12.92, 1.055 * shaded ** (1 / 2.4) - 0.055
            )
            colors = (np.clip(srgb, 0, 1) * 255).astype(np.uint8)
        for face_index, face in enumerate(mesh.faces):
            tri = pixels[face]
            z = points[face, 2]
            if z.min() <= 0:
                continue
            low = np.maximum(np.floor(tri.min(axis=0)).astype(int), [0, 0])
            high = np.minimum(
                np.ceil(tri.max(axis=0)).astype(int), [width - 1, height - 1]
            )
            if np.any(high < low):
                continue
            a, b, c = tri
            den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(den) < 1e-9:
                continue
            yy, xx = np.mgrid[low[1] : high[1] + 1, low[0] : high[0] + 1]
            xx, yy = xx + 0.5, yy + 0.5
            w0 = ((b[1] - c[1]) * (xx - c[0]) + (c[0] - b[0]) * (yy - c[1])) / den
            w1 = ((c[1] - a[1]) * (xx - c[0]) + (a[0] - c[0]) * (yy - c[1])) / den
            w2 = 1 - w0 - w1
            fragment_z = w0 * z[0] + w1 * z[1] + w2 * z[2]
            previous = depth[low[1] : high[1] + 1, low[0] : high[0] + 1]
            visible = (w0 >= 0) & (w1 >= 0) & (w2 >= 0) & (fragment_z < previous)
            previous[visible] = fragment_z[visible]
            if owners is not None:
                owner_region = owners[low[1] : high[1] + 1, low[0] : high[0] + 1]
                owner_region[visible] = instance_index
            region = canvas[low[1] : high[1] + 1, low[0] : high[0] + 1]
            if texture is None:
                region[visible] = colors[face_index]
            else:
                uv = mesh.visual.uv[face]
                coords = (
                    w0[..., None] * uv[0]
                    + w1[..., None] * uv[1]
                    + w2[..., None] * uv[2]
                )
                ix = np.clip(
                    np.rint(coords[..., 0] * (texture.shape[1] - 1)).astype(int),
                    0,
                    texture.shape[1] - 1,
                )
                iy = np.clip(
                    np.rint((1 - coords[..., 1]) * (texture.shape[0] - 1)).astype(int),
                    0,
                    texture.shape[0] - 1,
                )
                rgb = texture[iy, ix]
                lin = np.where(
                    rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4
                )
                light = 0.45 + 0.55 * max(
                    0, float(normals[face_index] @ light_direction)
                )
                if normal_texture is not None:
                    delta_uv = uv[1:] - uv[0]
                    # Match glTF's image-row V direction and normal-map basis.
                    delta_uv[:, 1] *= -1
                    determinant = np.linalg.det(delta_uv)
                    if abs(determinant) > 1e-10:
                        edges = world[face[1:]] - world[face[0]]
                        tangent = (
                            delta_uv[1, 1] * edges[0] - delta_uv[0, 1] * edges[1]
                        ) / determinant
                        bitangent = (
                            -delta_uv[1, 0] * edges[0] + delta_uv[0, 0] * edges[1]
                        ) / determinant
                        tangent /= np.linalg.norm(tangent)
                        bitangent /= np.linalg.norm(bitangent)
                        mapped = normal_texture[iy, ix]
                        normal = (
                            mapped[..., 0, None] * tangent
                            + mapped[..., 1, None] * bitangent
                            + mapped[..., 2, None] * normals[face_index]
                        )
                        normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
                        light = (0.45 + 0.55 * np.maximum(0, normal @ light_direction))[
                            ..., None
                        ]
                lin *= light
                shaded = np.where(
                    lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055
                )
                region[visible] = (np.clip(shaded[visible], 0, 1) * 255).astype(
                    np.uint8
                )
    image = Image.fromarray(canvas)
    save_png(image, path)
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "hash": fingerprint,
                "view": view,
                "scene_hash": scene.scene_hash,
                "goal_hash": canonical_hash(goal),
                "material": "flat color / Lambert",
                "ambient": 0.45,
                "directional": 0.55,
                "light_direction": light_direction.tolist(),
                **(
                    {
                        "visible_pixels": {
                            instance["body"]: int(np.count_nonzero(owners == index))
                            for index, instance in enumerate(instances)
                        }
                    }
                    if owners is not None
                    else {}
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return path
