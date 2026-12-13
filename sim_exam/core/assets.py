"""Asset geometry: primitives, repository meshes and textured visuals.

An asset is a dict with ``size``, ``color``, ``mass``, ``pool`` and lists of
``visual`` and ``collision`` parts. Optional ``texture`` is
``{"image": <PNG>, "normal_map": <optional PNG>}`` with UVs from
``uv_axes``/``uv_scale``/``uv_offset``. Mesh and image paths are relative to
the asset root (``sim_exam.paths.asset_path``).

Capsules use full bounding dimensions: ``size = [diameter, diameter, length]``.
Their local Z length includes both hemispherical ends.
"""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from sim_exam.paths import asset_path, asset_root

COLORS = ["#d6534d", "#e5b84b", "#479778", "#538cc9", "#9971ba", "#e18c51"]


@lru_cache(maxsize=1)
@lru_cache(maxsize=512)
def _geometry_mesh(serialized, mesh_root):
    part = json.loads(serialized)
    kind = part["shape"]
    if kind == "mesh":
        path = asset_path(part["path"])
        if part.get("preserve_material_groups"):
            loaded = trimesh.load(path, force="scene", process=False)
            vertices, faces, uvs, face_materials, materials = [], [], [], [], []
            preserve_normals = bool(part.get("preserve_vertex_normals"))
            normals = []
            offset = 0
            for node in loaded.graph.nodes_geometry:
                pose, name = loaded.graph[node]
                component = loaded.geometry[name].copy(include_cache=preserve_normals)
                component.apply_transform(pose)
                vertices.append(component.vertices)
                if preserve_normals:
                    normals.append(component.vertex_normals)
                faces.append(component.faces + offset)
                uvs.append(component.visual.uv)
                face_materials.extend([len(materials)] * len(component.faces))
                materials.append(component.visual.material)
                offset += len(component.vertices)
            mesh = trimesh.Trimesh(
                vertices=np.vstack(vertices),
                faces=np.vstack(faces),
                vertex_normals=np.vstack(normals) if preserve_normals else None,
                process=False,
            )
            mesh.visual = trimesh.visual.texture.TextureVisuals(
                uv=np.vstack(uvs),
                face_materials=np.asarray(face_materials),
                material=trimesh.visual.material.MultiMaterial(materials),
            )
        elif part.get("preserve_vertex_normals"):
            # force="mesh" concatenates a Scene and drops imported normals,
            # causing UV seams to become visible shading seams on packages.
            loaded = trimesh.load(path, force="scene", process=False)
            nodes = list(loaded.graph.nodes_geometry)
            if len(nodes) != 1:
                raise ValueError("Authored vertex normals require a single mesh node")
            transform, geometry = loaded.graph[nodes[0]]
            mesh = loaded.geometry[geometry].copy(include_cache=True)
            mesh.apply_transform(transform)
        else:
            mesh = trimesh.load(path, force="mesh")
        if part.get("drop_degenerate_faces"):
            # Scanned meshes can carry zero-area slivers without a normal.
            mesh.update_faces(mesh.nondegenerate_faces(height=1e-9))
            mesh.remove_unreferenced_vertices()
    elif kind == "convex":
        mesh = trimesh.Trimesh(
            vertices=part["vertices"], faces=part["faces"], process=False
        )
    elif kind == "annulus":
        mesh = trimesh.creation.annulus(
            r_min=part["inner_radius"],
            r_max=part["outer_radius"],
            height=part["height"],
            sections=part.get("segments", 64),
        )
    elif kind == "thread":
        mesh = thread_mesh(part)
    elif kind == "plane":
        width, length = part["size"][:2]
        mesh = trimesh.Trimesh(
            vertices=[
                [-width / 2, -length / 2, 0],
                [width / 2, -length / 2, 0],
                [width / 2, length / 2, 0],
                [-width / 2, length / 2, 0],
            ],
            faces=[[0, 1, 2], [0, 2, 3]],
            process=False,
        )
    elif kind == "box":
        mesh = trimesh.creation.box(extents=part["size"])
    elif kind == "cylinder":
        mesh = trimesh.creation.cylinder(
            radius=part["size"][0] / 2, height=part["size"][2], sections=48
        )
    elif kind == "capsule":
        mesh = trimesh.creation.capsule(
            radius=part["size"][0] / 2,
            height=part["size"][2] - part["size"][0],
        )
    elif kind == "cone":
        mesh = trimesh.creation.cone(
            radius=part["size"][0] / 2, height=part["size"][2], sections=32
        )
        mesh.apply_translation([0, 0, -part["size"][2] / 2])
    elif kind == "sphere":
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=part["size"][0] / 2)
    else:
        raise ValueError(f"Unknown geometry: {kind}")
    if "scale" in part:
        mesh.apply_scale(part["scale"])
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat(
        part.get("quaternion", [0, 0, 0, 1])
    ).as_matrix()
    transform[:3, 3] = part.get("position", [0, 0, 0])
    mesh.apply_transform(transform)
    return mesh


def thread_mesh(part):
    """Right-handed trapezoidal screw thread about +z, centred on the origin.

    ``kind`` is ``external`` (a stud: solid core with a raised helix) or
    ``internal`` (a socket: a ring of ``outer_radius`` with the helix on its
    bore). ``major_radius`` is the stud's crest radius, or the bore radius of
    a socket; the helix is ``depth`` high, repeats every ``pitch`` and its
    flat crest takes ``crest`` of the pitch. The helix fades in over
    ``lead_in`` from the ``lead_in_end`` (``low`` or ``high`` z) so the first
    turn can start; ``pilot`` leaves that much of the end smooth before it.
    ``starts`` helices side by side advance ``starts * pitch`` per turn. A
    stud and a socket with the same pitch and starts mesh when the socket's
    ``major_radius`` exceeds the stud's by the radial clearance.
    """
    pitch, major, depth = part["pitch"], part["major_radius"], part["depth"]
    length = part["length"]
    internal = part["kind"] == "internal"
    if part["kind"] not in {"external", "internal"}:
        raise ValueError("thread kind must be external or internal")
    segments = part.get("segments", 96)
    rows = int(round(length / part.get("axial_step", 0.00025))) + 1
    z = np.linspace(-length / 2, length / 2, rows)
    theta = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    theta, z = np.meshgrid(theta, z)
    # Each of the ``starts`` helices repeats every ``pitch``, so one turn
    # advances ``starts * pitch``; with several, the first contact is spread
    # around the bore instead of pushing the stud to one side. The socket's
    # helix is half a pitch out of phase: its crests fill the stud's roots.
    phase = np.mod(
        z / pitch
        - part.get("starts", 1) * theta / (2 * np.pi)
        + (0.5 if internal else 0.0),
        1,
    )
    flank = part.get("flank", 0.2)
    profile = np.clip(
        (part.get("crest", 0.25) / 2 + flank - np.abs(phase - 0.5)) / flank, 0, 1
    )
    from_end = (
        z + length / 2 if part.get("lead_in_end", "low") == "low" else length / 2 - z
    )
    # A pilot is a smooth length before the helix starts: it centres the stud
    # in the bore before the first turn has to catch.
    from_end = from_end - part.get("pilot", 0.0)
    profile = profile * np.clip(from_end / part.get("lead_in", pitch), 0, 1)
    radius = major - depth * profile if internal else major - depth + depth * profile

    def surface(r):
        return np.stack([r * np.cos(theta), r * np.sin(theta), z], -1).reshape(-1, 3)

    index = np.arange(segments)
    following = (index + 1) % segments
    lower = (np.arange(rows - 1)[:, None] * segments + index).ravel()
    lower_next = (np.arange(rows - 1)[:, None] * segments + following).ravel()
    wall = np.concatenate(
        [
            np.column_stack([lower, lower_next, lower_next + segments]),
            np.column_stack([lower, lower_next + segments, lower + segments]),
        ]
    )
    top = (rows - 1) * segments
    if internal:
        vertices = np.vstack(
            [surface(radius), surface(np.full_like(radius, part["outer_radius"]))]
        )
        outer = rows * segments
        faces = np.vstack(
            [
                wall[:, ::-1],
                wall + outer,
                np.column_stack([index, following, outer + following]),
                np.column_stack([index, outer + following, outer + index]),
                np.column_stack([top + following, top + index, outer + top + index]),
                np.column_stack(
                    [top + following, outer + top + index, outer + top + following]
                ),
            ]
        )
    else:
        vertices = np.vstack(
            [surface(radius), [[0, 0, -length / 2], [0, 0, length / 2]]]
        )
        centre = rows * segments
        faces = np.vstack(
            [
                wall,
                np.column_stack([np.full(segments, centre), following, index]),
                np.column_stack(
                    [np.full(segments, centre + 1), top + index, top + following]
                ),
            ]
        )
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    if not mesh.is_watertight or mesh.volume <= 0:
        raise ValueError("thread parameters do not give a closed solid")
    return mesh


def geometry_mesh(part):
    mesh_root = str(asset_root().resolve()) if part["shape"] == "mesh" else None
    return _geometry_mesh(json.dumps(part, sort_keys=True), mesh_root).copy(
        include_cache=bool(part.get("preserve_vertex_normals"))
    )


def _asset_image(path):
    from PIL import Image

    if isinstance(path, dict):
        from sim_exam.core.image_recipe import recipe_image

        return recipe_image(path)

    with Image.open(asset_path(path)) as image:
        return image.convert("RGB")


def texture_images(asset):
    """Base-colour and optional normal-map images for a textured asset."""
    texture = asset["texture"]
    normal = texture.get("normal_map")
    return _asset_image(texture["image"]), _asset_image(normal) if normal else None


def texture_mesh(mesh, texture, uv):
    """Apply an authored PBR texture set and per-vertex material coordinates."""
    image, normal = texture_images({"texture": texture})
    uv = np.asarray(uv, float).copy()
    if uv.shape != (len(mesh.vertices), 2) or not np.isfinite(uv).all():
        raise ValueError("Texture UVs must be finite Nx2 coordinates")
    uv[:, 1] = 1 - uv[:, 1]
    packed = texture.get("metallic_roughness")
    mesh.visual = trimesh.visual.texture.TextureVisuals(
        uv=uv,
        material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=image,
            normalTexture=normal,
            metallicRoughnessTexture=_asset_image(packed) if packed else None,
            baseColorFactor=[255, 255, 255, 255],
            roughnessFactor=texture.get("roughness", 0.8),
            metallicFactor=0,
        ),
    )
    mesh.metadata["preserve_material"] = True
    return mesh


def box_texture_mesh(mesh, texture):
    """Metric face projection without collapsing the UVs of vertical faces.

    The grain follows one local axis. Coplanar parts share coordinates, while
    UV seams duplicate vertices without changing positions or crease normals.
    """
    projection = texture["projection"]
    tile = np.asarray(projection["tile_m"], float)
    if tile.shape != (2,) or not np.isfinite(tile).all() or np.any(tile <= 0):
        raise ValueError("Box texture tile_m must contain two positive metre values")
    # This projection replaces the old material entirely. Carrying imported
    # textures through smooth_shade would repack them for every split component.
    geometry = trimesh.Trimesh(
        vertices=mesh.vertices.copy(),
        faces=mesh.faces.copy(),
        vertex_normals=mesh.vertex_normals.copy(),
        process=False,
    )
    mesh = trimesh.graph.smooth_shade(geometry)
    grain = int(projection["grain_axis"])
    if grain not in (0, 1, 2):
        raise ValueError("Box texture grain_axis must be 0, 1 or 2")
    center = mesh.bounds.mean(axis=0)
    triangles = mesh.triangles - center
    dominant = np.abs(mesh.face_normals).argmax(axis=1)
    uv = np.empty((len(mesh.faces), 3, 2))
    for axis in range(3):
        axes = [a for a in range(3) if a != axis]
        if grain in axes:
            axes = [a for a in axes if a != grain] + [grain]
        selected = dominant == axis
        uv[selected] = triangles[selected][:, :, axes] / tile
    uv += np.asarray(projection.get("offset", [0.5, 0.5]))
    expanded = trimesh.Trimesh(
        vertices=mesh.triangles.reshape(-1, 3),
        faces=np.arange(len(mesh.faces) * 3).reshape(-1, 3),
        vertex_normals=mesh.vertex_normals[mesh.faces].reshape(-1, 3),
        process=False,
    )
    return texture_mesh(expanded, texture, uv.reshape(-1, 2))


def with_color_overlays(mesh, overlays):
    """Append flat-colour visual parts as extra material groups of a textured mesh.

    Overlays (``overlay: true``, with ``color``) are visual-only markings such
    as decals; they never enter an asset's collision list.
    """
    material = mesh.visual.material
    if isinstance(material, trimesh.visual.material.MultiMaterial):
        materials = list(material.materials)
        face_materials = list(mesh.visual.face_materials)
    else:
        materials, face_materials = [material], [0] * len(mesh.faces)
    uv = mesh.visual.uv
    vertices, faces = [mesh.vertices], [mesh.faces]
    uvs = [uv if uv is not None else np.zeros((len(mesh.vertices), 2))]
    offset = len(mesh.vertices)
    for part in overlays:
        component = geometry_mesh(part)
        rgb = np.array([int(part["color"][i : i + 2], 16) for i in (1, 3, 5)]) / 255
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        face_materials += [len(materials)] * len(component.faces)
        materials.append(
            trimesh.visual.material.PBRMaterial(
                name=part.get("name", f"overlay_{len(materials)}"),
                baseColorFactor=[*linear.tolist(), 1.0],
                roughnessFactor=part.get("roughness", 0.6),
                metallicFactor=0.0,
            )
        )
        vertices.append(component.vertices)
        faces.append(component.faces + offset)
        uvs.append(np.zeros((len(component.vertices), 2)))
        offset += len(component.vertices)
    result = trimesh.Trimesh(
        vertices=np.vstack(vertices), faces=np.vstack(faces), process=False
    )
    result.visual = trimesh.visual.texture.TextureVisuals(
        uv=np.vstack(uvs),
        face_materials=np.asarray(face_materials),
        material=trimesh.visual.material.MultiMaterial(materials),
    )
    result.metadata.update(mesh.metadata)
    return result


def visual_mesh(asset):
    if asset.get("surface_material"):
        material = asset["surface_material"]
        mesh = trimesh.util.concatenate(
            [geometry_mesh(part) for part in asset["visual"]]
        )
        rgb = np.array([int(asset["color"][i : i + 2], 16) for i in (1, 3, 5)]) / 255
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        factor = [*linear.tolist(), 1.0]
        mesh.visual = trimesh.visual.texture.TextureVisuals(
            uv=np.zeros((len(mesh.vertices), 2)),
            material=trimesh.visual.material.PBRMaterial(
                baseColorFactor=factor,
                roughnessFactor=material["roughness"],
                metallicFactor=material["metallic"],
            ),
        )
        mesh.metadata.update(preserve_material=True, base_color_factor=factor)
        return mesh
    meshes = []
    for part in asset["visual"]:
        component = geometry_mesh(part)
        if asset.get("texture", {}).get("projection", {}).get(
            "mode"
        ) == "box" and part.get("preserve_material"):
            if len(asset["visual"]) != 1:
                raise ValueError("Preserved box-projection visual must be one mesh")
            return box_texture_mesh(component, asset["texture"])
        if part.get("preserve_material"):
            overlays = [p for p in asset["visual"] if p is not part]
            if component.visual.kind != "texture" or not all(
                p.get("overlay") for p in overlays
            ):
                raise ValueError(
                    "Preserved PBR visual must be one textured mesh plus overlays"
                )
            if overlays:
                component = with_color_overlays(component, overlays)
            component.metadata["preserve_material"] = True
            if part.get("preserve_vertex_normals") and part.get(
                "preserve_material_groups"
            ):
                component.metadata["preserve_vertex_normals"] = True
            component.metadata["provenance"] = asset.get("provenance", {})
            component.metadata["material_extensions"] = asset.get(
                "material_extensions", {}
            )
            component.metadata["material_extensions_by_name"] = asset.get(
                "material_extensions_by_name", {}
            )
            return component
        color = part.get("color", asset["color"])
        component.visual.face_colors = [
            *[int(color[i : i + 2], 16) for i in (1, 3, 5)],
            255,
        ]
        meshes.append(component)
    mesh = trimesh.util.concatenate(meshes)
    if isinstance(asset.get("provenance"), dict):
        mesh.metadata["provenance"] = asset["provenance"]
    if "texture" in asset:
        if asset["texture"].get("projection", {}).get("mode") == "box":
            return box_texture_mesh(mesh, asset["texture"])
        if "texture_uv" in asset:
            return texture_mesh(mesh, asset["texture"], asset["texture_uv"])
        image, normal = texture_images(asset)
        uv = mesh.vertices[:, asset.get("uv_axes", [0, 1])] * np.array(
            asset.get("uv_scale", [1 / asset["size"][0], -1 / asset["size"][1]])
        ) + asset.get("uv_offset", [0.5, 0.5])
        # Trimesh uses bottom-left UVs and flips V when writing glTF; texture
        # descriptors use image coordinates (top-left).
        uv[:, 1] = 1 - uv[:, 1]
        mesh.visual = trimesh.visual.texture.TextureVisuals(
            uv=uv,
            material=trimesh.visual.material.PBRMaterial(
                baseColorTexture=image,
                normalTexture=normal,
                baseColorFactor=[255, 255, 255, 255],
                roughnessFactor=0.8,
                metallicFactor=0,
            ),
        )
        return mesh
    rgb = [int(asset["color"][i : i + 2], 16) for i in (1, 3, 5)]
    if not any("color" in part for part in asset["visual"]):
        mesh.visual.face_colors = [*rgb, 255]
    return mesh


def apply_material_extensions(mesh, tree):
    """Preserve extensions and authored float factors through the GLB exporter."""
    factor = mesh.metadata.get("base_color_factor")
    if factor is not None:
        # Trimesh stores material colors as bytes. Keep the original linear
        # floats so dark palette colors are not quantized a second time.
        for material in tree.get("materials", []):
            material.setdefault("pbrMetallicRoughness", {})["baseColorFactor"] = factor
    extensions = mesh.metadata.get("material_extensions", {})
    if extensions:
        for material in tree.get("materials", []):
            material.setdefault("extensions", {}).update(extensions)
        tree["extensionsUsed"] = sorted(
            set(tree.get("extensionsUsed", [])) | set(extensions)
        )

    by_name = mesh.metadata.get("material_extensions_by_name", {})
    for material in tree.get("materials", []):
        selected = by_name.get(material.get("name"), {})
        if selected:
            material.setdefault("extensions", {}).update(selected)
            tree["extensionsUsed"] = sorted(
                set(tree.get("extensionsUsed", [])) | set(selected)
            )


def material_export_scene(mesh):
    """Trimesh GLB writes one material per mesh; split authored material groups."""
    if not isinstance(mesh.visual.material, trimesh.visual.material.MultiMaterial):
        return mesh
    scene = trimesh.Scene()
    preserve_normals = bool(mesh.metadata.get("preserve_vertex_normals"))
    normals = mesh.vertex_normals.copy() if preserve_normals else None
    for index, material in enumerate(mesh.visual.material.materials):
        selected = mesh.visual.face_materials == index
        part = mesh.copy(include_cache=preserve_normals)
        part.update_faces(selected)
        if not len(part.faces):
            continue
        part.remove_unreferenced_vertices()
        if preserve_normals:
            used = np.unique(mesh.faces[selected])
            part.vertex_normals = normals[used]
        part.visual.material = material
        scene.add_geometry(part)
    return scene
