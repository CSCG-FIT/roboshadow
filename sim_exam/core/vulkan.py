"""Render measured rigid poses with SimOptica (Vulkan PBR path tracer).

This output path owns only visual meshes, materials and lights. It neither
creates a physics environment nor substitutes goal poses for measured poses.
"""

from __future__ import annotations

import atexit
import copy
import importlib
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

from sim_exam import paths
from sim_exam.core.asset_files import referenced_asset_files
from sim_exam.core.assets import (
    apply_material_extensions,
    geometry_mesh,
    material_export_scene,
    visual_mesh,
)
from sim_exam.core.camera_response import response_lut
from sim_exam.core.cameras import robot_visuals
from sim_exam.core.scene import canonical_hash
from sim_exam.core.visual_motion import VisualMotion, render_asset
from sim_exam.io import atomic_bytes

Z_TO_Y = np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float32
)
EXPORTER_VERSION = "vulkan-pbr-v7-linear-surface-material"
DEFAULT_SPP = 4


def lighting_project(project, *, max_bounce_index=1):
    """Own a D1/I4 project without mutating measured scene metadata.

    ``max_bounce_index`` is what the drawn materials need; a project that
    already asks for more bounces keeps its own count.
    """
    project = copy.deepcopy(project)
    renderer = project.setdefault("renderer", {})
    renderer["rtxMaxBounces"] = max(renderer.get("rtxMaxBounces", 1), max_bounce_index)
    renderer["ddgi"] = {"enabled": False}
    return project


def material_bounces(scene):
    """Path bounces the scene's per-frame materials declare (water needs 16).

    A ray through a water body crosses its top and bottom surfaces before it
    reaches the vessel, so one bounce draws clear water black.
    """
    return max(
        [1]
        + [
            asset.get("dynamic_material", {}).get("max_bounces", 1)
            for asset in scene.assets.values()
        ]
    )


def lookat_pose_row_major(eye, center, up):
    """Build a right-handed (+X right, +Y up, -Z forward) row-major 4x4 camera pose."""
    e = np.asarray(eye, dtype=np.float64)
    c = np.asarray(center, dtype=np.float64)
    u = np.asarray(up, dtype=np.float64)
    forward = c - e
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, u)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, forward)
    pose = np.eye(4, dtype=np.float32)
    pose[:3, 0] = right
    pose[:3, 1] = true_up
    pose[:3, 2] = -forward
    pose[:3, 3] = e
    return pose


def pinhole_projection_row_vector(
    fx, fy, cx, cy, width, height, near_clip, far_clip, skew=0.0
):
    """Row-vector Vulkan pinhole projection matrix matching OpenCV intrinsics + skew."""
    w = float(width)
    h = float(height)
    n = max(float(near_clip), 1e-4)
    f = max(float(far_clip), n + 1e-2)
    proj = np.zeros((4, 4), dtype=np.float32)
    proj[0, 0] = 2.0 * float(fx) / w
    proj[1, 0] = -2.0 * float(skew) / w
    proj[2, 0] = 1.0 - 2.0 * float(cx) / w
    proj[1, 1] = -2.0 * float(fy) / h
    proj[2, 1] = 1.0 - 2.0 * float(cy) / h
    proj[2, 2] = -f / (f - n)
    proj[3, 2] = -(f * n) / (f - n)
    proj[2, 3] = -1.0
    return proj


def mesh_cache_key(asset, appearance=None):
    """A same-path replacement of a texture or GLB must invalidate its export."""
    return canonical_hash(
        {
            "asset": asset,
            "asset_files": referenced_asset_files(asset),
            "appearance": appearance,
            "exporter": EXPORTER_VERSION,
        }
    )


def shaded_glb(mesh, *, roughness=0.7):
    """Explicit crease normals and dielectric materials for imported visuals."""
    if mesh.metadata.get("preserve_material"):
        return material_export_scene(mesh).export(
            file_type="glb",
            tree_postprocessor=lambda tree: apply_material_extensions(mesh, tree),
        )
    mesh = trimesh.graph.smooth_shade(mesh)
    mesh.vertex_normals = mesh.vertex_normals.copy()
    uniform = None
    if mesh.visual.kind in {"face", "vertex"}:
        colors = mesh.visual.vertex_colors.copy()
        if np.all(colors == colors[0]):
            rgb = colors[0, :3] / 255
            linear = np.where(
                rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4
            )
            uniform = [*linear.tolist(), float(colors[0, 3] / 255)]
            material = trimesh.visual.material.PBRMaterial(
                baseColorFactor=uniform, roughnessFactor=roughness, metallicFactor=0.0
            )
            mesh.visual = trimesh.visual.texture.TextureVisuals(material=material)
        else:
            palette = mesh.visual.to_texture()
            material = trimesh.visual.material.PBRMaterial(
                baseColorTexture=palette.material.image,
                roughnessFactor=roughness,
                metallicFactor=0.0,
            )
            mesh.visual = trimesh.visual.texture.TextureVisuals(
                uv=palette.uv, material=material
            )

    def material_defaults(tree):
        if uniform is not None:
            tree["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"] = uniform

    return mesh.export(file_type="glb", tree_postprocessor=material_defaults)


def cache_glb(path, produce):
    """Keep interrupted renders from leaving a truncated reusable GLB."""
    if path.is_file():
        with path.open("rb") as stream:
            header = stream.read(12)
        if len(header) == 12 and struct.unpack("<4sII", header) == (
            b"glTF",
            2,
            path.stat().st_size,
        ):
            return
    atomic_bytes(path, produce(), suffix=".partial")


def material_mesh(asset, recipe):
    """Metric face UVs and PBR appearance, preserving every geometry position."""
    original = trimesh.util.concatenate([geometry_mesh(p) for p in asset["visual"]])
    original = trimesh.graph.smooth_shade(original)
    size = np.ptp(original.vertices, axis=0)
    grain_axis = int(np.argmax(size))
    tile = float(recipe["texture_scale_m"])
    if not np.isfinite(tile) or tile <= 0:
        raise ValueError("Material texture scale must be a positive metre value")
    digest = bytes.fromhex(
        canonical_hash({"asset": asset["id"], "pool": asset["pool"]})
    )
    offset = np.frombuffer(digest[:8], dtype=np.uint32).astype(float) / (2**32 - 1)
    uv = []
    for triangle, normal in zip(original.triangles, original.face_normals):
        grain = np.eye(3)[grain_axis]
        v = grain - normal * np.dot(normal, grain)
        if np.linalg.norm(v) < 1e-6:
            grain = np.eye(3)[np.argmin(np.abs(normal))]
            v = grain - normal * np.dot(normal, grain)
        v /= np.linalg.norm(v)
        u = np.cross(v, normal)
        uv.extend(np.column_stack((triangle @ u, triangle @ v)) / tile + offset)
    vertices = original.triangles.reshape((-1, 3))
    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=np.arange(len(vertices)).reshape((-1, 3)),
        vertex_normals=original.vertex_normals[original.faces].reshape((-1, 3)),
        process=False,
    )
    color = np.array([int(asset["color"][i : i + 2], 16) for i in [1, 3, 5]]) / 255
    color = np.where(color <= 0.04045, color / 12.92, ((color + 0.055) / 1.055) ** 2.4)
    textures = {}
    for source, destination in [
        ("base_color_texture", "baseColorTexture"),
        ("normal_texture", "normalTexture"),
        ("metallic_roughness_texture", "metallicRoughnessTexture"),
    ]:
        if recipe.get(source):
            with Image.open(recipe[source]) as image:
                textures[destination] = image.convert("RGB")
    material = trimesh.visual.material.PBRMaterial(
        name="Measured scene with CC0-derived PBR appearance",
        baseColorFactor=np.r_[
            color if recipe.get("tint_with_asset_color", True) else np.ones(3), 1
        ],
        roughnessFactor=float(recipe.get("roughness", 1.0)),
        metallicFactor=float(recipe.get("metallic", 0.0)),
        alphaMode="OPAQUE",
        **textures,
    )
    mesh.visual = trimesh.visual.texture.TextureVisuals(
        uv=np.asarray(uv), material=material
    )
    return mesh


def renderer_matrix(pose):
    """World-space metres/xyzw, Z-up -> renderer Y-up, row-major matrix."""
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("A rendered pose must contain seven finite values")
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    matrix[:3, 3] = pose[:3]
    return Z_TO_Y @ matrix


def import_renderer(root):
    """Import the built ``simoptica`` extension module from ``root/_bin/Release``."""
    root = Path(root).resolve()
    binary = root / "_bin" / "Release"
    if not binary.is_dir():
        raise RuntimeError(f"Build SimOptica's simoptica module first: {binary}")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(binary))
    if str(binary) not in sys.path:
        sys.path.insert(0, str(binary))
    py_pkg = root / "python"
    if py_pkg.is_dir() and str(py_pkg) not in sys.path:
        sys.path.insert(0, str(py_pkg))
    return importlib.import_module("simoptica")


def _load_texture_pixels(source):
    if isinstance(source, np.ndarray):
        arr = np.ascontiguousarray(source)
        if arr.dtype != np.uint8:
            arr = np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
        return arr
    with Image.open(source) as img:
        return np.ascontiguousarray(np.asarray(img.convert("RGBA"), dtype=np.uint8))


class SimOpticaSession:
    """Thin scene-object wrapper around ``simoptica.Renderer`` (zero temp .vkgs files)."""

    def __init__(
        self, simoptica_mod, width, height, *, cuda_device=0, require_dlss=True
    ):
        self._simoptica = simoptica_mod
        cfg = simoptica_mod.RendererConfig()
        cfg.cuda_device = int(cuda_device)
        cfg.width = int(width)
        cfg.height = int(height)
        cfg.denoiser = simoptica_mod.DenoiserMode.DLSS_RR
        cfg.require_dlss = bool(require_dlss)
        cfg.enable_validation = (
            os.environ.get("SIM_EXAM_RENDERER_VALIDATION", "0") == "1"
        )
        cfg.enable_cuda_interop = False
        self._r = simoptica_mod.Renderer(cfg)
        self.width = int(width)
        self.height = int(height)
        self.max_bounce_index = 1
        self._next_handle = 1
        self._mesh_handles = {}  # int -> simoptica MeshId (uint64)
        self._mesh_materials = {}  # int -> simoptica MaterialId (uint64)
        self._mesh_owned_textures = {}  # int -> list[int]
        self._inst_groups = {}  # int -> list[simoptica InstanceId (uint64)]
        self._mesh_bounces = {}  # int -> int
        self._lights = []
        self._last_rgb = None
        self._last_camera = None

    @property
    def raw(self):
        return self._r

    def clear_scene(self):
        self._r.clear_scene()
        self._mesh_handles.clear()
        self._mesh_materials.clear()
        self._mesh_owned_textures.clear()
        self._inst_groups.clear()
        self._mesh_bounces.clear()
        self._lights.clear()
        self._next_handle = 1
        self.max_bounce_index = 1
        self._last_rgb = None

    def resize(self, width, height):
        self.width = int(width)
        self.height = int(height)

    def apply_project(self, project):
        """Apply declarative lighting, environment, tonemap, and bounce budget."""
        simoptica = self._simoptica
        renderer_cfg = project.get("renderer", {})
        self.max_bounce_index = max(1, int(renderer_cfg.get("rtxMaxBounces", 1)))

        # Lights
        lights_cfg = project.get("lights", {})
        assets_by_id = {
            int(a.get("id", idx)): a
            for idx, a in enumerate(lights_cfg.get("assets", []))
        }
        light_specs = []
        for inst in lights_cfg.get("instances", []):
            asset = assets_by_id.get(int(inst.get("assetId", -1)))
            if asset is None or not asset.get("enabled", True):
                continue
            ls = simoptica.LightSpec()
            ls.type = simoptica.LightType(int(asset.get("type", 1)))
            ls.position = [float(x) for x in inst.get("translation", [0.0, 1.5, 0.0])]
            rot = inst.get("rotation", [0.0, 0.0, 0.0])
            ls.rotation_deg = [float(x) for x in rot]
            ls.use_euler = True
            ls.color = [float(x) for x in asset.get("color", [1.0, 1.0, 1.0])]
            ls.intensity = float(asset.get("intensity", 1.0))
            ls.radius = float(asset.get("radius", 0.0))
            ls.range = float(asset.get("range", 10.0))
            ls.attenuation_mode = int(asset.get("attenuationMode", 2))
            ls.inner_cone_deg = float(asset.get("innerConeAngle", 0.0))
            ls.outer_cone_deg = float(asset.get("outerConeAngle", 45.0))
            ls.enabled = True
            light_specs.append(ls)
        self._lights = list(light_specs)
        self._r.set_lights(self._lights)

        # Environment
        env_cfg = project.get("environment", {})
        env = simoptica.EnvironmentSpec()
        env.enabled = bool(env_cfg.get("enabled", False))
        if "ambient_color" in env_cfg:
            env.ambient_color = [float(x) for x in env_cfg["ambient_color"]]
        if "ambient_intensity" in env_cfg:
            env.ambient_intensity = float(env_cfg["ambient_intensity"])
        self._r.set_environment(env)

        # Tonemap
        tm_cfg = project.get("tonemapping", {})
        tm = simoptica.TonemapSpec()
        tm.method = simoptica.TonemapMethod(int(tm_cfg.get("method", 2)))
        tm.exposure = float(tm_cfg.get("exposure", 1.0))
        tm.exposure_is_ev = False
        tm.temperature = float(tm_cfg.get("temperature", 6500.0))
        tm.tint = float(tm_cfg.get("tint", 0.0))
        tm.brightness = float(tm_cfg.get("brightness", 1.0))
        tm.contrast = float(tm_cfg.get("contrast", 1.0))
        tm.saturation = float(tm_cfg.get("saturation", 1.0))
        tm.vignette = float(tm_cfg.get("vignette", 0.0))
        tm.active = bool(tm_cfg.get("isActive", 1))
        self._r.set_tonemap(tm)

    def _build_material_spec(
        self, material=None, *, base_color=None, roughness=0.7, metallic=0.0
    ):
        simoptica = self._simoptica
        ms = simoptica.MaterialSpec()
        if material is None:
            col = list(base_color) if base_color is not None else [1.0, 1.0, 1.0]
            if len(col) == 3:
                col = [*col, 1.0]
            ms.base_color = [float(x) for x in col[:4]]
            ms.roughness = float(roughness)
            ms.metallic = float(metallic)
            return ms, 1, []

        col = list(material.get("base_color", [1.0, 1.0, 1.0]))
        opacity = float(material.get("opacity", col[3] if len(col) > 3 else 1.0))
        ms.base_color = [float(col[0]), float(col[1]), float(col[2]), opacity]
        if "emissive" in material:
            ms.emissive = [float(x) for x in material["emissive"][:3]]
        ms.roughness = float(material.get("roughness", roughness))
        ms.metallic = float(material.get("metallic", metallic))
        if "ior" in material:
            ms.ior = float(material["ior"])
        if "transmission" in material:
            ms.transmission = float(material["transmission"])
        if "specular_factor" in material:
            ms.specular_factor = float(material["specular_factor"])
        if "specular_color" in material:
            ms.specular_color = [float(x) for x in material["specular_color"][:3]]
        if "clearcoat_factor" in material:
            ms.clearcoat_factor = float(material["clearcoat_factor"])
        if "clearcoat_roughness" in material:
            ms.clearcoat_roughness = float(material["clearcoat_roughness"])
        if "attenuation_color" in material:
            ms.attenuation_color = [float(x) for x in material["attenuation_color"][:3]]
        if "attenuation_distance" in material:
            ms.attenuation_distance = float(material["attenuation_distance"])
        if "double_sided" in material:
            ms.double_sided = bool(material["double_sided"])
        if "alpha_cutoff" in material:
            ms.alpha_cutoff = float(material["alpha_cutoff"])
        if "alpha_mode" in material:
            am = str(material["alpha_mode"]).upper()
            ms.alpha_mode = getattr(simoptica.AlphaMode, am)
        elif opacity < 0.999 and ms.transmission <= 0.001:
            ms.alpha_mode = simoptica.AlphaMode.BLEND
        max_b = int(material.get("max_bounces", 1))
        if max_b > 1:
            ms.max_surface_index = max_b

        owned_tex = []
        for key, attr, is_srgb in (
            ("base_color_texture", "base_color_texture", True),
            ("normal_texture", "normal_texture", False),
            ("metallic_roughness_texture", "metallic_roughness_texture", False),
            ("emissive_texture", "emissive_texture", True),
            ("transmission_texture", "transmission_texture", False),
        ):
            src = material.get(key)
            if src is not None:
                if isinstance(src, int):
                    setattr(ms, attr, int(src))
                else:
                    tid = self._r.create_texture(
                        _load_texture_pixels(src), srgb=is_srgb
                    )
                    owned_tex.append(int(tid))
                    setattr(ms, attr, int(tid))
        return ms, max_b, owned_tex

    def create_texture(self, pixels, *, srgb=True):
        return int(
            self._r.create_texture(_load_texture_pixels(pixels), srgb=bool(srgb))
        )

    def update_texture(self, tex_id, pixels):
        self._r.update_texture(int(tex_id), _load_texture_pixels(pixels))

    def destroy_texture(self, tex_id):
        if hasattr(self._r, "destroy_texture"):
            self._r.destroy_texture(int(tex_id))

    def load_mesh_file(self, path):
        mesh_ids = self._r.load_glb(str(Path(path).resolve()))
        if not mesh_ids:
            return -1
        eye = np.eye(4, dtype=np.float32)
        inst_ids = [self._r.add_instance(mid, eye, visible=True) for mid in mesh_ids]
        handle = self._next_handle
        self._next_handle += 1
        self._inst_groups[handle] = inst_ids
        return handle

    def add_mesh(
        self,
        vertices,
        indices,
        normals=None,
        texcoords0=None,
        texcoords1=None,
        material=None,
        *,
        base_color=None,
        roughness=0.7,
        metallic=0.0,
        dynamic=False,
    ):
        del texcoords1  # SimOptica consumes TEXCOORD_0
        pos = np.ascontiguousarray(vertices, dtype=np.float32)
        idx = np.ascontiguousarray(np.asarray(indices, dtype=np.uint32).reshape(-1))
        nrm = (
            np.ascontiguousarray(normals, dtype=np.float32)
            if normals is not None
            else None
        )
        uvs = (
            np.ascontiguousarray(texcoords0, dtype=np.float32)
            if texcoords0 is not None
            else None
        )
        ms, max_b, owned_tex = self._build_material_spec(
            material, base_color=base_color, roughness=roughness, metallic=metallic
        )
        mat_id = self._r.create_material(ms)
        mesh_id = self._r.add_mesh(pos, idx, nrm, uvs, mat_id, dynamic=bool(dynamic))
        handle = self._next_handle
        self._next_handle += 1
        self._mesh_handles[handle] = mesh_id
        self._mesh_materials[handle] = mat_id
        self._mesh_owned_textures[handle] = owned_tex
        self._mesh_bounces[handle] = max_b
        return handle

    def add_instance(self, mesh_handle, matrix, visible=True):
        mesh_id = self._mesh_handles[int(mesh_handle)]
        mat = np.ascontiguousarray(matrix, dtype=np.float32).reshape(4, 4)
        inst_id = self._r.add_instance(mesh_id, mat, visible=bool(visible))
        handle = self._next_handle
        self._next_handle += 1
        self._inst_groups[handle] = [inst_id]
        return handle

    def update_mesh_vertices(self, mesh_handle, positions, normals=None):
        mesh_id = self._mesh_handles[int(mesh_handle)]
        pos = np.ascontiguousarray(positions, dtype=np.float32)
        nrm = (
            np.ascontiguousarray(normals, dtype=np.float32)
            if normals is not None
            else None
        )
        self._r.update_mesh_vertices(mesh_id, pos, nrm)
        return True

    def update_mesh_geometry(
        self,
        mesh_handle,
        positions,
        indices,
        normals=None,
        active_triangle_count=-1,
        topology_changed=True,
    ):
        mesh_id = self._mesh_handles[int(mesh_handle)]
        pos = np.ascontiguousarray(positions, dtype=np.float32)
        idx = np.ascontiguousarray(np.asarray(indices, dtype=np.uint32).reshape(-1))
        nrm = (
            np.ascontiguousarray(normals, dtype=np.float32)
            if normals is not None
            else None
        )
        self._r.update_mesh_geometry(
            mesh_id,
            pos,
            idx,
            nrm,
            active_triangle_count=int(active_triangle_count),
            topology_changed=bool(topology_changed),
        )
        return True

    def remove_instance(self, inst_handle):
        for iid in self._inst_groups.pop(int(inst_handle), ()):
            self._r.remove_instance(iid)

    def remove_mesh(self, mesh_handle):
        key = int(mesh_handle)
        mid = self._mesh_handles.pop(key, None)
        mat_id = self._mesh_materials.pop(key, None)
        owned_tex = self._mesh_owned_textures.pop(key, ())
        self._mesh_bounces.pop(key, None)
        if mid is not None:
            self._r.remove_mesh(mid)
        if mat_id is not None and hasattr(self._r, "destroy_material"):
            self._r.destroy_material(mat_id)
        for tid in owned_tex:
            if hasattr(self._r, "destroy_texture"):
                self._r.destroy_texture(tid)

    def set_instance_transform(self, inst_handle, matrix):
        inst_ids = self._inst_groups.get(int(inst_handle))
        if not inst_ids:
            return False
        mat = np.ascontiguousarray(matrix, dtype=np.float32).reshape(4, 4)
        handles = np.asarray(inst_ids, dtype=np.uint64)
        mats = np.broadcast_to(mat[None, :, :], (len(inst_ids), 4, 4)).copy()
        self._r.set_instance_transforms(handles, mats)
        return True

    def set_instance_transforms(self, inst_handles, matrices):
        expanded_ids = []
        expanded_mats = []
        for h, m in zip(inst_handles, matrices, strict=True):
            inst_ids = self._inst_groups.get(int(h))
            if not inst_ids:
                return False
            mat = np.ascontiguousarray(m, dtype=np.float32).reshape(4, 4)
            for iid in inst_ids:
                expanded_ids.append(iid)
                expanded_mats.append(mat)
        if expanded_ids:
            self._r.set_instance_transforms(
                np.asarray(expanded_ids, dtype=np.uint64),
                np.asarray(expanded_mats, dtype=np.float32),
            )
        return True

    def add_point_light(
        self,
        position,
        color=(1.0, 1.0, 1.0),
        intensity=1.0,
        radius=0.0,
        range_m=10.0,
    ):
        ls = self._simoptica.LightSpec()
        ls.type = self._simoptica.LightType.POINT
        ls.position = [float(x) for x in position[:3]]
        ls.color = [float(x) for x in color[:3]]
        ls.intensity = float(intensity)
        ls.radius = float(radius)
        ls.range = float(range_m)
        ls.attenuation_mode = 2
        ls.enabled = True
        self._lights.append(ls)
        self._r.set_lights(self._lights)
        return len(self._lights) - 1

    def set_instance_visible(self, inst_handle, visible):
        inst_ids = self._inst_groups.get(int(inst_handle))
        if not inst_ids:
            return False
        for iid in inst_ids:
            self._r.set_instance_visible(iid, bool(visible))
        return True

    def make_camera_spec(
        self,
        camera_id,
        width,
        height,
        pose_row_major,
        intrinsics,
        near_clip=0.001,
        far_clip=100.0,
        response=None,
    ):
        cs = self._simoptica.CameraSpec()
        cs.camera_id = str(camera_id)
        cs.width = int(width)
        cs.height = int(height)
        cs.fx = float(intrinsics["fx"])
        cs.fy = float(intrinsics["fy"])
        cs.cx = float(intrinsics["cx"])
        cs.cy = float(intrinsics["cy"])
        cs.skew = float(intrinsics.get("skew", 0.0))
        cs.near_plane = float(near_clip)
        cs.far_plane = float(far_clip)
        cs.set_pose_row_major(np.ascontiguousarray(pose_row_major, dtype=np.float32))
        lut = response_lut(response)
        if lut is not None:
            cs.set_response_lut(lut.reshape(-1))
        return cs

    def make_budget(self, spp=DEFAULT_SPP, *, max_surface_index=None, dlss=True):
        simoptica = self._simoptica
        b = simoptica.RenderBudget()
        b.direct_samples = 1
        b.indirect_samples = int(spp)
        eff_max = max(
            [self.max_bounce_index]
            + list(self._mesh_bounces.values())
            + ([int(max_surface_index)] if max_surface_index is not None else [])
        )
        b.max_surface_index = eff_max
        b.denoiser = (
            simoptica.DenoiserMode.DLSS_RR if dlss else simoptica.DenoiserMode.OFF
        )
        return b

    def render_views(self, views, budget, aovs=()):
        res = self._r.render_views(views, budget, list(aovs))
        if views:
            self._last_camera = views[-1]
            self._last_rgb = res["rgb"][-1]
        return res

    def render_views_into(self, views, budget, out_rgb_list, aovs=()):
        res = self._r.render_views_into(views, budget, out_rgb_list, list(aovs))
        if views:
            self._last_camera = views[-1]
            self._last_rgb = out_rgb_list[-1].copy()
        return res

    def rgb_to_rgba(self, rgb):
        if hasattr(self._simoptica, "rgb_to_rgba"):
            return self._simoptica.rgb_to_rgba(rgb, 255)
        h, w, _ = rgb.shape
        rgba = np.empty((h, w, 4), dtype=np.uint8)
        rgba[..., :3] = rgb
        rgba[..., 3] = 255
        return rgba

    def readback_rgba(self):
        if self._last_rgb is None:
            return np.zeros((self.height, self.width, 4), dtype=np.uint8)
        return self.rgb_to_rgba(self._last_rgb)

    def capture_camera(self):
        if self._last_camera is None:
            return {}
        c = self._last_camera
        return {
            "projection_unjittered": pinhole_projection_row_vector(
                c.fx,
                c.fy,
                c.cx,
                c.cy,
                c.width,
                c.height,
                c.near_plane,
                c.far_plane,
                c.skew,
            )
        }

    def render_stats(self):
        st = self._r.stats()
        return {
            "output_frames": int(st.output_frames),
            "path_samples": int(st.path_samples),
            "dlss_evaluations": int(st.dlss_evaluations),
            "history_commits": int(st.history_commits),
            "dynamic_blas_refits": int(st.dynamic_blas_refits),
            "dynamic_blas_builds": int(st.dynamic_blas_builds),
        }

    def reset_render_stats(self):
        self._r.reset_stats()

    def reset_history(self, camera_id=""):
        self._r.reset_history(str(camera_id))

    def shutdown(self):
        if not self._r.is_closed:
            self._r.close()


_LIGHT_TYPE_NAMES = {0: "DIRECTIONAL", 1: "POINT", 2: "SPOT"}


class SimOpticaServiceSession:
    """Service-backed session using ``simoptica_service.SimOpticaServiceClient`` (zero native import)."""

    def __init__(self, endpoint, width, height, *, renderer_root=None):
        import base64
        import json

        self._b64encode = base64.b64encode
        root = Path(renderer_root or paths.renderer_root()).resolve()
        py_root = root / "python"
        if py_root.is_dir() and str(py_root) not in sys.path:
            sys.path.insert(0, str(py_root))
        from simoptica_service import SimOpticaServiceClient

        self.width = int(width)
        self.height = int(height)
        self.max_bounce_index = 1
        self._next_handle = 1
        self._mesh_handles = {}
        self._inst_groups = {}
        self._mesh_bounces = {}
        self.timings = {}

        endpoint_path = Path(endpoint)
        if not endpoint_path.is_file():
            raise FileNotFoundError(
                f"Renderer service endpoint file does not exist: {endpoint_path}"
            )
        loaded = json.loads(endpoint_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Invalid renderer service endpoint JSON: {endpoint_path}")

        if {"host", "port", "auth_token"} <= loaded.keys():
            self._client = SimOpticaServiceClient(endpoint=loaded)
            mode = "external"
        elif loaded.get("mode") == "supervised":
            cfg = {
                "width": self.width,
                "height": self.height,
                "denoiser": "dlss_rr",
                "require_dlss": True,
            }
            cfg.update(loaded.get("renderer_config", {}))
            backend = str(loaded.get("backend", "simoptica"))
            bin_dir = root / "_bin" / "Release"
            extra_env = {}
            if bin_dir.is_dir():
                extra_env["SIMOPTICA_NATIVE_DIR"] = str(bin_dir)
                prev_pp = os.environ.get("PYTHONPATH", "")
                extra_env["PYTHONPATH"] = (
                    f"{bin_dir}{os.pathsep}{prev_pp}" if prev_pp else str(bin_dir)
                )
            self._client = SimOpticaServiceClient(
                backend=backend, renderer_config=cfg, extra_env=extra_env
            )
            mode = "supervised"
        else:
            raise ValueError(
                f"Endpoint JSON {endpoint_path} must provide (host, port, auth_token) "
                "or mode='supervised'."
            )
        self.metadata = {
            "backend": "simoptica_service",
            "mode": mode,
            "endpoint": str(endpoint_path),
            "worker_pid": getattr(self._client, "worker_pid", 0),
            "session_lease": getattr(self._client, "session_lease", None),
        }

    def apply_project(self, project):
        renderer_cfg = project.get("renderer", {})
        self.max_bounce_index = max(1, int(renderer_cfg.get("rtxMaxBounces", 1)))
        lights_cfg = project.get("lights", {})
        assets_by_id = {
            int(a.get("id", idx)): a
            for idx, a in enumerate(lights_cfg.get("assets", []))
        }
        light_specs = []
        for inst in lights_cfg.get("instances", []):
            asset = assets_by_id.get(int(inst.get("assetId", -1)))
            if asset is None or not asset.get("enabled", True):
                continue
            raw_type = asset.get("type", 1)
            light_type = (
                _LIGHT_TYPE_NAMES.get(int(raw_type), "POINT")
                if isinstance(raw_type, int)
                else str(raw_type).upper()
            )
            light_specs.append(
                {
                    "type": light_type,
                    "position": [
                        float(x) for x in inst.get("translation", [0.0, 1.5, 0.0])
                    ],
                    "rotation_deg": [
                        float(x) for x in inst.get("rotation", [0.0, 0.0, 0.0])
                    ],
                    "use_euler": True,
                    "color": [float(x) for x in asset.get("color", [1.0, 1.0, 1.0])],
                    "intensity": float(asset.get("intensity", 1.0)),
                    "radius": float(asset.get("radius", 0.0)),
                    "range": float(asset.get("range", 10.0)),
                    "attenuation_mode": int(asset.get("attenuationMode", 2)),
                    "inner_cone_deg": float(asset.get("innerConeAngle", 0.0)),
                    "outer_cone_deg": float(asset.get("outerConeAngle", 45.0)),
                    "enabled": True,
                }
            )
        self._lights = list(light_specs)
        self._client.set_lights(self._lights)
        env_cfg = project.get("environment", {})
        self._client.set_environment(
            {
                "enabled": bool(env_cfg.get("enabled", False)),
                "ambient_color": [
                    float(x) for x in env_cfg.get("ambient_color", [0.0, 0.0, 0.0])
                ],
                "ambient_intensity": float(env_cfg.get("ambient_intensity", 0.0)),
            }
        )
        tm_cfg = project.get("tonemapping", {})
        raw_method = tm_cfg.get("method", 2)
        # The scene stores SimOptica's own TonemapMethod value, as the in-process
        # session passes it; the service accepts the integer as it is.
        tm_method = (
            int(raw_method) if isinstance(raw_method, int) else str(raw_method).upper()
        )
        self._client.set_tonemap(
            {
                "method": tm_method,
                "exposure": float(tm_cfg.get("exposure", 1.0)),
                "exposure_is_ev": False,
                "temperature": float(tm_cfg.get("temperature", 6500.0)),
                "tint": float(tm_cfg.get("tint", 0.0)),
                "brightness": float(tm_cfg.get("brightness", 1.0)),
                "contrast": float(tm_cfg.get("contrast", 1.0)),
                "saturation": float(tm_cfg.get("saturation", 1.0)),
                "vignette": float(tm_cfg.get("vignette", 0.0)),
                "active": bool(tm_cfg.get("isActive", 1)),
            }
        )

    def prepare(self, project, meshes, width, height, version):
        del version
        self.width = int(width)
        self.height = int(height)
        self._client.clear_scene()
        self._mesh_handles.clear()
        self._inst_groups.clear()
        self._mesh_bounces.clear()
        self._lights = []
        self._next_handle = 1
        self.apply_project(project)
        handles = []
        eye = np.eye(4, dtype=np.float32)
        for entry in meshes:
            mesh_ids = self._client.load_glb(str(Path(entry["path"]).resolve()))
            if not mesh_ids:
                raise RuntimeError(f"Service renderer rejected mesh: {entry['path']}")
            inst_ids = [
                self._client.add_instance(mid, eye, visible=True) for mid in mesh_ids
            ]
            handle = self._next_handle
            self._next_handle += 1
            self._inst_groups[handle] = inst_ids
            handles.append(handle)
        return handles

    def add_mesh(
        self,
        vertices,
        indices,
        normals=None,
        texcoords0=None,
        texcoords1=None,
        material=None,
        *,
        base_color=None,
        roughness=0.7,
        metallic=0.0,
        dynamic=False,
    ):
        del texcoords1
        pos = np.ascontiguousarray(vertices, dtype=np.float32)
        idx = np.ascontiguousarray(np.asarray(indices, dtype=np.uint32).reshape(-1))
        nrm = (
            np.ascontiguousarray(normals, dtype=np.float32)
            if normals is not None
            else None
        )
        uvs = (
            np.ascontiguousarray(texcoords0, dtype=np.float32)
            if texcoords0 is not None
            else None
        )
        spec = {}
        max_b = 1
        if material is None:
            col = list(base_color) if base_color is not None else [1.0, 1.0, 1.0]
            if len(col) == 3:
                col = [*col, 1.0]
            spec["base_color"] = [float(x) for x in col[:4]]
            spec["roughness"] = float(roughness)
            spec["metallic"] = float(metallic)
        else:
            col = list(material.get("base_color", [1.0, 1.0, 1.0]))
            opacity = float(material.get("opacity", col[3] if len(col) > 3 else 1.0))
            spec["base_color"] = [float(col[0]), float(col[1]), float(col[2]), opacity]
            spec["roughness"] = float(material.get("roughness", roughness))
            spec["metallic"] = float(material.get("metallic", metallic))
            for k in (
                "emissive",
                "ior",
                "transmission",
                "specular_factor",
                "specular_color",
                "clearcoat_factor",
                "clearcoat_roughness",
                "attenuation_color",
                "attenuation_distance",
                "double_sided",
                "alpha_cutoff",
                "alpha_mode",
            ):
                if k in material:
                    spec[k] = material[k]
            # As in the in-process session: a see-through, non-transmissive
            # material blends unless it names its own alpha mode.
            if (
                "alpha_mode" not in material
                and opacity < 0.999
                and float(material.get("transmission", 0.0)) <= 0.001
            ):
                spec["alpha_mode"] = "BLEND"
            max_b = int(material.get("max_bounces", 1))
            if max_b > 1:
                spec["max_surface_index"] = max_b
            for key, is_srgb in (
                ("base_color_texture", True),
                ("normal_texture", False),
                ("metallic_roughness_texture", False),
                ("emissive_texture", True),
                ("transmission_texture", False),
            ):
                src = material.get(key)
                if src is not None:
                    spec[key] = (
                        int(src)
                        if isinstance(src, int)
                        else self._client.create_texture(
                            _load_texture_pixels(src), srgb=is_srgb
                        )
                    )
        mat_id = self._client.create_material(spec)
        mesh_id = self._client.add_mesh(
            pos, idx, nrm, uvs, mat_id, dynamic=bool(dynamic)
        )
        handle = self._next_handle
        self._next_handle += 1
        self._mesh_handles[handle] = mesh_id
        self._mesh_bounces[handle] = max_b
        return handle

    def add_instance(self, mesh_handle, matrix, visible=True):
        mesh_id = self._mesh_handles[int(mesh_handle)]
        mat = np.ascontiguousarray(matrix, dtype=np.float32).reshape(4, 4)
        inst_id = self._client.add_instance(mesh_id, mat, visible=bool(visible))
        handle = self._next_handle
        self._next_handle += 1
        self._inst_groups[handle] = [inst_id]
        return handle

    def update_mesh_vertices(self, mesh_handle, positions, normals=None):
        mesh_id = self._mesh_handles[int(mesh_handle)]
        pos = np.ascontiguousarray(positions, dtype=np.float32)
        nrm = (
            np.ascontiguousarray(normals, dtype=np.float32)
            if normals is not None
            else None
        )
        self._client.update_mesh_vertices(mesh_id, pos, nrm)
        return True

    def update_mesh_geometry(
        self,
        mesh_handle,
        positions,
        indices,
        normals=None,
        active_triangle_count=-1,
        topology_changed=True,
    ):
        mesh_id = self._mesh_handles[int(mesh_handle)]
        pos = np.ascontiguousarray(positions, dtype=np.float32)
        idx = np.ascontiguousarray(np.asarray(indices, dtype=np.uint32).reshape(-1))
        nrm = (
            np.ascontiguousarray(normals, dtype=np.float32)
            if normals is not None
            else None
        )
        self._client.update_mesh_geometry(
            mesh_id,
            pos,
            idx,
            nrm,
            active_triangle_count=int(active_triangle_count),
            topology_changed=bool(topology_changed),
        )
        return True

    def add_point_light(
        self,
        position,
        color=(1.0, 1.0, 1.0),
        intensity=1.0,
        radius=0.0,
        range_m=10.0,
    ):
        if not hasattr(self, "_lights"):
            self._lights = []
        self._lights.append(
            {
                "type": "POINT",
                "position": [float(x) for x in position[:3]],
                "rotation_deg": [0.0, 0.0, 0.0],
                "use_euler": True,
                "color": [float(x) for x in color[:3]],
                "intensity": float(intensity),
                "radius": float(radius),
                "range": float(range_m),
                "attenuation_mode": 2,
                "inner_cone_deg": 0.0,
                "outer_cone_deg": 45.0,
                "enabled": True,
            }
        )
        self._client.set_lights(self._lights)
        return len(self._lights) - 1

    def set_instance_visible(self, inst_handle, visible):
        inst_ids = self._inst_groups.get(int(inst_handle))
        if not inst_ids:
            return False
        for iid in inst_ids:
            self._client.set_instance_visible(iid, bool(visible))
        return True

    def set_instance_transform(self, inst_handle, matrix):
        inst_ids = self._inst_groups.get(int(inst_handle))
        if not inst_ids:
            return False
        mat = np.ascontiguousarray(matrix, dtype=np.float32).reshape(4, 4)
        handles = np.asarray(inst_ids, dtype=np.uint64)
        mats = np.broadcast_to(mat[None, :, :], (len(inst_ids), 4, 4)).copy()
        self._client.set_instance_transforms(handles, mats)
        return True

    def set_instance_transforms(self, inst_handles, matrices):
        expanded_ids = []
        expanded_mats = []
        for h, m in zip(inst_handles, matrices, strict=True):
            inst_ids = self._inst_groups.get(int(h))
            if not inst_ids:
                return False
            mat = np.ascontiguousarray(m, dtype=np.float32).reshape(4, 4)
            for iid in inst_ids:
                expanded_ids.append(iid)
                expanded_mats.append(mat)
        if expanded_ids:
            self._client.set_instance_transforms(
                np.asarray(expanded_ids, dtype=np.uint64),
                np.asarray(expanded_mats, dtype=np.float32),
            )
        return True

    def make_camera_spec(
        self,
        camera_id,
        width,
        height,
        pose_row_major,
        intrinsics,
        near_clip=0.001,
        far_clip=100.0,
        response=None,
    ):
        spec = {
            "camera_id": str(camera_id),
            "width": int(width),
            "height": int(height),
            "fx": float(intrinsics["fx"]),
            "fy": float(intrinsics["fy"]),
            "cx": float(intrinsics["cx"]),
            "cy": float(intrinsics["cy"]),
            "skew": float(intrinsics.get("skew", 0.0)),
            "near_plane": float(near_clip),
            "far_plane": float(far_clip),
            "pose_row_major": np.ascontiguousarray(pose_row_major, dtype=np.float32)
            .reshape(4, 4)
            .tolist(),
        }
        lut = response_lut(response)
        if lut is not None:
            spec["response_lut_b64"] = self._b64encode(
                np.ascontiguousarray(lut, dtype=np.uint8).tobytes()
            ).decode("ascii")
        return spec

    def make_budget(self, spp=DEFAULT_SPP, *, max_surface_index=None, dlss=True):
        eff_max = max(
            [self.max_bounce_index]
            + list(self._mesh_bounces.values())
            + ([int(max_surface_index)] if max_surface_index is not None else [])
        )
        return {
            "direct_samples": 1,
            "indirect_samples": int(spp),
            "max_surface_index": eff_max,
            "denoiser": "DLSS_RR" if dlss else "OFF",
        }

    def render_views(self, views, budget, aovs=()):
        return self._client.render_views(views, budget, aovs=list(aovs))

    def render_stats(self):
        st = self._client.stats()
        return {
            "output_frames": int(st["output_frames"]),
            "path_samples": int(st["path_samples"]),
            "dlss_evaluations": int(st["dlss_evaluations"]),
            "history_commits": int(st["history_commits"]),
            "dynamic_blas_refits": int(st.get("dynamic_blas_refits", 0)),
            "dynamic_blas_builds": int(st.get("dynamic_blas_builds", 0)),
        }

    def reset_render_stats(self):
        self._client.reset_stats()

    def reset_history(self, camera_id=""):
        self._client.reset_history(str(camera_id))

    def close(self):
        self._client.close()


_NATIVE = None
_NATIVE_DEVICE = None
_NATIVE_LEASED = False


def _shutdown_native():
    global _NATIVE, _NATIVE_LEASED
    if _NATIVE is not None:
        _NATIVE.shutdown()
        _NATIVE = None
    _NATIVE_LEASED = False


atexit.register(_shutdown_native)


def acquire_renderer(width, height, *, cuda_device=None, root=None):
    """Lease the process's resident SimOptica Vulkan session to one scene at a time."""
    global _NATIVE, _NATIVE_DEVICE, _NATIVE_LEASED
    if _NATIVE_LEASED:
        raise RuntimeError("Close the active renderer scene before opening another")
    selected = (
        (_NATIVE_DEVICE if _NATIVE is not None else 0)
        if cuda_device is None
        else cuda_device
    )
    if _NATIVE is not None and _NATIVE_DEVICE != selected:
        raise RuntimeError(
            f"Vulkan is already on cuda:{_NATIVE_DEVICE}; select cuda:{selected} in a new process"
        )
    if _NATIVE is None:
        simoptica_mod = import_renderer(root or paths.renderer_root())
        _NATIVE = SimOpticaSession(simoptica_mod, width, height, cuda_device=selected)
        _NATIVE_DEVICE = selected
    _NATIVE.clear_scene()
    _NATIVE.resize(width, height)
    _NATIVE.reset_render_stats()
    _NATIVE_LEASED = True
    return _NATIVE


def release_renderer(renderer):
    global _NATIVE_LEASED
    if renderer is _NATIVE and _NATIVE_LEASED:
        renderer.clear_scene()
        _NATIVE_LEASED = False


def studio_project():
    """Soft indoor lights; vectors are authored in the benchmark's Z-up world."""
    lights = [
        ([0.0, -0.65, 1.55], [1.0, 0.94, 0.84], 3.0, 0.30),
        ([0.65, 0.65, 1.65], [0.90, 0.95, 1.0], 2.0, 0.40),
        ([0.65, -0.50, 0.45], [1.0, 1.0, 1.0], 0.7, 0.45),
    ]
    assets, instances = [], []
    for index, (position, color, intensity, radius) in enumerate(lights):
        assets.append(
            dict(
                id=index,
                type=1,
                color=color,
                intensity=intensity,
                radius=radius,
                range=10.0,
                attenuationMode=2,
                enabled=True,
            )
        )
        instances.append(
            dict(
                assetId=index,
                name=f"Studio light {index + 1}",
                translation=(Z_TO_Y[:3, :3] @ position).tolist(),
                rotation=[0, 0, 0],
            )
        )
    return {
        "version": 7,
        "meshAssets": [],
        "meshInstances": {"items": [], "nextNamingNumber": 0},
        "splatSets": [],
        "splats": [],
        "lights": {
            "assets": assets,
            "instances": instances,
            "nextNamingNumber": len(lights),
        },
        "renderer": {
            "pipeline": 2,
            "lightingEnabled": True,
            "shadowsMode": 2,
            "dlssEnabled": True,
            "dlssSizeMode": 2,
            "temporalSampling": True,
        },
        "environment": {"enabled": False, "mode": 0},
        "tonemapping": {
            "autoExposure": 0,
            "exposure": 1.35,
            "brightness": 1.0,
            "contrast": 1.0,
            "saturation": 1.0,
            "vignette": 0.0,
            "isActive": 1,
            "method": 2,
        },
        "settings": {
            "grid": {"show": False},
            "lightProxies": {"show": False},
            "summaryOverlay": {"show": False},
            "transformHelpers": {"show": False},
        },
    }


class OfflineSceneRenderer:
    """Declarative offline PBR scene renderer backed by SimOptica (no .vkgs files)."""

    def __init__(
        self,
        scene,
        labels,
        directory,
        *,
        width=1280,
        height=720,
        renderer_root=None,
        appearance=None,
        renderer_service=None,
    ):
        self.directory = Path(directory)
        self.width, self.height = width, height
        self.directory.mkdir(parents=True, exist_ok=True)
        self.bindings = []
        self.mesh_files = []
        self.previous = {}
        self.camera = None
        self.warmup = None
        self.visual_motion = VisualMotion(scene)
        self.service_endpoint = renderer_service
        self.renderer = None
        if renderer_service is None:
            self.renderer = acquire_renderer(width, height, root=renderer_root)
        try:
            project = lighting_project(
                scene.metadata.get("offline_project") or studio_project(),
                max_bounce_index=material_bounces(scene),
            )
            self.project = project
            self.max_bounce_index = project["renderer"]["rtxMaxBounces"]
            if self.renderer is not None:
                self.renderer.apply_project(project)
            cache = self.directory / "meshes"
            cache.mkdir(exist_ok=True)
            for body in scene.bodies:
                if not body.get("visible", True):
                    continue
                asset = render_asset(scene.assets[body["asset_id"]])
                recipe = (
                    None
                    if asset.get("preserve_material")
                    else (appearance or {}).get(body["asset_id"])
                )
                key = mesh_cache_key(asset, recipe)
                path = cache / key / "mesh.glb"
                cache_glb(
                    path,
                    lambda asset=asset, recipe=recipe: (
                        material_mesh(asset, recipe).export(file_type="glb")
                        if recipe
                        else shaded_glb(visual_mesh(asset))
                    ),
                )
                self._add(path, body["id"])
            for label, asset in self.visual_motion.parts.items():
                path = cache / mesh_cache_key(asset) / "mesh.glb"
                cache_glb(path, lambda asset=asset: shaded_glb(visual_mesh(asset)))
                self._add(path, label)
            for label, parent, mesh in robot_visuals(scene, set(labels)):
                key = mesh_cache_key(mesh.metadata.get("visual_source", {}))
                path = (
                    cache
                    / EXPORTER_VERSION
                    / key
                    / label.replace("/", "_")
                    / "mesh.glb"
                )
                cache_glb(path, lambda mesh=mesh: shaded_glb(mesh, roughness=0.55))
                self._add(path, parent)
            for relative in scene.metadata.get("offline_world_meshes", []):
                path = cache / mesh_cache_key({"path": relative}) / "mesh.glb"
                cache_glb(
                    path,
                    lambda relative=relative: paths.asset_path(relative).read_bytes(),
                )
                self._add(path, None)
            if renderer_service is not None:
                self.renderer = SimOpticaServiceSession(
                    renderer_service,
                    width,
                    height,
                    renderer_root=renderer_root,
                )
                handles = self.renderer.prepare(
                    project,
                    [
                        {"path": m["path"], "label": m["parent_body"]}
                        for m in self.mesh_files
                    ],
                    width,
                    height,
                    EXPORTER_VERSION,
                )
                self.bindings = [
                    (handle, parent)
                    for handle, (_, parent) in zip(handles, self.bindings, strict=True)
                ]
        except BaseException:
            self.close()
            raise

    def _add(self, path, parent):
        handle = (
            len(self.bindings)
            if self.renderer is None
            else self.renderer.load_mesh_file(str(path.resolve()))
        )
        if handle < 0:
            raise RuntimeError(f"Offline renderer rejected mesh: {path}")
        self.bindings.append((handle, parent))
        self.mesh_files.append({"path": str(path.resolve()), "parent_body": parent})

    def capture(
        self,
        poses,
        *,
        eye,
        center,
        up=(0, 0, 1),
        fov=45.0,
        spp=DEFAULT_SPP,
        visual_poses=None,
        intrinsics=None,
        near_clip=0.001,
        far_clip=100.0,
        response=None,
    ):
        """RGBA at the measured ``poses``; ``response`` applied in GPU LUT."""
        if spp < 1:
            raise ValueError("Offline path samples must be positive")
        derived = (
            self.visual_motion.update(poses) if visual_poses is None else visual_poses
        )
        if derived.keys() != self.visual_motion.parts.keys():
            raise ValueError(
                "Derived visual poses must match the scene's cosmetic parts"
            )
        poses = {**poses, **derived}
        if intrinsics is None:
            focal = self.height / (2 * np.tan(np.deg2rad(fov) / 2))
            intrinsics = {
                "fx": focal,
                "fy": focal,
                "cx": self.width / 2,
                "cy": self.height / 2,
                "width": self.width,
                "height": self.height,
            }
        rotation = Z_TO_Y[:3, :3]
        pose_mat = lookat_pose_row_major(
            rotation @ eye, rotation @ center, rotation @ up
        )
        view_w = int(intrinsics["width"])
        view_h = int(intrinsics["height"])
        cam_spec = self.renderer.make_camera_spec(
            "offline",
            view_w,
            view_h,
            pose_mat,
            intrinsics,
            near_clip=near_clip,
            far_clip=far_clip,
            response=response,
        )
        budget = self.renderer.make_budget(
            spp=spp, max_surface_index=self.max_bounce_index, dlss=True
        )
        dirty_handles = []
        dirty_matrices = []
        prev_raw = getattr(self, "_previous_raw_poses", None)
        if prev_raw is None:
            prev_raw = {}
            self._previous_raw_poses = prev_raw
        for handle, parent in self.bindings:
            if parent:
                raw_pose = poses[parent]
                raw_key = tuple(float(v) for v in raw_pose)
                if handle in prev_raw and prev_raw[handle] == raw_key:
                    continue
                matrix = renderer_matrix(raw_pose)
                prev_raw[handle] = raw_key
            else:
                if handle in self.previous:
                    continue
                matrix = Z_TO_Y
            if handle not in self.previous or not np.array_equal(
                self.previous[handle], matrix
            ):
                dirty_handles.append(handle)
                dirty_matrices.append(matrix)
                self.previous[handle] = matrix.copy()

        if dirty_handles:
            if hasattr(self.renderer, "set_instance_transforms"):
                if not self.renderer.set_instance_transforms(
                    dirty_handles, dirty_matrices
                ):
                    raise RuntimeError("Could not pose rendered instances")
            else:
                for handle, matrix in zip(dirty_handles, dirty_matrices, strict=True):
                    if not self.renderer.set_instance_transform(handle, matrix):
                        raise RuntimeError(f"Could not pose rendered instance {handle}")

        if self.warmup is None:
            self.renderer.reset_render_stats()
            started = time.perf_counter()
            for _ in range(4):
                self.renderer.render_views([cam_spec], budget)
            self.warmup = {
                "frames": 4,
                "spp": spp,
                "seconds": time.perf_counter() - started,
                "render_stats": self.renderer.render_stats(),
            }
            self.renderer.reset_render_stats()

        res = self.renderer.render_views([cam_spec], budget)
        rgb = res["rgb"][0]
        if hasattr(self.renderer, "rgb_to_rgba"):
            return self.renderer.rgb_to_rgba(rgb)
        rgba = np.empty((rgb.shape[0], rgb.shape[1], 4), dtype=np.uint8)
        rgba[..., :3] = rgb
        rgba[..., 3] = 255
        return rgba

    def close(self):
        if self.renderer is not None:
            if self.service_endpoint is None:
                release_renderer(self.renderer)
            else:
                self.renderer.close()
            self.renderer = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
