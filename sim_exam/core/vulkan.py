"""Render measured rigid poses with the project's Vulkan offline renderer.

This output path owns only visual meshes, materials and lights. It neither
creates a physics environment nor substitutes goal poses for measured poses.
"""

from __future__ import annotations

import atexit
import copy
import importlib
import json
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
from sim_exam.core.camera_response import respond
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
    # Explicit glass/water projects may need several transmission interfaces.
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


def configure_lighting(renderer):
    renderer.configure_ddgi(enabled=False)
    renderer.configure_smrt(False)


def render_lighting(renderer, spp=DEFAULT_SPP):
    """One direct sample, fixed GI budget, no probe update or adaptive dispatch."""
    return renderer.render_lighting(1, spp, update_ddgi=False, adaptive_indirect=False)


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
        # Renderer_offline's glTF reader does not consume COLOR_0. Express
        # authored colours as materials or a colour texture instead.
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
            # Preserve linear float factors rather than round them through the
            # material class's internal eight-bit colour representation.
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
    # Stable per-asset offsets retain variation across pieces and asset pools.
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
    root = Path(root).resolve()
    sys.path.insert(0, str(root))
    from renderer_service.defaults import configure_lighting_defaults

    configure_lighting_defaults()
    binary = root / "_bin" / "Release"
    if not binary.is_dir():
        raise RuntimeError(
            f"Build Renderer_offline's vibot_renderer module first: {binary}"
        )
    os.environ.setdefault(
        "VIBOT_SHADER_DIR", os.environ.get("VKGS_SHADER_DIR", str(root / "shaders"))
    )
    nvpro = root / "build" / "_deps" / "nvpro_core2"
    if not (nvpro / "nvshaders").is_dir():
        nvpro = root / "nvpro_core2"
    os.environ.setdefault(
        "VIBOT_NVSHADERS_DIR", os.environ.get("VKGS_NVSHADERS_DIR", str(nvpro))
    )
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(binary))
    sys.path.insert(0, str(binary))
    return importlib.import_module("vibot_renderer")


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
    """Lease the process's single Vulkan context to one scene at a time."""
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
        native = import_renderer(root or paths.renderer_root()).OfflineRenderer()
        if not native.init(width, height, cuda_device=selected):
            native.shutdown()
            raise RuntimeError("Vulkan renderer initialization failed")
        _NATIVE, _NATIVE_DEVICE = native, selected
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
            config = self.directory / "studio.vkgs"
            project = lighting_project(
                scene.metadata.get("offline_project") or studio_project(),
                max_bounce_index=material_bounces(scene),
            )
            self.max_bounce_index = project["renderer"]["rtxMaxBounces"]
            config.write_text(json.dumps(project, indent=2) + "\n")
            if self.renderer is not None:
                if not self.renderer.load_scene(str(config.resolve())):
                    raise RuntimeError("Could not load offline lighting configuration")
                self.renderer.set_pipeline(2)
                self.renderer.set_lighting(True)
                self.renderer.set_shadows(2)
                self.renderer.set_dlss(True, 2)
            cache = self.directory / "meshes"
            cache.mkdir(exist_ok=True)
            for body in scene.bodies:
                # Work cameras hide such bodies (the station floor); so do reviews.
                if not body.get("visible", True):
                    continue
                asset = render_asset(scene.assets[body["asset_id"]])
                recipe = (
                    None
                    if asset.get("preserve_material")
                    else (appearance or {}).get(body["asset_id"])
                )
                key = mesh_cache_key(asset, recipe)
                # Embedded images are keyed by GLB parent directory in this renderer.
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
            # Static visual meshes are authored in world Z-up coordinates.
            # Load the GLBs directly to preserve HDR emissive textures and
            # extensions; they have no physical bodies or collision geometry.
            for relative in scene.metadata.get("offline_world_meshes", []):
                # Embedded image identities include the parent directory in
                # the native loader. Give each self-contained GLB its own
                # content-keyed directory, as for exported body meshes above.
                path = cache / mesh_cache_key({"path": relative}) / "mesh.glb"
                cache_glb(
                    path,
                    lambda relative=relative: paths.asset_path(relative).read_bytes(),
                )
                self._add(path, None)
            if renderer_service is not None:
                # Only the pure-Python client is imported in this process.
                sys.path.insert(0, str(renderer_root or paths.renderer_root()))
                from renderer_service import RemoteRenderer

                self.renderer = RemoteRenderer(renderer_service)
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
            configure_lighting(self.renderer)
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
        """RGBA at the measured ``poses``; ``response`` as for a work camera."""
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
        camera = (
            tuple(eye),
            tuple(center),
            tuple(up),
            float(fov),
            tuple(sorted(intrinsics.items())),
            near_clip,
            far_clip,
        )
        if camera != self.camera:
            rotation = Z_TO_Y[:3, :3]
            self.renderer.set_camera_lookat(
                (rotation @ eye).tolist(),
                (rotation @ center).tolist(),
                (rotation @ up).tolist(),
                fov,
            )
            self.renderer.set_camera_intrinsics(
                fx=intrinsics["fx"],
                fy=intrinsics["fy"],
                cx=intrinsics["cx"],
                cy=intrinsics["cy"],
                width=intrinsics["width"],
                height=intrinsics["height"],
                near_clip=near_clip,
                far_clip=far_clip,
            )
            self.camera = camera
        for handle, parent in self.bindings:
            matrix = renderer_matrix(poses[parent]) if parent else Z_TO_Y
            if handle not in self.previous or not np.array_equal(
                self.previous[handle], matrix
            ):
                if not self.renderer.set_instance_transform(handle, matrix):
                    raise RuntimeError(f"Could not pose rendered instance {handle}")
                self.previous[handle] = matrix.copy()
        if self.warmup is None:
            # Prime temporal history at the first measured pose, including DLSS.
            # Readback also acknowledges each service frame before buffer reuse.
            self.renderer.reset_render_stats()
            started = time.perf_counter()
            for _ in range(4):
                if render_lighting(self.renderer, spp) is False:
                    raise RuntimeError("Offline first-frame warmup failed")
                self.renderer.readback_rgba()
            self.warmup = {
                "frames": 4,
                "spp": spp,
                "seconds": time.perf_counter() - started,
                "render_stats": self.renderer.render_stats(),
            }
            # Output counters exclude discarded frames; temporal history survives.
            self.renderer.reset_render_stats()
        if render_lighting(self.renderer, spp) is False:
            raise RuntimeError("Offline lighting render failed")
        pixels = np.asarray(self.renderer.readback_rgba()).copy()
        pixels[..., :3] = respond(pixels[..., :3], response)
        return pixels

    def close(self):
        if self.renderer is not None:
            if self.service_endpoint is None:
                release_renderer(self.renderer)
            else:
                self.renderer.shutdown()
            self.renderer = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
