"""Persistent SimOptica multi-view Vulkan RGB with measured pose input.

Metric depth and administrative shape IDs are independent geometric sensors.
All active work cameras render in one declarative SimOptica batch with GPU
per-camera response LUTs and zero temporary .vkgs or PNG files.
"""

import hashlib
import time

import numpy as np
import trimesh
import warp as wp

from sim_exam.core.vulkan import (
    DEFAULT_SPP,
    Z_TO_Y,
    acquire_renderer,
    cache_glb,
    lighting_project,
    lookat_pose_row_major,
    release_renderer,
    renderer_matrix,
    shaded_glb,
    studio_project,
)
from sim_exam.paths import cache_root

GBUFFER_CHANNELS = ["base_color", "normal_roughness", "material", "irradiance"]


class PolicyRenderer:
    """One resident SimOptica scene with independent DLSS and motion history per camera."""

    def __init__(self, scene, model, meshes, deformables):
        self.device = wp.get_device(model.device)
        self.directory = cache_root() / "policy-renderer"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.cameras = scene.cameras
        width, height = self.cameras[0]["width"], self.cameras[0]["height"]
        self.renderer = acquire_renderer(width, height, cuda_device=self.device.ordinal)
        try:
            project = lighting_project(
                scene.metadata.get("offline_project") or studio_project(),
                max_bounce_index=max(
                    [1]
                    + [
                        mesh.metadata.get("renderer_material", {}).get("max_bounces", 1)
                        for mesh in meshes
                    ]
                ),
            )
            self.max_bounce_index = project["renderer"]["rtxMaxBounces"]
            self.renderer.apply_project(project)
            self.meshes = list(meshes)
            self.parents = model.shape_body.numpy().astype(int)
            self.previous_poses = {}
            self.warmup = []
            self.warmed_up = False
            self.handles = []
            self.dynamic = {}
            self.dynamic_textures = {}
            self.dynamic_texture_uvs = {}
            self.texture_keys = {}
            self.revision = 0
            self.previous_key = None
            self.previous_rgb = None
            self.gbuffers = {}
            self.visible = None
            self.labels = tuple(model.shape_label)
            self.timings = []
            self.stats = dict.fromkeys(
                [
                    "output_frames",
                    "path_samples",
                    "dlss_evaluations",
                    "history_commits",
                ],
                0,
            )
            self.size = (width, height)
            self._rgb_buffers = {}
            self.closed = False
            for name, mesh in zip(self.labels, meshes, strict=True):
                if name in deformables:
                    handle, native_mesh, tex_id = self._dynamic_mesh(mesh)
                    self.dynamic[name] = native_mesh
                    if tex_id is not None:
                        self.dynamic_textures[name] = tex_id
                else:
                    data = shaded_glb(mesh)
                    directory = self.directory / hashlib.sha256(data).hexdigest()
                    directory.mkdir(exist_ok=True)
                    path = directory / "mesh.glb"
                    cache_glb(path, lambda data=data: data)
                    handle = self.renderer.load_mesh_file(str(path))
                if handle < 0:
                    raise RuntimeError(f"Policy camera rejected visual {name}")
                self.handles.append(handle)
        except BaseException:
            release_renderer(self.renderer)
            raise

    def _dynamic_mesh(self, mesh):
        flat = np.asarray(mesh.triangles, dtype=np.float32).reshape(-1, 3)
        normals = np.repeat(mesh.face_normals, 3, axis=0).astype(np.float32)
        indices = np.arange(len(flat), dtype=np.uint32)
        tex_id = None
        if "renderer_material" in mesh.metadata:
            native = self.renderer.add_mesh(
                flat,
                indices,
                normals=normals,
                material=mesh.metadata["renderer_material"],
                dynamic=True,
            )
        elif mesh.visual.kind == "texture":
            material = mesh.visual.material
            image = getattr(material, "baseColorTexture", None)
            if image is None:
                image = getattr(material, "image", None)
            uv = np.asarray(mesh.visual.uv, np.float32)[mesh.faces].reshape(-1, 2)
            # Native add_mesh uses image top-left UV coordinates, unlike trimesh.
            uv[:, 1] = 1 - uv[:, 1]
            pixels = (
                np.asarray(image.convert("RGBA"), dtype=np.uint8)
                if image is not None
                else np.full((1, 1, 4), 255, np.uint8)
            )
            tex_id = self.renderer.create_texture(pixels, srgb=True)
            native = self.renderer.add_mesh(
                flat,
                indices,
                normals=normals,
                texcoords0=uv,
                material={
                    "base_color_texture": tex_id,
                    "base_color": [1.0, 1.0, 1.0],
                    "roughness": 0.7,
                },
                dynamic=True,
            )
        else:
            color = np.asarray(mesh.visual.face_colors[0, :3], float) / 255
            color = np.where(
                color <= 0.04045, color / 12.92, ((color + 0.055) / 1.055) ** 2.4
            )
            native = self.renderer.add_mesh(
                flat,
                indices,
                normals=normals,
                base_color=color.tolist(),
                roughness=0.7,
                metallic=0.0,
                dynamic=True,
            )
        inst = self.renderer.add_instance(native, np.eye(4, dtype=np.float32))
        return inst, native, tex_id

    def set_vertices(
        self, name, vertices, faces, *, rebuild_bvh=False, active_indices=None
    ):
        flat = np.asarray(vertices[faces], np.float32).reshape(-1, 3)
        if rebuild_bvh:
            tris = flat.reshape(-1, 3, 3)
            e1 = tris[:, 1] - tris[:, 0]
            e2 = tris[:, 2] - tris[:, 0]
            fn = np.cross(e1, e2)
            norms = np.linalg.norm(fn, axis=1, keepdims=True)
            fn = np.where(norms > 1e-12, fn / np.maximum(norms, 1e-12), [0.0, 0.0, 1.0])
            normals = np.repeat(fn, 3, axis=0).astype(np.float32)
            idx = (
                np.ascontiguousarray(active_indices, dtype=np.uint32)
                if active_indices is not None
                else np.arange(len(flat), dtype=np.uint32)
            )
            if not self.renderer.update_mesh_geometry(
                self.dynamic[name],
                flat,
                idx,
                normals=normals,
                active_triangle_count=len(idx) // 3,
                topology_changed=True,
            ):
                raise RuntimeError(f"Policy camera could not rebuild {name}")
        else:
            if not self.renderer.update_mesh_vertices(self.dynamic[name], flat):
                raise RuntimeError(f"Policy camera could not update {name}")
        self.revision += 1

    def replace_mesh(self, name, vertices, faces):
        """Update a dynamic visual whose topology or buffer capacity changed."""
        index = self.labels.index(name)
        previous = self.meshes[index]
        updated = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        updated.visual.face_colors = previous.visual.face_colors[0]
        updated.metadata.update(previous.metadata)
        flat = np.asarray(updated.triangles, dtype=np.float32).reshape(-1, 3)
        normals = np.repeat(updated.face_normals, 3, axis=0).astype(np.float32)
        indices = np.arange(len(flat), dtype=np.uint32)
        self.renderer.update_mesh_geometry(
            self.dynamic[name],
            flat,
            indices,
            normals=normals,
            active_triangle_count=len(faces),
            topology_changed=True,
        )
        self.meshes[index] = updated
        self.revision += 1

    def set_texture(self, body, pixels, uv):
        index = self.labels.index(body)
        key = hashlib.sha256(
            str(pixels.shape).encode()
            + pixels.tobytes()
            + (b"" if uv is None else uv.tobytes())
        ).hexdigest()
        if self.texture_keys.get(body) == key:
            return
        rgba_u8 = np.rint(np.clip(pixels, 0.0, 1.0) * 255.0).astype(np.uint8)
        if rgba_u8.ndim == 3 and rgba_u8.shape[2] == 3:
            alpha = np.full((*rgba_u8.shape[:2], 1), 255, dtype=np.uint8)
            rgba_u8 = np.concatenate([rgba_u8, alpha], axis=2)

        uv_digest = (
            None
            if uv is None
            else hashlib.sha256(
                np.ascontiguousarray(uv, dtype=np.float32).tobytes()
            ).hexdigest()
        )

        # Live in-place GPU texture update when dynamic mesh already has a texture slot
        # and UVs are omitted or unchanged (prevents texture/material leak on repeated ink updates).
        if (
            body in self.dynamic_textures
            and body in self.dynamic
            and (uv_digest is None or uv_digest == self.dynamic_texture_uvs.get(body))
        ):
            self.renderer.update_texture(self.dynamic_textures[body], rgba_u8)
            self.texture_keys[body] = key
            self.revision += 1
            return

        mesh = self.meshes[index]
        vertices = np.asarray(mesh.triangles).reshape(-1, 3)
        coordinates = (
            np.asarray(mesh.visual.uv)[mesh.faces].reshape(-1, 2)
            if uv is None and mesh.visual.kind == "texture"
            else uv
        )
        if coordinates is None:
            coordinates = np.zeros((len(vertices), 2))
        from PIL import Image

        updated = trimesh.Trimesh(
            vertices=vertices,
            faces=np.arange(len(vertices)).reshape(-1, 3),
            process=False,
        )
        updated.visual = trimesh.visual.texture.TextureVisuals(
            uv=coordinates,
            material=trimesh.visual.material.PBRMaterial(
                baseColorTexture=Image.fromarray(rgba_u8)
            ),
        )
        self.renderer.remove_instance(self.handles[index])
        old_tex = self.dynamic_textures.pop(body, None)
        old = self.dynamic.pop(body, None)
        if old is not None:
            self.renderer.remove_mesh(old)
        if old_tex is not None and hasattr(self.renderer, "destroy_texture"):
            self.renderer.destroy_texture(old_tex)
        inst, native, tex_id = self._dynamic_mesh(updated)
        self.handles[index] = inst
        self.dynamic[body] = native
        if tex_id is not None:
            self.dynamic_textures[body] = tex_id
            self.dynamic_texture_uvs[body] = uv_digest
        self.visible = None
        self.texture_keys[body] = key
        self.revision += 1

    def _ensure_rgb_buffer(self, camera_id, width, height):
        buf = self._rgb_buffers.get(camera_id)
        if buf is None or buf.shape != (height, width, 3):
            buf = np.empty((height, width, 3), dtype=np.uint8)
            self._rgb_buffers[camera_id] = buf
        return buf

    def capture(self, matrices, measured, flags, stamp, *, gbuffer=()):
        """RGB per camera; cameras named in ``gbuffer`` also return capture buffers."""
        key = (
            tuple(gbuffer),
            stamp,
            measured.tobytes(),
            flags.tobytes(),
            self.revision,
            tuple(np.asarray(matrices[c["id"]]).tobytes() for c in self.cameras),
        )
        if key == self.previous_key:
            return {k: v.copy() for k, v in self.previous_rgb.items()}
        if self.previous_key is not None and stamp <= self.previous_key[1]:
            self.renderer.reset_history()
            self.warmed_up = False
        self.gbuffers = {}
        started = time.perf_counter()
        if self.visible is None or not np.array_equal(flags, self.visible):
            import newton

            for handle, flag in zip(self.handles, flags, strict=True):
                self.renderer.set_instance_visible(
                    handle, bool(int(flag) & int(newton.ShapeFlags.VISIBLE))
                )
            self.visible = flags.copy()

        dirty_handles = []
        dirty_matrices = []
        dirty_poses = []
        parent_matrices = {}
        identity_pose = np.array([0, 0, 0, 0, 0, 0, 1])
        for handle, parent in zip(self.handles, self.parents, strict=True):
            pose = measured[parent] if parent >= 0 else identity_pose
            if handle not in self.previous_poses or not np.array_equal(
                self.previous_poses[handle], pose
            ):
                if parent >= 0:
                    matrix = parent_matrices.get(parent)
                    if matrix is None:
                        matrix = renderer_matrix(pose)
                        parent_matrices[parent] = matrix
                else:
                    matrix = Z_TO_Y
                dirty_handles.append(handle)
                dirty_matrices.append(matrix)
                dirty_poses.append(pose.copy())
        if dirty_handles:
            if not self.renderer.set_instance_transforms(dirty_handles, dirty_matrices):
                raise RuntimeError("Policy camera rejected measured instance poses")
            self.previous_poses.update(zip(dirty_handles, dirty_poses, strict=True))
        uploaded = time.perf_counter()

        rotation = Z_TO_Y[:3, :3]
        views = []
        out_buffers = []
        for camera in self.cameras:
            w, h = int(camera["width"]), int(camera["height"])
            matrix = np.asarray(matrices[camera["id"]])
            eye = rotation @ matrix[:3, 3]
            forward = rotation @ matrix[:3, 2]
            up = -rotation @ matrix[:3, 1]
            pose_mat = lookat_pose_row_major(eye, eye + forward, up)
            views.append(
                self.renderer.make_camera_spec(
                    camera["id"],
                    w,
                    h,
                    pose_mat,
                    camera["intrinsics"],
                    near_clip=camera.get("near_clip", 0.001),
                    far_clip=camera.get("far_clip", 100.0),
                    response=camera.get("response"),
                )
            )
            out_buffers.append(self._ensure_rgb_buffer(camera["id"], w, h))

        budget = self.renderer.make_budget(
            spp=DEFAULT_SPP, max_surface_index=self.max_bounce_index, dlss=True
        )

        if not self.warmed_up:
            warmup_started = time.perf_counter()
            for _ in range(4):
                self.renderer.render_views_into(views, budget, out_buffers)
            elapsed = time.perf_counter() - warmup_started
            for camera in self.cameras:
                self.warmup.append(
                    dict(
                        camera=camera["id"],
                        frames=4,
                        spp=DEFAULT_SPP,
                        seconds=elapsed / max(1, len(self.cameras)),
                    )
                )
            self.renderer.reset_render_stats()
            self.warmed_up = True

        requested_aovs = list(GBUFFER_CHANNELS) if gbuffer else []
        before = self.renderer.render_stats()
        render_started = time.perf_counter()
        res = self.renderer.render_views_into(
            views, budget, out_buffers, aovs=requested_aovs
        )
        render_seconds = time.perf_counter() - render_started
        counters = self.renderer.render_stats()
        for name in self.stats:
            self.stats[name] += counters[name] - before[name]

        result = {
            camera["id"]: buf.copy()
            for camera, buf in zip(self.cameras, out_buffers, strict=True)
        }
        if gbuffer:
            gbuffer_set = set(gbuffer)
            for camera, aov_dict in zip(self.cameras, res["aovs"], strict=True):
                if camera["id"] in gbuffer_set:
                    self.gbuffers[camera["id"]] = {
                        ch: np.asarray(aov_dict[ch]) for ch in GBUFFER_CHANNELS
                    }

        self.timings.append(
            {
                "pose_seconds": uploaded - started,
                "rgb_seconds": time.perf_counter() - uploaded,
                "render_seconds": render_seconds,
            }
        )
        self.previous_key = key
        self.previous_rgb = {k: v.copy() for k, v in result.items()}
        return result

    def close(self):
        if not self.closed:
            release_renderer(self.renderer)
            self.closed = True
