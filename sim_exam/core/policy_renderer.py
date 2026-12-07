"""Persistent Vulkan RGB with measured pose input and CUDA image output.

Metric depth and administrative shape IDs are independent geometric sensors.
Only the final owned RGB arrays cross to the NumPy policy boundary.
"""

import hashlib
import io
import json
import os
import time
from collections import deque
from contextlib import suppress

import numpy as np
import trimesh
import warp as wp
from PIL import Image

from sim_exam.core.camera_response import respond
from sim_exam.core.vulkan import (
    DEFAULT_SPP,
    Z_TO_Y,
    acquire_renderer,
    cache_glb,
    configure_lighting,
    lighting_project,
    release_renderer,
    render_lighting,
    renderer_matrix,
    shaded_glb,
    studio_project,
)
from sim_exam.io import atomic_bytes
from sim_exam.paths import cache_root

GBUFFER_CHANNELS = ["base_color", "normal_roughness", "material", "irradiance"]


def frame_descriptor_sets():
    """Read the switch the way the native renderer's RendererConfig does."""
    value = os.environ.get("VIBOT_FRAME_DESCRIPTOR_SETS") or os.environ.get(
        "VKGS_FRAME_DESCRIPTOR_SETS", ""
    )
    return value in ("1", "true", "TRUE")


class PolicyRenderer:
    """One resident scene with independent DLSS and motion history per camera."""

    def __init__(self, scene, model, meshes, deformables):
        self.device = wp.get_device(model.device)
        self.directory = cache_root() / "policy-renderer"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.cameras = scene.cameras
        self.batch_rgb = frame_descriptor_sets()
        width, height = self.cameras[0]["width"], self.cameras[0]["height"]
        self.renderer = acquire_renderer(width, height, cuda_device=self.device.ordinal)
        try:
            settings = json.dumps(
                lighting_project(
                    scene.metadata.get("offline_project") or studio_project(),
                    max_bounce_index=max(
                        [1]
                        + [
                            mesh.metadata.get("renderer_material", {}).get(
                                "max_bounces", 1
                            )
                            for mesh in meshes
                        ]
                    ),
                ),
                sort_keys=True,
                allow_nan=False,
            ).encode()
            project = (
                self.directory / f"studio-{hashlib.sha256(settings).hexdigest()}.vkgs"
            )
            if not project.exists():
                atomic_bytes(project, settings)
            if not self.renderer.load_scene(str(project)):
                raise RuntimeError("Policy camera lighting initialization failed")
            self.renderer.set_pipeline(2)
            self.renderer.set_dlss(True, 2)
            self.renderer.set_lighting(True)
            self.renderer.set_shadows(2)
            configure_lighting(self.renderer)
            self.meshes = meshes
            self.parents = model.shape_body.numpy().astype(int)
            self.previous_poses = {}
            self.warmup = []
            self.handles = []
            self.dynamic = {}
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
            self.closed = False
            for name, mesh in zip(self.labels, meshes, strict=True):
                if name in deformables:
                    handle, native_mesh = self._dynamic_mesh(mesh)
                    self.dynamic[name] = native_mesh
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
            self.renderer.flush_scene_updates()
        except BaseException:
            release_renderer(self.renderer)
            raise

    def _dynamic_mesh(self, mesh):
        flat = np.asarray(mesh.triangles, dtype=np.float32).reshape(-1, 3)
        normals = np.repeat(mesh.face_normals, 3, axis=0).astype(np.float32)
        indices = np.arange(len(flat), dtype=np.uint32)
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
            # Native add_mesh uses image coordinates, unlike glTF.
            uv[:, 1] = 1 - uv[:, 1]
            pixels = (
                np.asarray(image.convert("RGB"))
                if image is not None
                else np.full((1, 1, 3), 255, np.uint8)
            )
            digest = hashlib.sha256(
                str(pixels.shape).encode() + pixels.tobytes()
            ).hexdigest()
            path = self.directory / f"texture-{digest}.png"
            if not path.exists():
                encoded = io.BytesIO()
                Image.fromarray(pixels).save(encoded, format="PNG")
                atomic_bytes(path, encoded.getvalue())
            native = self.renderer.add_mesh(
                flat,
                indices,
                normals=normals,
                texcoords0=uv,
                material={
                    "base_color_texture": str(path),
                    "base_color": [1, 1, 1],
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
                flat, indices, normals, color.tolist(), 0.7, 0, True
            )
        return self.renderer.add_instance(native, np.eye(4, dtype=np.float32)), native

    def set_vertices(self, name, vertices, faces):
        flat = np.asarray(vertices[faces], np.float32).reshape(-1, 3)
        if not self.renderer.update_mesh_vertices(self.dynamic[name], flat):
            raise RuntimeError(f"Policy camera could not update {name}")
        self.revision += 1

    def replace_mesh(self, name, vertices, faces):
        """Register a dynamic visual again with a buffer of another size.

        The native mesh and instance are replaced with the same colour and
        material; the next capture submits the instance's pose and visibility.
        """
        index = self.labels.index(name)
        previous = self.meshes[index]
        updated = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        updated.visual.face_colors = previous.visual.face_colors[0]
        updated.metadata.update(previous.metadata)
        self.renderer.remove_instance(self.handles[index])
        self.renderer.flush_scene_updates()
        self.renderer.remove_mesh(self.dynamic.pop(name))
        handle, self.dynamic[name] = self._dynamic_mesh(updated)
        if handle < 0:
            raise RuntimeError(f"Policy camera rejected visual {name}")
        self.handles[index] = handle
        self.meshes[index] = updated
        self.visible = None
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
        mesh = self.meshes[index]
        vertices = np.asarray(mesh.triangles).reshape(-1, 3)
        coordinates = (
            np.asarray(mesh.visual.uv)[mesh.faces].reshape(-1, 2)
            if uv is None and mesh.visual.kind == "texture"
            else uv
        )
        if coordinates is None:
            coordinates = np.zeros((len(vertices), 2))
        updated = trimesh.Trimesh(
            vertices=vertices,
            faces=np.arange(len(vertices)).reshape(-1, 3),
            process=False,
        )
        updated.visual = trimesh.visual.texture.TextureVisuals(
            uv=coordinates,
            material=trimesh.visual.material.PBRMaterial(
                baseColorTexture=Image.fromarray(np.rint(pixels * 255).astype(np.uint8))
            ),
        )
        self.renderer.remove_instance(self.handles[index])
        old = self.dynamic.pop(body, None)
        if old is not None:
            self.renderer.flush_scene_updates()
            self.renderer.remove_mesh(old)
        self.handles[index], self.dynamic[body] = self._dynamic_mesh(updated)
        self.visible = None
        self.texture_keys[body] = key
        self.revision += 1

    def capture(self, matrices, measured, flags, stamp, *, gbuffer=()):
        """RGB per camera; cameras named in ``gbuffer`` also return capture buffers.

        The G-buffer (``GBUFFER_CHANNELS``; DLSS internal resolution, float32
        RGBA) is read after the same accumulated frame as the RGB. Motion
        vectors stay internal to each camera history. Metric depth comes from
        the CUDA geometric sensor.
        """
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
            # A changed image at the same timestamp, or a rewind, is a cut.
            # Unchanged repeat observations above still reuse their owned RGB.
            self.renderer.reset_history()
        self.gbuffers = {}
        started = time.perf_counter()
        if self.visible is None or not np.array_equal(flags, self.visible):
            import newton

            for handle, flag in zip(self.handles, flags, strict=True):
                self.renderer.set_instance_visible(
                    handle, bool(int(flag) & int(newton.ShapeFlags.VISIBLE))
                )
            self.visible = flags.copy()
        # Keep the native CPU scene and its per-camera motion snapshots in sync.
        # The existing measured snapshot already contains these body poses; do
        # not submit GPU-only transforms that leave native history at load poses.
        dirty_handles = []
        dirty_matrices = []
        dirty_poses = []
        for handle, parent in zip(self.handles, self.parents, strict=True):
            pose = measured[parent] if parent >= 0 else np.array([0, 0, 0, 0, 0, 0, 1])
            if handle not in self.previous_poses or not np.array_equal(
                self.previous_poses[handle], pose
            ):
                matrix = renderer_matrix(pose) if parent >= 0 else Z_TO_Y
                dirty_handles.append(handle)
                dirty_matrices.append(matrix)
                dirty_poses.append(pose.copy())
        if dirty_handles:
            if not self.renderer.set_instance_transforms(
                np.asarray(dirty_handles, dtype=np.int32),
                np.asarray(dirty_matrices, dtype=np.float32),
            ):
                raise RuntimeError("Policy camera rejected measured instance poses")
            # Cache only poses the native scene accepted.
            self.previous_poses.update(zip(dirty_handles, dirty_poses, strict=True))
        uploaded = time.perf_counter()
        batched = (
            self.batch_rgb
            and self.previous_key is not None
            and stamp > self.previous_key[1]
            and not gbuffer
            and len(self.cameras) > 1
            and all((c["width"], c["height"]) == self.size for c in self.cameras)
        )
        result, timings = self._capture_rgb(matrices, gbuffer, batched=batched)
        self.timings.append(
            {
                "pose_seconds": uploaded - started,
                "rgb_seconds": time.perf_counter() - uploaded,
                **timings,
            }
        )
        self.previous_key = key
        self.previous_rgb = {k: v.copy() for k, v in result.items()}
        return result

    def _capture_rgb(self, matrices, gbuffer, *, batched):
        result = {}
        pending = deque()
        render_seconds = 0.0
        readback_seconds = 0.0
        ticket_readback_seconds = 0.0
        gbuffer_seconds = 0.0
        rotation = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])

        def collect():
            nonlocal ticket_readback_seconds
            camera, ticket = pending[0]
            started = time.perf_counter()
            pixels = self.renderer.collect_rgba(ticket)
            pending.popleft()
            result[camera["id"]] = respond(
                pixels[..., :3].copy(), camera.get("response")
            )
            ticket_readback_seconds += time.perf_counter() - started

        try:
            # Slot zero belongs to the renderer's scene-loading/default view.
            # Explicit cameras start with fresh histories independent of that view.
            for slot, camera in enumerate(self.cameras, start=1):
                size = (camera["width"], camera["height"])
                if size != self.size:
                    self.renderer.resize(*size)
                    self.size = size
                needs_warmup = self.renderer.select_camera_history(slot)
                matrix = np.asarray(matrices[camera["id"]])
                eye = rotation @ matrix[:3, 3]
                forward = rotation @ matrix[:3, 2]
                up = -rotation @ matrix[:3, 1]
                intr = camera["intrinsics"]
                self.renderer.set_camera_lookat(
                    eye.tolist(), (eye + forward).tolist(), up.tolist(), 45
                )
                self.renderer.set_camera_intrinsics(
                    intr["fx"],
                    intr["fy"],
                    intr["cx"],
                    intr["cy"],
                    *size,
                    camera.get("near_clip", 0.001),
                    camera.get("far_clip", 100.0),
                    intr.get("skew", 0.0),
                )
                if needs_warmup:
                    while pending:
                        collect()
                    warmup_started = time.perf_counter()
                    for _ in range(4):
                        if render_lighting(self.renderer) is False:
                            raise RuntimeError("Policy camera lighting warmup failed")
                    self.warmup.append(
                        dict(
                            camera=camera["id"],
                            frames=4,
                            spp=DEFAULT_SPP,
                            seconds=time.perf_counter() - warmup_started,
                        )
                    )
                # Counter deltas exclude warmup without resetting temporal state.
                before = self.renderer.render_stats()
                render_started = time.perf_counter()
                if batched:
                    ticket = self.renderer.enqueue_lighting(1, DEFAULT_SPP)
                    pending.append((camera, ticket))
                elif render_lighting(self.renderer) is False:
                    raise RuntimeError("Policy camera lighting render failed")
                render_seconds += time.perf_counter() - render_started
                counters = self.renderer.render_stats()
                for name in self.stats:
                    self.stats[name] += counters[name] - before[name]
                if batched:
                    if len(pending) == 2:
                        collect()
                    continue
                readback_started = time.perf_counter()
                output = self.renderer.export_cuda_rgba()
                if output["cuda_id"] != self.device.ordinal:
                    raise RuntimeError("Vulkan output is on a different CUDA device")
                image = wp.from_dlpack(output["dlpack"])
                wp.get_stream(self.device).wait_stream(
                    wp.Stream(self.device, cuda_stream=0)
                )
                result[camera["id"]] = respond(
                    image.numpy()[..., :3].copy(), camera.get("response")
                )
                readback_seconds += time.perf_counter() - readback_started
                if camera["id"] in gbuffer:
                    gbuffer_started = time.perf_counter()
                    buffers = self.renderer.readback_capture_buffers(GBUFFER_CHANNELS)
                    self.gbuffers[camera["id"]] = {
                        name: np.asarray(value) for name, value in buffers.items()
                    }
                    gbuffer_seconds += time.perf_counter() - gbuffer_started
            while pending:
                collect()
        except BaseException:
            # Release outstanding staging slots before a later capture can use them.
            for _, ticket in pending:
                with suppress(Exception):
                    self.renderer.collect_rgba(ticket)
            raise

        timings = {
            "render_seconds": render_seconds,
            "interop_readback_seconds": readback_seconds,
            "gbuffer_readback_seconds": gbuffer_seconds,
        }
        if batched:
            timings["ticket_readback_seconds"] = ticket_readback_seconds
        return result, timings

    def close(self):
        if not self.closed:
            release_renderer(self.renderer)
            self.closed = True
