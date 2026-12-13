"""Vulkan policy RGB and CUDA geometric depth from measured state."""

import copy
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from sim_exam.core.assets import material_export_scene, visual_mesh
from sim_exam.core.lens import LensWarp, common_margin
from sim_exam.core.scene import canonical_hash
from sim_exam.core.station import robot_link_poses
from sim_exam.core.visual_motion import VisualMotion, render_asset
from sim_exam.paths import asset_root


@dataclass
class CameraFrame:
    """Administrative camera data; only ``policy_observation`` filters policy input."""

    frames: dict
    camera_matrices: dict
    intrinsics: dict
    shape_ids: np.ndarray
    shape_labels: tuple
    time: float
    physics_frame: int


def material_parts(mesh):
    """Split an authored multi-material visual into single-material meshes."""
    if mesh.visual.kind == "texture" and isinstance(
        mesh.visual.material, trimesh.visual.material.MultiMaterial
    ):
        return list(material_export_scene(mesh).geometry.values())
    return [mesh]


def robot_visuals(scene, physical_labels):
    """Bind URDF visuals through fixed ancestors retained by the physics model.

    Override parts may supply a local 4x4 ``transform`` after the URDF visual
    origin; omitted transforms are identity. The part transform also enters
    ``visual_source`` so cached mesh exports track the hardware mounting pose.
    """
    for robot in scene.robots:
        path = asset_root() / robot["urdf"]
        document = ET.parse(path).getroot()
        joints = {j.find("child").get("link"): j for j in document.findall("joint")}
        poses = robot_link_poses(robot)
        for link in document.findall("link"):
            name = link.get("name")
            if not link.findall("visual"):
                continue
            ancestor = name
            while f"{robot['id']}/{ancestor}" not in physical_labels:
                joint = joints.get(ancestor)
                if joint is None:
                    ancestor = None
                    break
                if joint.get("type") != "fixed":
                    raise ValueError(
                        f"No physical link can drive the visual {robot['id']}/{name}"
                    )
                ancestor = joint.find("parent").get("link")
            fixed = (
                np.linalg.inv(poses[ancestor]) @ poses[name]
                if ancestor
                else poses[name]
            )
            for index, visual in enumerate(link.findall("visual")):
                descriptor = visual.find("geometry/mesh")
                if descriptor is None:
                    raise ValueError(
                        "Piper visual loading requires its authored mesh geometry"
                    )
                override = robot.get("visual_overrides", {}).get(name)
                origin = visual.find("origin")
                transform = np.eye(4)
                if origin is not None:
                    transform[:3, 3] = np.fromstring(
                        origin.get("xyz", "0 0 0"), sep=" "
                    )
                    transform[:3, :3] = Rotation.from_euler(
                        "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                    ).as_matrix()
                color = visual.find("material/color")
                rgb = (
                    np.fromstring(color.get("rgba"), sep=" ")[:3]
                    if color is not None
                    else np.array([0.3] * 3)
                )
                parts = override.get("parts", [override]) if override else [None]
                for part_index, part in enumerate(parts):
                    mesh = trimesh.load(
                        asset_root() / part["path"]
                        if part
                        else path.parent / descriptor.get("filename"),
                        force="mesh",
                    )
                    mesh.apply_scale(
                        np.fromstring(descriptor.get("scale", "1 1 1"), sep=" ")
                    )
                    part_transform = (
                        np.asarray(part.get("transform", np.eye(4)), dtype=float)
                        if part
                        else np.eye(4)
                    )
                    mesh.apply_transform(fixed @ transform @ part_transform)
                    if part:
                        mesh.metadata["preserve_material"] = True
                        mesh.metadata["visual_source"] = part
                    else:
                        mesh.visual.face_colors = np.r_[
                            np.rint(rgb * 255).astype(np.uint8), 255
                        ]
                    label = f"{robot['id']}/{name}/visual_{index}"
                    if len(parts) > 1:
                        label += f"/part_{part_index}"
                    yield (
                        label,
                        f"{robot['id']}/{ancestor}" if ancestor else None,
                        mesh,
                    )


class CameraRenderer:
    """CUDA visual renderer; physics may run on CPU or GPU.

    Capture copies measured rigid poses through the CPU. It never steps physics
    or reads goal poses. Meshes and materials are built once per asset.
    """

    def __init__(
        self,
        scene,
        physical_labels,
        *,
        device="cuda:0",
        deformables=(),
        physical_poses=None,
    ):
        import newton
        import warp as wp

        from simphysica.output import CameraSpec, build_tiled_camera_viewer

        self.physical_poses = physical_poses
        self.scene = copy.deepcopy(scene)
        self.scene_hash = scene.scene_hash
        self.device = wp.get_device(device)
        if not self.device.is_cuda:
            raise ValueError("Native task cameras require a CUDA visual device")
        self.physical_labels = tuple(physical_labels)
        self.visual_motion = VisualMotion(scene)
        self.visual_time = None
        self.labels = self.physical_labels + tuple(self.visual_motion.parts)
        self.body_ids = {name: index for index, name in enumerate(self.labels)}
        self.cache, self.materials = {}, []
        self.deformables = {}
        self.depth_factors = {}
        self.sources = {b["id"]: b for b in self.scene.bodies}
        builder = newton.ModelBuilder()
        for name in self.labels:
            builder.add_body(label=name, mass=1, inertia=np.eye(3), is_kinematic=True)
        cfg = newton.ModelBuilder.ShapeConfig(
            density=0, has_shape_collision=False, is_visible=True
        )
        for body in scene.bodies:
            # A hidden instance still shades the RGB image (the hidden station
            # floor changed pixels by up to 22 of 255), so it gets no shapes.
            if "initial_state_only" in body.get("tags", []) or not body.get(
                "visible", True
            ):
                continue
            asset = render_asset(scene.assets[body["asset_id"]])
            key = canonical_hash(asset)
            if key not in self.cache:
                mesh = visual_mesh(asset)
                # One camera material holds one texture: authored multi-material
                # visuals become one shape per material on the same body.
                self.cache[key] = [
                    self._material(part) for part in material_parts(mesh)
                ]
            for index, (native, material) in enumerate(self.cache[key]):
                label = body["id"] if index == 0 else f"{body['id']}/material_{index}"
                if asset.get("particle_radius"):
                    builder.add_shape_sphere(
                        body=self.body_ids[body["id"]],
                        radius=asset["particle_radius"],
                        cfg=cfg,
                        label=label,
                    )
                else:
                    builder.add_shape_mesh(
                        body=self.body_ids[body["id"]],
                        mesh=native,
                        cfg=cfg,
                        label=label,
                    )
                self.materials.append(material)
        for label, asset in self.visual_motion.parts.items():
            native, material = self._material(visual_mesh(asset))
            builder.add_shape_mesh(
                body=self.body_ids[label], mesh=native, cfg=cfg, label=label
            )
            self.materials.append(material)
        for label, parent, mesh in robot_visuals(scene, self.body_ids):
            for index, part in enumerate(material_parts(mesh)):
                native, material = self._material(part)
                builder.add_shape_mesh(
                    body=self.body_ids[parent] if parent else -1,
                    mesh=native,
                    cfg=cfg,
                    label=label if index == 0 else f"{label}/material_{index}",
                )
                self.materials.append(material)
        for descriptor in deformables:
            name, parent = descriptor["name"], descriptor["body"]
            if name in builder.shape_label or parent not in self.body_ids:
                raise ValueError(
                    "Deformable visual needs a unique name and a measured parent body"
                )
            vertices = np.asarray(descriptor["vertices"], dtype=np.float32)
            faces = np.asarray(descriptor["triangles"])
            if (
                vertices.ndim != 2
                or vertices.shape[1] != 3
                or len(vertices) < 3
                or not np.isfinite(vertices).all()
                or faces.ndim != 2
                or faces.shape[1] != 3
                or not len(faces)
                or not np.issubdtype(faces.dtype, np.integer)
                or faces.min() < 0
                or faces.max() >= len(vertices)
            ):
                raise ValueError(
                    "Deformable visual needs finite Nx3 vertices and valid Mx3 triangle indices"
                )
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
            color = np.asarray(descriptor.get("color", [180, 160, 130, 255]))
            if (
                color.shape not in {(3,), (4,)}
                or not np.isfinite(color).all()
                or np.any((color < 0) | (color > 255))
            ):
                raise ValueError("Deformable color must be RGB/RGBA in [0,255]")
            mesh.visual.face_colors = color.astype(np.uint8)
            if "material" in descriptor:
                mesh.metadata["renderer_material"] = descriptor["material"]
            if "texture" in descriptor:
                from sim_exam.core.assets import texture_mesh

                mesh = texture_mesh(
                    mesh, descriptor["texture"], descriptor["texture_uv"]
                )
            native, material = self._material(mesh)
            index = builder.add_shape_mesh(
                body=self.body_ids[parent], mesh=native, cfg=cfg, label=name
            )
            self.materials.append(material)
            self.deformables[name] = {
                "native": native,
                "faces": faces.copy(),
                "shape": vertices.shape,
                "index": index,
                "rebuild_bvh": descriptor.get("rebuild_bvh", False),
            }
        self.model = builder.finalize(device=self.device)
        self.state = self.model.state()
        self.initial_flags = self.model.shape_flags.numpy().copy()
        self.visible_flags = self.initial_flags.copy()
        self.viewer = build_tiled_camera_viewer(enable_shadows=False)
        # Distorted cameras render a pinhole canvas (core/lens.py); one margin
        # keeps every tile the same size.
        margin = common_margin(scene.cameras)
        self.lenses = {
            camera["id"]: LensWarp(camera, margin=margin) for camera in scene.cameras
        }
        canvas = copy.deepcopy(self.scene)
        canvas.cameras = [
            {
                **camera,
                "width": self.lenses[camera["id"]].canvas_size[0],
                "height": self.lenses[camera["id"]].canvas_size[1],
                "intrinsics": self.lenses[camera["id"]].canvas_intrinsics,
                "distortion": None,
            }
            for camera in canvas.cameras
        ]
        try:
            self.viewer.set_model(self.model)
            for camera in canvas.cameras:
                intr = camera["intrinsics"]
                mount = camera.get("mount_body")
                transform = np.asarray(
                    camera["mount_transform"] if mount else camera["camera_to_world"]
                ) @ np.diag([1, -1, -1, 1])
                if (
                    not np.isfinite(transform).all()
                    or not np.allclose(transform[3], [0, 0, 0, 1])
                    or not np.allclose(
                        transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-6
                    )
                    or np.linalg.det(transform[:3, :3]) < 0
                ):
                    raise ValueError(
                        "Camera extrinsics must be finite rigid transforms"
                    )
                self.viewer.add_camera(
                    CameraSpec(
                        name=camera["id"],
                        width=camera["width"],
                        height=camera["height"],
                        near=camera.get("near_clip", 0.001),
                        far=camera.get("far_clip", 100.0),
                        position=tuple(transform[:3, 3]),
                        orientation=tuple(
                            Rotation.from_matrix(transform[:3, :3]).as_quat()
                        ),
                        intrinsics=(
                            intr["fx"],
                            intr.get("skew", 0),
                            intr["cx"],
                            0,
                            intr["fy"],
                            intr["cy"],
                            0,
                            0,
                            1,
                        ),
                        mount_body_ids=(self.body_ids[mount],) if mount else None,
                    )
                )
        except BaseException:
            self.viewer.close()
            raise
        from sim_exam.core.policy_renderer import PolicyRenderer

        try:
            self.rgb_renderer = PolicyRenderer(
                canvas, self.model, self.materials, self.deformables
            )
        except BaseException:
            self.viewer.close()
            raise
        self.closed = False

    def _material(self, mesh):
        import newton

        vertices = np.asarray(mesh.triangles).reshape(-1, 3).astype(np.float32)
        native = newton.Mesh(
            vertices, np.arange(len(vertices), dtype=np.int32), compute_inertia=False
        )
        return native, mesh.copy()

    def set_mesh_vertices(self, name, vertices, triangles=None):
        """Update a measured visual, in its parent body's metres.

        Vertices, mesh BVHs, top-level local bounds and normals are updated on
        the visual device. No physical model, body pose or time is modified.
        The topology is fixed, except that a reconstructed surface
        (``rebuild_bvh``) may pass ``triangles`` other than its current ones:
        the visual is then registered again with that buffer, and its motion
        history in the RGB renderer starts over.
        """
        import warp as wp

        if self.closed:
            raise RuntimeError("Camera renderer is closed")
        if name not in self.deformables:
            raise ValueError(f"Unknown deformable camera visual: {name}")
        entry = self.deformables[name]
        points = np.asarray(vertices, dtype=np.float32)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or (triangles is None and points.shape != entry["shape"])
            or not np.isfinite(points).all()
        ):
            raise ValueError("Updated vertices must preserve shape and be finite")
        if triangles is not None:
            faces = np.asarray(triangles)
            if (
                not entry["rebuild_bvh"]
                or faces.ndim != 2
                or faces.shape[1] != 3
                or not len(faces)
                or not np.issubdtype(faces.dtype, np.integer)
                or faces.min() < 0
                or faces.max() >= len(points)
            ):
                raise ValueError(
                    "Only a reconstructed surface takes new triangles, which "
                    "must index its vertices"
                )
            if faces.shape != entry["faces"].shape or not np.array_equal(
                faces, entry["faces"]
            ):
                self._replace_surface(name, points, faces)
        if points.shape != entry["shape"]:
            raise ValueError("Updated vertices must preserve shape and be finite")
        triangles = points[entry["faces"]]
        flat = triangles.reshape(-1, 3)
        mesh = entry["native"].mesh
        mesh.points.assign(flat)
        if entry["rebuild_bvh"]:
            # Reconstructed surfaces reuse a fixed buffer but reorder triangles
            # and activate formerly degenerate slots. Refitting their original
            # BVH leaves overlapping bounds and makes ray queries very slow.
            # Unused slots collapse to a point and no ray can hit them, so only
            # the occupied ones enter the rebuilt BVH and the bounds: over all
            # slots, the cost grows with the buffer's capacity, not the surface.
            occupied = np.flatnonzero(
                np.any(triangles[:, 1:] != triangles[:, :1], axis=(1, 2))
            )
            if not len(occupied):
                occupied = np.zeros(1, dtype=np.int64)
            indices = (occupied[:, None] * 3 + np.arange(3)).astype(np.int32)
            with wp.ScopedDevice(self.device):
                rebuilt = wp.Mesh(
                    points=mesh.points,
                    velocities=mesh.velocities,
                    indices=wp.array(indices.ravel(), dtype=wp.int32),
                )
            sources = self.model.shape_source_ptr.numpy()
            sources[entry["index"]] = rebuilt.id
            self.model.shape_source_ptr.assign(sources)
            entry["native"].mesh = rebuilt
            hull = triangles[occupied].reshape(-1, 3)
            self.rgb_renderer.set_vertices(
                name,
                points,
                entry["faces"],
                rebuild_bvh=True,
                active_indices=indices.ravel(),
            )
        else:
            mesh.refit()
            hull = flat
            self.rgb_renderer.set_vertices(name, points, entry["faces"])
        bounds = self.model.bvh_shape_bounds.numpy()
        bounds[entry["index"], 0] = hull.min(axis=0) - 1e-7
        bounds[entry["index"], 1] = hull.max(axis=0) + 1e-7
        self.model.bvh_shape_bounds.assign(bounds)

    def _replace_surface(self, name, points, faces):
        """Give a reconstructed surface a new triangle buffer in both renderers.

        The geometric mesh gets new point arrays; set_mesh_vertices then fills
        them and builds its BVH. The RGB renderer registers the visual again.
        """
        import warp as wp

        entry = self.deformables[name]
        flat = points[faces].reshape(-1, 3)
        with wp.ScopedDevice(self.device):
            entry["native"].mesh = wp.Mesh(
                points=wp.array(flat, dtype=wp.vec3),
                velocities=wp.zeros(len(flat), dtype=wp.vec3),
                indices=wp.array(np.arange(3, dtype=np.int32)),
            )
        entry.update(faces=faces.copy(), shape=points.shape)
        self.rgb_renderer.replace_mesh(name, points, faces)

    def set_body_texture(self, body, rgb, *, uv=None):
        """Upload one body's measured RGB texture; no physics or time advances.

        rgb is finite float RGB in [0,1], shape (height,width,3). Optional UVs
        are per triangle vertex, shape (triangle_count*3,2), matching visual_mesh.
        Textures are copied onto this renderer's CUDA device, never shared back
        into another instance of the same cached asset.
        """
        if self.closed:
            raise RuntimeError("Camera renderer is closed")
        try:
            index = list(self.model.shape_label).index(body)
        except ValueError:
            raise ValueError(f"Unknown camera visual body: {body}") from None
        pixels = np.asarray(rgb, dtype=np.float32)
        if (
            pixels.ndim != 3
            or pixels.shape[2] != 3
            or min(pixels.shape[:2]) < 1
            or not np.isfinite(pixels).all()
            or pixels.min() < 0
            or pixels.max() > 1
        ):
            raise ValueError("Texture must be nonempty finite RGB in [0,1]")
        coordinates = None if uv is None else np.asarray(uv, dtype=np.float32)
        if coordinates is not None and (
            coordinates.shape != (len(self.materials[index].faces) * 3, 2)
            or not np.isfinite(coordinates).all()
        ):
            raise ValueError(
                "UVs must match the visual triangle vertices and be finite"
            )
        self.rgb_renderer.set_texture(body, pixels, coordinates)

    def capture(self, state, *, gbuffer=()):
        import newton
        import warp as wp

        if self.closed:
            raise RuntimeError("Camera renderer is closed")
        if (
            state.get("metadata", {}).get("scene_hash", self.scene_hash)
            != self.scene_hash
        ):
            raise ValueError("Camera state does not belong to this scene")
        measured = {
            name: [
                *state["bodies"][name]["position"],
                *state["bodies"][name]["quaternion"],
            ]
            for name in self.physical_labels
        }
        if self.visual_time is not None and state["time"] < self.visual_time:
            self.visual_motion = VisualMotion(self.scene)
        derived = self.visual_motion.update(measured)
        self.visual_time = state["time"]
        combined = {**measured, **derived}
        poses = np.asarray([combined[name] for name in self.labels], dtype=np.float32)
        if not np.isfinite(poses).all() or np.any(
            np.linalg.norm(poses[:, 3:], axis=1) < 1e-8
        ):
            raise ValueError(
                "Camera body poses must be finite with nonzero quaternions"
            )
        if (
            not np.isfinite(state["time"])
            or not np.isfinite(state["physics_frame"])
            or state["time"] < 0
            or state["physics_frame"] < 0
        ):
            raise ValueError(
                "Camera time and physics frame must be nonnegative and finite"
            )
        if self.physical_poses is None:
            self.state.body_q.assign(poses)
        else:
            wp.copy(
                self.state.body_q,
                self.physical_poses(),
                count=len(self.physical_labels),
            )
            if len(self.labels) > len(self.physical_labels):
                wp.copy(
                    self.state.body_q,
                    wp.array(
                        poses[len(self.physical_labels) :],
                        dtype=wp.transform,
                        device=self.device,
                    ),
                    dest_offset=len(self.physical_labels),
                )
        flags = self.initial_flags.copy()
        for index, name in enumerate(self.model.shape_label):
            parent = self.visual_motion.parents.get(name, name.split("/material_")[0])
            source = self.sources.get(parent)
            if source is not None and (
                not source.get("visible", True)
                or not state["bodies"][parent].get("active", True)
            ):
                flags[index] = int(flags[index]) & ~int(newton.ShapeFlags.VISIBLE)
        self.model.shape_flags.assign(flags)
        if not np.array_equal(flags, self.visible_flags):
            self.model.bvh_build_shapes(self.state)
            self.visible_flags = flags.copy()
        self.viewer.set_physics_metadata(state["physics_frame"], state["time"])
        self.viewer.sync_camera_mounts(self.state)
        batch = self.viewer.capture(outputs=("depth", "instance_id"))
        rays = np.ascontiguousarray(batch.depth[0])
        ids = np.ascontiguousarray(batch.instance_id[0])
        transforms = {
            name: (batch.camera_to_world[0, index] @ np.diag([1, -1, -1, 1])).tolist()
            for index, name in enumerate(batch.camera_names)
        }
        colors = self.rgb_renderer.capture(
            transforms,
            poses,
            flags,
            (state["physics_frame"], state["time"]),
            gbuffer=gbuffer,
        )
        frames, matrices, shape_ids = {}, {}, []
        for index, name in enumerate(batch.camera_names):
            if name not in self.depth_factors:
                height, width = rays[index].shape
                y, x = np.indices((height, width), dtype=np.float32)
                pixels = np.stack((x + 0.5, y + 0.5, np.ones_like(x)), axis=-1)
                directions = pixels @ np.linalg.inv(batch.intrinsics[0, index]).T
                self.depth_factors[name] = (
                    1 / np.linalg.norm(directions, axis=-1)
                ).astype(np.float32)
            lens = self.lenses[name]
            optical = rays[index] * self.depth_factors[name]
            frames[name] = {
                "rgb": lens.apply(colors[name]),
                "depth": lens.apply(optical.astype(np.float32), nearest=True),
            }
            if name in gbuffer:
                frames[name]["gbuffer"] = {
                    key: lens.apply(value, nearest=True)
                    for key, value in self.rgb_renderer.gbuffers[name].items()
                }
            shape_ids.append(lens.apply(ids[index], nearest=True))
            matrix = np.array(batch.intrinsics[0, index], dtype=float)
            matrix[:2, 2] -= lens.margin
            matrices[name] = matrix.tolist()
        return CameraFrame(
            frames,
            transforms,
            matrices,
            np.stack(shape_ids),
            tuple(self.model.shape_label),
            float(batch.timestamp),
            int(batch.physics_frame),
        )

    def close(self):
        if not self.closed:
            self.rgb_renderer.close()
            self.viewer.close()
            self.viewer = None
            self.closed = True
            self.cache.clear()
            self.materials.clear()
            self.state = self.model = None
