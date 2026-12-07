"""Build workcell appearance and calibrated camera hardware collision parts."""

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sim_exam.paths import asset_root, source_path  # noqa: E402

ASSETS = asset_root()
DEST = ASSETS / "station/appearance"
CAD = ASSETS / "station/source"
METAL = ASSETS / "common/material-sources/metal050a"
spec = importlib.util.spec_from_file_location(
    "palette", ROOT / "scripts/assets/palette.py"
)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
ROT = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)


def cad_part(indices, size):
    meta = json.loads((CAD / "assembly.json").read_text())["meshes"]
    data = (CAD / "assembly.bin").read_bytes()
    parts = []
    for index in indices:
        p = meta[index]

        def read(key, dtype):
            return (
                np.frombuffer(
                    data, dtype=dtype, count=p[key]["length"], offset=p[key]["offset"]
                )
                .reshape(-1, 3)
                .copy()
            )

        mesh = trimesh.Trimesh(
            vertices=read("position", "<f4") @ ROT.T,
            faces=read("index", "<u4"),
            process=False,
        )
        parts.append(mesh)
    m = trimesh.util.concatenate(parts)
    m.vertices -= m.bounds.mean(0)
    m.vertices *= np.asarray(size) / m.extents
    return m


def textured(mesh, color, rough=0.4, metal=0.0, normal=None, uv_scale=(1, 1)):
    faces = mesh.faces
    verts = mesh.vertices[faces].reshape(-1, 3)
    uv = []
    for triangle, n in zip(mesh.triangles, mesh.face_normals):
        axes = np.delete(np.arange(3), np.argmax(abs(n)))
        uv.extend(triangle[:, axes] * uv_scale)
    m = trimesh.Trimesh(
        vertices=verts,
        faces=np.arange(len(verts)).reshape(-1, 3),
        vertex_normals=mesh.vertex_normals[faces].reshape(-1, 3),
        process=False,
    )
    m.visual = trimesh.visual.texture.TextureVisuals(
        uv=np.asarray(uv),
        material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=color,
            normalTexture=normal,
            metallicFactor=metal,
            roughnessFactor=rough,
        ),
    )
    return m


def rounded_box(size, radius):
    pieces = []
    half = np.array(size) / 2 - radius
    sphere = trimesh.creation.icosphere(subdivisions=1, radius=radius)
    for sign in np.ndindex(2, 2, 2):
        m = sphere.copy()
        m.apply_translation(half * (np.array(sign) * 2 - 1))
        pieces.append(m.vertices)
    return trimesh.convex.convex_hull(np.vstack(pieces))


def coloured(parts):
    meshes = []
    colors = []
    metals = []
    roughs = []
    for m, c, metal, rough in parts:
        meshes.append(m)
        colors.extend([c] * len(m.faces))
        metals.extend([metal] * len(m.faces))
        roughs.extend([rough] * len(m.faces))
    return helper.palette_mesh(
        trimesh.util.concatenate(meshes), np.asarray(colors), metals, roughs
    )


def box(size, xyz=(0, 0, 0), r=0.002):
    m = rounded_box(size, min(r, min(size) / 3))
    m.apply_translation(xyz)
    return m


def cable(points, radius=0.0025):
    samples = CubicSpline(np.arange(len(points)), points, axis=0)(
        np.linspace(0, len(points) - 1, 120)
    )
    tangent = np.gradient(samples, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    u = np.cross(tangent, [0, 1, 0])
    u /= np.linalg.norm(u, axis=1)[:, None]
    v = np.cross(tangent, u)
    angle = np.arange(12) * np.pi / 6
    vertices = samples[:, None, :] + radius * (
        u[:, None, :] * np.cos(angle)[None, :, None]
        + v[:, None, :] * np.sin(angle)[None, :, None]
    )
    faces = []
    for row in range(len(samples) - 1):
        for col in range(12):
            a = row * 12 + col
            b = row * 12 + (col + 1) % 12
            faces.extend([[a, b, a + 12], [b, b + 12, a + 12]])
    return trimesh.Trimesh(vertices=vertices.reshape(-1, 3), faces=faces, process=False)


def write_station_cables():
    """Route the decorative sensor lead behind the calibrated optical centre."""
    from sim_exam.core.scene import Scene
    from sim_exam.core.station import add_station

    scene = Scene("station-assets", 1, 0, "test", "Station assets", {"params": {}})
    add_station(scene, appearance=False)
    camera = next(c for c in scene.cameras if c["id"] == "top")
    pose = np.asarray(camera["camera_to_world"])
    socket = (pose @ [0.0775, 0, -0.006, 1])[:3].tolist()
    behind = (pose @ [0.09, -0.02, -0.035, 1])[:3].tolist()
    column = next(b for b in scene.bodies if b["id"] == "column")
    x, y, z = column["position"]
    top = z + scene.assets["column"]["size"][2] / 2
    camera_points = [
        socket,
        behind,
        [x - 0.019, y + 0.019, top - 0.025],
        [x - 0.019, y + 0.019, 0.30],
        [x - 0.019, y + 0.019, 0.025],
    ]
    coloured([(cable(camera_points), [17, 19, 22], 0.0, 0.5)]).export(
        DEST / "station_cables.glb"
    )
    return {
        "camera_to_world": camera["camera_to_world"],
        "points_world_m": camera_points,
        "scope": "Decorative routing behind the calibrated sensor, not a measured cable reconstruction",
    }


def d435i_model():
    """Official-derived mesh expressed in its RGB optical frame, in metres."""
    root = source_path("sensors/realsense-d435i/menagerie")
    # RealSense's URDF places the RGB optical frame 32.5 mm from the mesh
    # centreline and 4.3 mm behind the front plate. Optical x/y are reversed
    # relative to the vendor mesh; z points out through the lenses.
    optical_from_mesh = np.diag([-1.0, -1.0, 1.0, 1.0])
    optical_from_mesh[:3, 3] = [0.0325, 0, 0.0043]
    finishes = [
        ([0.012, 0.016, 0.022], 0.0, 0.10),
        ([0.045, 0.15, 0.065], 0.2, 0.12),
        ([0.45, 0.48, 0.50], 0.9, 0.24),
        ([0.012, 0.016, 0.022], 0.0, 0.10),
        ([0.08, 0.09, 0.10], 0.1, 0.38),
        ([0.009, 0.012, 0.016], 0.05, 0.16),
        ([0.009, 0.012, 0.016], 0.05, 0.16),
        ([0.025, 0.007, 0.012], 0.0, 0.08),
        ([0.55, 0.59, 0.63], 0.95, 0.28),
    ]
    scene = trimesh.Scene()
    for index, (color, metal, rough) in enumerate(finishes):
        mesh = trimesh.load(
            root / "assets" / f"d435i_{index}.obj", force="mesh", process=False
        )
        mesh.apply_transform(optical_from_mesh)
        mesh.visual = trimesh.visual.texture.TextureVisuals(
            uv=np.zeros((len(mesh.vertices), 2)),
            material=trimesh.visual.material.PBRMaterial(
                baseColorFactor=[*color, 1.0],
                metallicFactor=metal,
                roughnessFactor=rough,
            ),
        )
        scene.add_geometry(mesh, node_name=f"d435i_{index}")
    return scene


def transformed(mesh, matrix):
    result = mesh.copy()
    result.apply_transform(matrix)
    return result


def beam(start, end, width=0.022, thickness=0.005):
    start, end = np.asarray(start), np.asarray(end)
    mesh = box([np.linalg.norm(end - start), width, thickness], r=0.001)
    mesh.apply_transform(trimesh.geometry.align_vectors([1, 0, 0], end - start))
    mesh.apply_translation((start + end) / 2)
    return mesh


def camera_saddle(camera_pose):
    """A thin slotted-style mounting pad at the D435i bottom screw plane."""
    screw = np.array([0.0325, 0.0125, -0.0106])
    pieces = [
        (
            transformed(
                box([0.080, 0.003, 0.021], screw + [0, 0.0015, 0]), camera_pose
            ),
            [22, 25, 28],
            0.0,
            0.55,
        )
    ]
    for offset in (-0.026, 0.026):
        head = trimesh.creation.cylinder(radius=0.0025, height=0.0015, sections=6)
        head.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], [0, 1, 0]))
        head.apply_translation(screw + [offset, 0.00375, 0])
        pieces.append((transformed(head, camera_pose), [150, 155, 160], 0.85, 0.22))
    return pieces


def hardware_collision(parts):
    """Bound each solid separately, without filling bracket gaps or cable loops."""
    collision = []
    for mesh, *_ in parts:
        bounds = mesh.bounding_box_oriented.primitive
        quaternion = Rotation.from_matrix(bounds.transform[:3, :3]).as_quat()
        if quaternion[3] < 0:
            quaternion = -quaternion
        collision.append(
            {
                "shape": "box",
                "size": np.round(bounds.extents + 0.000002, 9).tolist(),
                "position": np.round(bounds.transform[:3, 3], 9).tolist(),
                "quaternion": np.round(quaternion, 12).tolist(),
            }
        )
    return collision


def write_rig_gripper():
    """Use the 145 mm workcell gripper, not the newer 164 mm DAE housing.

    The original workstation CAD rail is 145.1 mm wide. Its matching URDF
    meshes include the flange in gripper_base; the newer DAE adds a separate
    flange and a housing whose front is 6.5 mm farther forward. That different
    hardware occludes the calibrated left RGB sensor at a distance of 2 cm.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    destination = ASSETS / "robot/piper/rig-gripper"
    destination.mkdir(parents=True, exist_ok=True)
    official = json.loads(
        (ASSETS / "robot/piper/official-photo-v2/manifest.json").read_text()
    )
    links, inputs = {}, []

    def save(name, index, mesh):
        path = destination / f"{name}-{index}.glb"
        mesh.export(path)
        return {
            "path": path.relative_to(ASSETS).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    for name in ("link6", "gripper_base"):
        source = ASSETS / f"robot/piper/meshes/{name}.STL"
        mesh = trimesh.load(source, force="mesh")
        inputs.append(
            {
                "path": source.relative_to(ASSETS).as_posix(),
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            }
        )
        adjacent = mesh.face_adjacency
        graph = coo_matrix(
            (np.ones(len(adjacent)), (adjacent[:, 0], adjacent[:, 1])),
            shape=(len(mesh.faces), len(mesh.faces)),
        )
        count, labels = connected_components(graph, directed=False)
        parts = []
        for index in range(count):
            part = mesh.submesh([np.flatnonzero(labels == index)], append=True)
            # The long central slide rail is unpainted metal; the flange,
            # actuator and shell retain the workcell's near-black coating.
            rail = name == "gripper_base" and part.extents[0] < 0.01
            part.visual = trimesh.visual.texture.TextureVisuals(
                uv=np.zeros((len(part.vertices), 2)),
                material=trimesh.visual.material.PBRMaterial(
                    baseColorFactor=[200, 200, 200, 255] if rail else [3, 3, 3, 255],
                    metallicFactor=0.9 if rail else 0.0,
                    roughnessFactor=0.28 if rail else 0.33,
                ),
            )
            parts.append(save(name, index, part))
        links[name] = {"parts": parts}

    for name in ("link7", "link8"):
        source = official["links"][name]
        # The fingers have the original geometry. Undo the newer gripper's
        # 6.7 mm mounting extension while retaining their authored materials.
        inverse = np.linalg.inv(source["sources"][0]["binding_transform"])
        parts = []
        for index, descriptor in enumerate(source["parts"]):
            inputs.append({key: descriptor[key] for key in ("path", "sha256")})
            mesh = trimesh.load(ASSETS / descriptor["path"], force="mesh")
            mesh.apply_transform(inverse)
            parts.append(save(name, index, mesh))
        links[name] = {"parts": parts}
    manifest = {
        "links": links,
        "inputs": inputs,
        "license": "MIT; ../LICENSE",
        "geometry": "Original 145 mm workcell gripper and flange; original finger mounting frames",
        "cad_cross_check": "station/source/assembly.bin, meshes 24 and 38: rail and shell widths 145.1 and 144.4 mm",
        "physics": "Visual assets only; neither collision URDF is modified",
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return links


def write_calibrated_rig():
    from sim_exam.core.assets import geometry_mesh
    from sim_exam.core.scene import Scene
    from sim_exam.core.station import add_station, station_layout

    layout = station_layout()
    scene = Scene("station-assets", 1, 0, "test", "Station assets", {"params": {}})
    add_station(scene, appearance=False)
    bodies = {b["id"]: b for b in scene.bodies}
    # Recover the source CAD dimensions; no enlarged post or thickened plate.
    metal_color = Image.open(METAL / "Metal050A_1K-JPG_Color.jpg").convert("RGB")
    metal_color = Image.fromarray(
        np.rint(np.asarray(metal_color) * 0.68).astype(np.uint8)
    )
    normal = Image.open(METAL / "Metal050A_1K-JPG_NormalGL.jpg").convert("RGB")
    textured(
        cad_part([208], layout["column"]["size_m"]),
        metal_color,
        0.32,
        0.88,
        normal,
        (3, 3),
    ).export(DEST / "column.glb")
    coloured(
        [(cad_part([234], layout["mount_plate"]["size_m"]), [42, 46, 50], 0.65, 0.32)]
    ).export(DEST / "mount_plate.glb")
    coloured(
        [
            (
                cad_part([209, 210, 211], layout["column_foot"]["size_m"]),
                [60, 66, 70],
                0.75,
                0.30,
            )
        ]
    ).export(DEST / "column_foot.glb")
    sensor = d435i_model()
    sensor.export(DEST / "top_camera.glb")
    manifest = {
        "schema": "sim_exam.camera-rig.v1",
        "camera_model": "RealSense D435i",
        "source": json.loads(
            source_path("sensors/realsense-d435i/download-manifest.json").read_text()
        ),
        "optical_frame": "RGB optical: x right, y down, z forward; nominal vendor optical-to-case offset",
        "top_camera": {
            "size_m": sensor.extents.tolist(),
            "collision": hardware_collision([(sensor.to_mesh(),)]),
        },
        "layout_sources": layout["sources"],
        "mounts": "Photo-guided black D435 saddle, central web and wrist pad; approximate dimensions, not measured CAD. Calibrated optical transforms are unchanged",
        "collision": "Separate conservative boxes for rigid cases and mount solids; cables visual-only. Hardware shapes preserve the existing URDF inertia",
        "gripper_visuals": write_rig_gripper(),
    }
    for side in ("left", "right"):
        adapter = scene.assets[f"{side}_base_adapter"]
        support = geometry_mesh(adapter["collision"][0])
        coloured([(support, [42, 46, 50], 0.65, 0.32)]).export(
            DEST / f"{side}_base_adapter.glb"
        )
        camera = next(c for c in scene.cameras if c["id"] == side)
        mount = np.asarray(camera["mount_transform"])
        wrist_sensor = sensor.copy()
        wrist_sensor.apply_transform(mount)
        wrist_sensor.export(DEST / f"{side}_wrist_camera.glb")
        parts = camera_saddle(mount)
        base_pad = box([0.006, 0.040, 0.024], [-0.030, -0.018, 0.022], r=0.001)
        screw = (mount @ [0.0325, 0.016, -0.0106, 1])[:3]
        parts.extend(
            [
                (base_pad, [22, 25, 28], 0.0, 0.60),
                (
                    beam([-0.033, -0.018, 0.022], screw, 0.028, 0.006),
                    [25, 28, 31],
                    0.0,
                    0.55,
                ),
            ]
        )
        cable_points = [
            (mount @ [0.078, 0, -0.006, 1])[:3],
            (mount @ [0.093, 0, -0.02, 1])[:3],
            [-0.040, -0.095, -0.015],
            [-0.025, -0.075, -0.07],
            [-0.020, -0.03, -0.08],
        ]
        coloured(parts).export(DEST / f"{side}_wrist_mount.glb")
        coloured([(cable(cable_points, radius=0.002), [16, 18, 20], 0.0, 0.55)]).export(
            DEST / f"{side}_wrist_cable.glb"
        )
        manifest[f"{side}_wrist_camera"] = {
            "mount_body": f"{side}/link6",
            "mount_transform": mount.tolist(),
            "collision": hardware_collision([(wrist_sensor.to_mesh(),)]),
        }
        manifest[f"{side}_wrist_mount"] = {"collision": hardware_collision(parts)}
        manifest[f"{side}_wrist_cable"] = {"collision": []}

    top = np.asarray(
        next(c for c in scene.cameras if c["id"] == "top")["camera_to_world"]
    )
    inverse = np.linalg.inv(top)
    column = np.asarray(bodies["column"]["position"])
    post_top = column + [0, 0, layout["column"]["size_m"][2] / 2]
    anchor = post_top - [0, 0, 0.020]
    clamp_parts = []
    for axis in (0, 1):
        for sign in (-1, 1):
            size = [0.036, 0.036, 0.034]
            size[axis] = 0.003
            center = anchor.copy()
            center[axis] += sign * 0.0165
            clamp_parts.append(
                (
                    transformed(box(size, center, r=0.0006), inverse),
                    [90, 96, 102],
                    0.8,
                    0.30,
                )
            )
    screw_world = (top @ [0.0325, 0.016, -0.0106, 1])[:3]
    clamp_parts.append(
        (
            transformed(
                beam(anchor + [0.018, 0, 0], screw_world, 0.024, 0.005), inverse
            ),
            [120, 126, 132],
            0.85,
            0.28,
        )
    )
    clamp_parts.extend(camera_saddle(np.eye(4)))
    bracket = coloured(clamp_parts)
    bracket.export(DEST / "top_camera_bracket.glb")
    manifest["top_camera_bracket"] = {
        "size_m": bracket.extents.tolist(),
        "collision": hardware_collision(clamp_parts),
    }
    manifest["camera_cable"] = write_station_cables()
    (DEST / "rig-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if (DEST / "manifest.json").is_file():
        appearance = json.loads((DEST / "manifest.json").read_text())
        appearance["geometry_sources"]["CAD_indices"] = {
            "column": [208],
            "mount_plate": [234],
            "column_foot": [209, 210, 211],
        }
        appearance["camera_rig"] = "rig-manifest.json"
        appearance["camera_cable"] = manifest["camera_cable"]
        (DEST / "manifest.json").write_text(json.dumps(appearance, indent=2) + "\n")
    shutil.copyfile(
        source_path("sensors/realsense-d435i/menagerie/LICENSE"), DEST / "D435i-LICENSE"
    )
    (DEST / "D435i-ATTRIBUTION.md").write_text(
        "# RealSense D435i\n\nCamera meshes: Google DeepMind MuJoCo Menagerie, derived from Intel/RealSense's official URDF description; Apache-2.0. Revisions and source hashes are in rig-manifest.json.\n\n"
        "https://github.com/google-deepmind/mujoco_menagerie/tree/main/realsense_d435i\n\n"
        "https://github.com/realsenseai/realsense-ros/tree/ros2-master/realsense2_description\n\n"
        "sim-exam adds PBR materials and calibrated placement. Brackets, mounting adapters and cable routing are constructed approximations, not measured scans.\n"
    )
    return manifest


def write_curtain():
    """Black woven cloth with metric UVs, photographed fibres and broad highlights."""
    if (ASSETS / "RELEASE").exists() or any(
        (DEST / name).is_symlink()
        for name in ("curtain.glb", "curtain-material.json", "manifest.json")
    ):
        raise ValueError(
            "Create an assets dev tree with writable station/appearance first"
        )
    source = source_path("tasks/e3/linen-source")
    provenance = json.loads((source / "provenance.json").read_text())
    for entry in provenance["maps"]:
        if (
            hashlib.sha256((source / entry["file"]).read_bytes()).hexdigest()
            != entry["sha256"]
        ):
            raise ValueError(f"Cloth source digest mismatch: {entry['file']}")

    diffuse = np.asarray(Image.open(source / "Diffuse.jpg").convert("RGB")) / 255
    luminance = diffuse.mean(axis=-1)
    detail = np.clip(luminance / np.median(luminance), 0.55, 1.4) ** 0.65
    base = Image.fromarray(np.uint8(np.clip(detail[..., None] * [34, 35, 38], 0, 255)))
    normal = np.asarray(Image.open(source / "nor_gl.jpg").convert("RGB")) / 127.5 - 1
    normal[..., :2] *= 0.38
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    normal = Image.fromarray(np.uint8(np.clip((normal * 0.5 + 0.5) * 255, 0, 255)))
    source_roughness = np.asarray(Image.open(source / "Rough.jpg").convert("L")) / 255
    roughness = 0.58 + 0.22 * source_roughness
    mr = np.zeros((*roughness.shape, 3), dtype=np.uint8)
    mr[..., 0] = 255
    mr[..., 1] = np.uint8(np.rint(roughness * 255))
    rough = Image.fromarray(mr)

    # Preserve the existing drape positions. UVs follow the cloth's arc length,
    # without the per-triangle axis switches used for box-projected materials.
    ys = np.linspace(-1.4, 1.4, 220)
    zs = np.linspace(-0.78, 1.8, 45)
    y, z = np.meshgrid(ys, zs)
    x = (
        0.035 * np.sin(y * 22)
        + 0.011 * np.sin(y * 47 + z * 0.7)
        + 0.005 * np.sin(y * 81)
    )
    vertices = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    faces = []
    for row in range(len(zs) - 1):
        for col in range(len(ys) - 1):
            i = row * len(ys) + col
            faces.extend(
                [[i, i + 1, i + len(ys)], [i + 1, i + len(ys) + 1, i + len(ys)]]
            )
    cloth = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(x[-1]), np.diff(ys)))]
    uv = np.stack([np.broadcast_to(arc, y.shape), z - zs[0]], axis=-1) / 0.27
    cloth.visual = trimesh.visual.texture.TextureVisuals(
        uv=uv.reshape(-1, 2),
        material=trimesh.visual.material.PBRMaterial(
            name="Black woven curtain",
            baseColorTexture=base,
            normalTexture=normal,
            metallicRoughnessTexture=rough,
            metallicFactor=0,
            roughnessFactor=1,
            doubleSided=True,
        ),
    )
    cloth.export(DEST / "curtain.glb", include_normals=True)
    record = {
        "source": provenance,
        "source_directory": "sources/tasks/e3/linen-source",
        "generator": "scripts/assets/prepare-workcell-appearance.py --curtain-only",
        "texture_scale_m": 0.27,
        "adjustment": {
            "base_color_srgb": [34, 35, 38],
            "albedo_detail_exponent": 0.65,
            "normal_xy_scale": 0.38,
            "roughness": "0.58 + 0.22 * source roughness",
            "metallic": 0,
        },
        "scope": "Photographed weave recoloured black; qualitative dielectric cloth approximation, not a measured curtain BRDF. Existing drape positions and collision unchanged.",
        "sha256": hashlib.sha256((DEST / "curtain.glb").read_bytes()).hexdigest(),
    }
    (DEST / "curtain-material.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cables-only", action="store_true")
    parser.add_argument("--rig-only", action="store_true")
    parser.add_argument("--curtain-only", action="store_true")
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    if args.curtain_only:
        path = DEST / "manifest.json"
        if path.is_symlink():
            raise ValueError(
                "station/appearance/manifest.json must be writable in assets dev"
            )
        manifest = json.loads(path.read_text())
        record = write_curtain()
        manifest["material_sources"]["curtain"] = record
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        return
    if args.rig_only:
        write_calibrated_rig()
        print(DEST / "rig-manifest.json")
        return
    if args.cables_only:
        manifest = json.loads((DEST / "manifest.json").read_text())
        manifest["camera_cable"] = write_station_cables()
        (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(DEST / "station_cables.glb")
        return
    frame = []
    for x in [-0.08, 0.95]:
        for y in [-0.72, 0.72]:
            frame.append(
                (box([0.044, 0.044, 0.68], [x, y, -0.39]), [181, 185, 183], 0.25, 0.5)
            )
            frame.append(
                (box([0.050, 0.050, 0.035], [x, y, -0.738]), [25, 28, 30], 0.0, 0.7)
            )
    for y in [-0.72, 0.72]:
        frame.append(
            (box([1.09, 0.033, 0.065], [0.435, y, -0.077]), [175, 182, 179], 0.25, 0.5)
        )
    for x in [-0.08, 0.95]:
        frame.append(
            (box([0.033, 1.48, 0.065], [x, 0, -0.077]), [175, 182, 179], 0.25, 0.5)
        )
    coloured(frame).export(DEST / "table_underframe.glb")
    # The existing wood texture was extracted from the same real station photograph.
    raw = Image.open(CAD / "wood.jpg").convert("RGB")
    raw = raw.resize((1024, 192))
    tile = np.asarray(raw)
    tile = np.concatenate([tile, tile[::-1]], axis=0)
    tile = np.concatenate([tile, tile[:, ::-1]], axis=1)
    Image.fromarray(tile).save(DEST / "table-albedo.jpg", quality=95)
    table = box([1.2, 1.6, 0.036], r=0.0025)
    wood = Image.fromarray(np.rint(tile * 0.89).astype(np.uint8))
    # For the top face U follows table depth X; rotate so grain runs along table width Y.
    wood = wood.transpose(Image.Transpose.ROTATE_90)
    textured(table, wood, 0.34, 0.0, uv_scale=(2.3, 1.25)).export(DEST / "table.glb")
    tray_parts = [(box([0.18, 0.12, 0.005]), [145, 98, 56], 0.0, 0.55)]
    for y in [-0.058, 0.058]:
        tray_parts.append(
            (box([0.18, 0.004, 0.013], [0, y, 0.006]), [122, 80, 45], 0.0, 0.5)
        )
    for x in [-0.088, 0.088]:
        tray_parts.append(
            (box([0.004, 0.112, 0.013], [x, 0, 0.006]), [122, 80, 45], 0.0, 0.5)
        )
    coloured(tray_parts).export(DEST / "piece_tray.glb")
    curtain = write_curtain()
    rig = write_calibrated_rig()
    manifest = {
        "geometry_sources": {
            "CAD": "station/source/assembly.bin",
            "CAD_indices": {
                "column": [208],
                "mount_plate": [234],
                "column_foot": [209, 210, 211],
            },
        },
        "material_sources": {
            "curtain": curtain,
            "aluminium": {
                "url": "https://ambientcg.com/view?id=Metal050A",
                "license": "CC0",
                "download": "https://ambientcg.com/get?file=Metal050A_1K-JPG.zip",
                "sha256": hashlib.sha256(
                    (
                        ASSETS / "common/material-sources/Metal050A_1K-JPG.zip"
                    ).read_bytes()
                ).hexdigest(),
                "adjustment": "albedo multiplied .68 for photographed finish; roughness .32; metallic .88; normal map retained",
            },
            "table": "Existing real-photo wood texture station/source/wood.jpg; metric UV scale, not calibrated surface measurements",
        },
        "scope": "Visual approximation from CAD and reference photo; not a scene scan",
        "camera_cable": rig["camera_cable"],
        "camera_rig": "rig-manifest.json",
    }
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(DEST)


if __name__ == "__main__":
    main()
