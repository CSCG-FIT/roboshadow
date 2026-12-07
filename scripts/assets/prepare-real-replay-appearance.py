"""Build R1-R9 visual materials from the delivery geometry and real RGB references.

  python scripts/assets/prepare-real-replay-appearance.py PACKAGE --recordings RBX_ROOT

Run against an assets dev tree, after import-real-replays.py. Writes only
<object>-appearance.glb, material maps, and appearance-manifest.json beside the
imported assets. The source MJCF's separate visible geometries retain their
material regions; collision meshes, poses, dimensions and inertial data are
never written. Material values are visual estimates, not measured BRDFs.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import hashlib
import importlib.util
import io
import json
import struct
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sim_exam.paths import asset_root  # noqa: E402

RECIPE = Path(__file__).with_name("real-replay-appearance.json")
DIRECTORY = "real-replay-v1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def import_helpers():
    spec = importlib.util.spec_from_file_location(
        "real_replay_import", Path(__file__).with_name("import-real-replays.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def recorded_frame(path, camera_id=0, wanted_sequence=None):
    """Read one original PNG, seeking over independent depth/CAN/IMU streams."""
    with path.open("rb") as stream:
        magic, _, version, _, name_size = struct.unpack("<4sIIII", stream.read(20))
        if magic != b"RBX1" or version != 3:
            raise ValueError(f"{path}: expected native RBX1 version 3")
        stream.read(name_size)
        while True:
            offset = stream.tell()
            tag = stream.read(4)
            if tag in (b"META", b"EXT1"):
                size = struct.unpack("<I", stream.read(4))[0]
                stream.seek(size, 1)
                continue
            if tag != b"CAM1":
                raise ValueError(f"{path}: unexpected {tag!r} at {offset}")
            camera, sequence, rgb_s, _ = struct.unpack("<IQdd", stream.read(28))
            for channel in range(2):
                raw, packed, _ = struct.unpack("<IIQ", stream.read(16))
                if (
                    camera != camera_id
                    or channel != 0
                    or (wanted_sequence is not None and sequence != wanted_sequence)
                ):
                    stream.seek(packed, 1)
                    continue
                data = stream.read(packed)
                lib = ctypes.CDLL(ctypes.util.find_library("zstd"))
                lib.ZSTD_decompress.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                ]
                lib.ZSTD_decompress.restype = ctypes.c_size_t
                output = ctypes.create_string_buffer(raw)
                count = lib.ZSTD_decompress(output, raw, data, packed)
                if count != raw:
                    raise ValueError(f"{path}: invalid Zstd camera payload")
                png = output.raw
                # Decode as well as hash, so corrupt image data is not accepted.
                Image.open(io.BytesIO(png)).load()
                return png, {
                    "camera": ("top", "left", "right", "orbbec")[camera],
                    "sequence": sequence,
                    "rgb_s": rgb_s,
                    "record_offset_bytes": offset,
                    "decoded_png_sha256": digest(png),
                }


def rgb(color):
    return np.array([int(color[k : k + 2], 16) for k in (1, 3, 5)]) / 255


def photo_detail(png, crop, size):
    """Retain real surface frequencies; remove broad illumination and strong glints."""
    patch = Image.open(io.BytesIO(png)).convert("RGB").crop(crop)
    luminance = np.asarray(patch.convert("L"), dtype=float)
    log_luminance = np.log(np.maximum(luminance, 1))
    signal = log_luminance - gaussian_filter(log_luminance, 12)
    signal /= max(float(signal.std()), 1e-6)
    signal = np.clip(signal, -2, 2)
    # Mirroring removes tile discontinuities; it adds no features or geometry.
    half = np.asarray(
        Image.fromarray(signal.astype(np.float32)).resize(
            (size // 2, size // 2), Image.Resampling.BICUBIC
        )
    )
    stripe = np.concatenate((half, half[:, ::-1]), axis=1)
    return np.concatenate((stripe, stripe[::-1]), axis=0), patch


def surface_maps(profile, color, size, tile_m, seed, top=False, photo_signal=None):
    """Metric, deterministic microdetail; never bake scene shadows into albedo."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:size, :size] / size
    fine = rng.normal(0, 1, (size, size))
    broad = gaussian_filter(fine, 8, mode="wrap")
    broad /= max(float(broad.std()), 1e-6)
    pattern = profile["pattern"]
    if pattern == "photo":
        if photo_signal is None:
            raise ValueError("Photographic surface profile requires a recorded crop")
        signal = photo_signal
    elif pattern == "wood":
        # Long fibres remain visible through paint; bamboo exposes more grain.
        phase = x * 28 + 0.7 * np.sin(2 * np.pi * y)
        signal = (
            0.45 * np.sin(2 * np.pi * phase)
            + 0.25 * np.sin(2 * np.pi * (x * 59 + 0.25 * broad))
            + 0.15 * broad
            + 0.15 * fine
        )
    elif pattern == "printed":
        # Side layers follow the body z axis; top faces show fine print tracks.
        coordinate = x + 0.7 * y if top else y
        phase = 2 * np.pi * coordinate * tile_m / profile["layer_m"]
        signal = 0.6 * np.cos(phase) + 0.2 * fine + 0.2 * broad
    elif pattern == "fibres":
        signal = 0.8 * np.sin(2 * np.pi * x * 70) + 0.2 * fine
    else:
        signal = 0.65 * fine + 0.35 * broad
    signal = np.clip(signal, -2, 2)
    albedo = np.clip(
        rgb(color)[None, None, :] * (1 + profile["variation"] * signal[:, :, None]),
        0,
        1,
    )
    height = signal * profile["relief_um"] * 1e-6
    du = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / (2 * tile_m / size)
    dv = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) / (2 * tile_m / size)
    normal = np.stack((-du, -dv, np.ones_like(du)), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    mr = np.zeros((size, size, 3), dtype=np.uint8)
    mr[:, :, 0] = 255
    mr[:, :, 1] = np.clip(255 * (profile["roughness"] + 0.02 * signal), 1, 255).astype(
        np.uint8
    )
    return {
        "basecolor": Image.fromarray(np.round(albedo * 255).astype(np.uint8)),
        "normal": Image.fromarray(
            np.round((normal * 0.5 + 0.5) * 255).astype(np.uint8)
        ),
        "roughness": Image.fromarray(mr),
    }


def texture_mesh(mesh, maps, tile_m, name, grain_axis=None, printed=False):
    """Box-project without degenerating side UVs or changing any triangle."""
    mesh = trimesh.graph.smooth_shade(mesh, angle=np.deg2rad(35))
    grain_axis = int(np.argmax(mesh.extents)) if grain_axis is None else grain_axis
    uv = np.empty((len(mesh.faces), 3, 2))
    for normal_axis in range(3):
        chosen = np.argmax(abs(mesh.face_normals), axis=1) == normal_axis
        axes = [axis for axis in range(3) if axis != normal_axis]
        long_axis = 2 if printed and normal_axis != 2 else grain_axis
        if long_axis in axes:
            axes = [axis for axis in axes if axis != long_axis] + [long_axis]
        triangles = mesh.triangles[chosen]
        uv[chosen] = triangles[:, :, axes] / tile_m
    result = trimesh.Trimesh(
        vertices=mesh.triangles.reshape(-1, 3),
        faces=np.arange(len(mesh.faces) * 3).reshape(-1, 3),
        vertex_normals=mesh.vertex_normals[mesh.faces].reshape(-1, 3),
        process=False,
    )
    result.visual = trimesh.visual.TextureVisuals(
        uv=uv.reshape(-1, 2),
        material=trimesh.visual.material.PBRMaterial(
            name=name,
            baseColorTexture=maps["basecolor"],
            normalTexture=maps["normal"],
            metallicRoughnessTexture=maps["roughness"],
            baseColorFactor=[1.0, 1.0, 1.0, 1.0],
            metallicFactor=0.0,
            roughnessFactor=1.0,
            alphaMode="OPAQUE",
        ),
    )
    return result


def transmission_extension(tree, transparent):
    """True dielectric transmission, rather than an opaque translucent color."""
    used = set(tree.get("extensionsUsed", []))
    for material in tree.get("materials", []):
        profile = transparent.get(material.get("name"))
        if profile is None:
            continue
        extensions = dielectric_extensions(profile)
        material["extensions"] = extensions
        used.update(extensions)
    if used:
        tree["extensionsUsed"] = sorted(used)


def dielectric_extensions(profile):
    return {
        "KHR_materials_transmission": {"transmissionFactor": profile["transmission"]},
        "KHR_materials_ior": {"ior": profile["ior"]},
        "KHR_materials_volume": {"thicknessFactor": profile["thickness_m"]},
    }


def prepare_task(identity, task_name, package, recordings, recipe, helper, root):
    import mujoco

    catalog = json.loads((package / "tasks.json").read_text())[task_name]
    source = package / "tasks" / task_name / catalog["scene"]
    model = mujoco.MjModel.from_xml_path(str(source))
    destination = root / "tasks" / identity.lower() / DIRECTORY
    if destination.is_symlink() or not (destination / "scene.json").is_file():
        raise ValueError(f"{destination}: import into a writable assets dev tree first")
    physics_hashes = {
        name: digest((destination / name).read_bytes())
        for name in ("scene.json", "teleop.npz")
    }
    recordings_found = sorted((recordings / task_name / "piper/data").glob("*.rbx"))
    if len(recordings_found) != 1:
        raise ValueError(f"{task_name}: expected exactly one source RBX recording")
    recording = recordings_found[0]
    _, reference = recorded_frame(recording)
    reference["source"] = recording.relative_to(recordings).as_posix()
    reference["source_size_bytes"] = recording.stat().st_size
    task_recipe = recipe["tasks"][identity]
    objects = {}
    for body in range(1, model.nbody):
        if model.body_jntnum[body] == 0:
            continue
        joint = model.body_jntadr[body]
        if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        name = model.body(body).name
        config = {
            **task_recipe["objects"].get("*", {}),
            **task_recipe["objects"].get(name, {}),
        }
        geoms = list(
            range(
                model.body_geomadr[body],
                model.body_geomadr[body] + model.body_geomnum[body],
            )
        )
        visible = [g for g in geoms if not helper.is_collision(model, g)] or geoms
        groups = {}
        source_parts = []
        for geom in visible:
            geom_name = model.geom(geom).name
            part_config = {**config, **config.get("parts", {}).get(geom_name, {})}
            profile_name = part_config.get("profile", task_recipe["default_profile"])
            source_color = helper.color_hex(helper.geom_rgba(model, geom))
            color = part_config.get("color", source_color)
            mesh = helper.geom_mesh(model, geom)
            groups.setdefault((profile_name, color), []).append(mesh)
            source_parts.append(
                {
                    "geom": geom_name,
                    "source_color": source_color,
                    "color": color,
                    "profile": profile_name,
                    "triangles": len(mesh.faces),
                }
            )
        photo_signal, detail_reference = None, None
        if config.get("photo_detail"):
            spec = config["photo_detail"]
            png, detail_reference = recorded_frame(
                recording, spec["camera"], spec["sequence"]
            )
            photo_signal, patch = photo_detail(
                png, spec["crop_px"], recipe["texture_size"]
            )
            patch_path = destination / f"{name}-reference-detail.png"
            patch.save(patch_path)
            detail_reference.update(
                crop_px=spec["crop_px"],
                crop_image=patch_path.name,
                crop_sha256=digest(patch_path.read_bytes()),
                processing="Log-luminance high-pass, clipped glints, mirrored seamless tile; subtle albedo and estimated normal/roughness",
            )
        scene = trimesh.Scene()
        transparent, materials = {}, []
        for group_index, ((profile_name, color), parts) in enumerate(groups.items()):
            mesh = trimesh.util.concatenate(parts)
            profile = recipe["profiles"][profile_name]
            facesets = [("surface", mesh)]
            if profile["pattern"] == "printed":
                top = abs(mesh.face_normals[:, 2]) > 0.8
                facesets = [
                    (label, mesh.submesh([np.flatnonzero(mask)], append=True))
                    for label, mask in (("top", top), ("side", ~top))
                    if mask.any()
                ]
            for surface, part in facesets:
                material_name = f"{name}-{group_index}-{surface}"
                seed = int(digest(material_name.encode())[:8], 16)
                maps = surface_maps(
                    profile,
                    color,
                    recipe["texture_size"],
                    recipe["tile_m"],
                    seed,
                    top=surface == "top",
                    photo_signal=photo_signal,
                )
                paths = {}
                for channel, image in maps.items():
                    filename = f"{material_name}-{channel}.png"
                    image.save(destination / filename)
                    paths[channel] = filename
                textured = texture_mesh(
                    part,
                    maps,
                    recipe["tile_m"],
                    material_name,
                    printed=profile["pattern"] == "printed",
                )
                scene.add_geometry(textured, node_name=material_name)
                if profile.get("transmission"):
                    transparent[material_name] = profile
                materials.append(
                    {
                        "name": material_name,
                        "color": color,
                        "profile": profile_name,
                        "maps": paths,
                        "parameters": profile,
                    }
                )
        output = destination / f"{name}-appearance.glb"
        blob = trimesh.exchange.gltf.export_glb(
            scene,
            tree_postprocessor=lambda tree: transmission_extension(tree, transparent),
        )
        output.write_bytes(blob)
        imported = trimesh.load(output, force="scene", process=False)
        original_bounds = trimesh.util.concatenate(
            [mesh for parts in groups.values() for mesh in parts]
        ).bounds
        max_bounds_error = float(np.max(abs(imported.bounds - original_bounds)))
        if max_bounds_error > 1e-7:
            raise ValueError(
                f"{name}: export changed visual bounds by {max_bounds_error} m"
            )
        objects[name] = {
            "visual_mesh": output.name,
            "sha256": digest(blob),
            "source_parts": source_parts,
            "materials": materials,
            "photo_detail_reference": detail_reference,
            "material_extensions_by_name": {
                material_name: dielectric_extensions(profile)
                for material_name, profile in transparent.items()
            },
            "visual_bounds_m": original_bounds.tolist(),
            "export_bounds_error_m": max_bounds_error,
        }
    for name, before in physics_hashes.items():
        if digest((destination / name).read_bytes()) != before:
            raise ValueError(f"{identity}: {name} changed while preparing appearance")
    manifest = {
        "schema": "sim_exam.real-replay-appearance.v1",
        "generator": "scripts/assets/prepare-real-replay-appearance.py",
        "generator_sha256": digest(Path(__file__).read_bytes()),
        "recipe_sha256": digest(RECIPE.read_bytes()),
        "source_scene": f"tasks/{task_name}/{catalog['scene']}",
        "source_scene_sha256": digest(source.read_bytes()),
        "reference": reference,
        "scope": recipe["scope"],
        "physics": "Unchanged collision, mass, inertia, poses, scales and commands",
        "input_physics_sha256": physics_hashes,
        "license": "User supplied internal-only reconstruction and recording; no public license",
        "objects": objects,
    }
    (destination / "appearance-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    print(f"{identity}: {len(objects)} appearance GLBs with source material regions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=[f"R{i}" for i in range(1, 10)])
    args = parser.parse_args()
    root = asset_root()
    if (root / "RELEASE").exists():
        raise SystemExit("Use assets dev; published assets are read-only")
    helper = import_helpers()
    recipe = json.loads(RECIPE.read_text())
    for identity in args.tasks or list(helper.TASKS):
        prepare_task(
            identity,
            helper.TASKS[identity],
            args.package.resolve(),
            args.recordings.resolve(),
            recipe,
            helper,
            root,
        )


if __name__ == "__main__":
    main()
