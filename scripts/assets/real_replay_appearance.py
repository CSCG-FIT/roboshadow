"""Procedural PBR surface maps and GLB texturing helpers for real-replay assets."""

from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import io
import struct
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import gaussian_filter

RECIPE = Path(__file__).with_name("real-replay-appearance.json")
DIRECTORY = "real-replay-v1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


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
