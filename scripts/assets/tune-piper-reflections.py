"""Apply a photo-referenced finish to official Piper GLBs.

This is a visual match to a single photograph, not a measured BRDF calibration.
GLB geometry buffers, logos, normals and material boundaries remain unchanged.
Photo-v2 also darkens the housing base colours; photo-v1 preserves source colours.
Original official assets remain available as a baseline.
"""

import argparse
import copy
import hashlib
import json
import shutil
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
SOURCE = ASSETS / "robot/piper/official-f6642ce"


def finish(link, part):
    name = Path(part["path"]).stem
    rgb = part["material"]["baseColorFactor"][:3]
    if name in {"link2-material-01", "link3-material-02"}:
        return "satin_aluminium", 0.92, 0.36
    if name == "link3-material-01":
        return "exposed_metal_rod", 0.95, 0.24
    if name in {"gripper_base-material-01", "link2-material-06"}:
        return "metal_hardware", 0.90, 0.28
    if max(rgb) == 0:
        return "rubber_or_connector", 0.0, 0.80 if link in {"link7", "link8"} else 0.62
    if max(rgb) - min(rgb) > 20 or min(rgb) > 180:
        return "printed_marking", 0.0, 0.50
    if max(rgb) <= 15:
        return "dark_inset", 0.0, 0.45
    if link in {"link7", "link8", "gripper_base"}:
        return "coated_gripper_housing", 0.0, 0.33
    return "dark_housing_dielectric", 0.0, 0.28


def patch_material(data, metallic, roughness, base_color=None):
    magic, version, length = struct.unpack_from("<4sII", data)
    assert magic == b"glTF" and version == 2 and length == len(data)
    json_length, kind = struct.unpack_from("<II", data, 12)
    assert kind == 0x4E4F534A
    before = json.loads(data[20 : 20 + json_length])
    after = copy.deepcopy(before)
    assert len(after["materials"]) == 1
    pbr = after["materials"][0]["pbrMetallicRoughness"]
    pbr.update(metallicFactor=metallic, roughnessFactor=roughness)
    if base_color is not None:
        # glTF factors are linear, unlike a display/sRGB colour picker.
        pbr["baseColorFactor"] = [value / 255 for value in base_color]
    encoded = json.dumps(after, separators=(",", ":"), ensure_ascii=True).encode()
    encoded += b" " * ((-len(encoded)) % 4)
    tail = data[20 + json_length :]
    output = struct.pack("<4sII", magic, version, 20 + len(encoded) + len(tail))
    output += struct.pack("<II", len(encoded), kind) + encoded + tail
    # Reverting only the requested factors must restore the entire JSON.
    restored = copy.deepcopy(after)
    keys = ["metallicFactor", "roughnessFactor"]
    if base_color is not None:
        keys.append("baseColorFactor")
    for key in keys:
        restored["materials"][0]["pbrMetallicRoughness"][key] = before["materials"][0][
            "pbrMetallicRoughness"
        ][key]
    assert restored == before
    return output, hashlib.sha256(tail).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", choices=["photo-v1", "photo-v2"], default="photo-v1"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--reference-photo",
        type=Path,
        help="Record the supplied reference image hash; parameters are matched manually",
    )
    args = parser.parse_args()
    if args.output is None:
        args.output = ASSETS / f"robot/piper/official-{args.profile}"
    args.output.mkdir(parents=True, exist_ok=False)
    original = json.loads((SOURCE / "manifest.json").read_text())
    result = copy.deepcopy(original)
    audit = []
    for link, record in result["links"].items():
        for part in record["parts"]:
            source = ASSETS / part["path"]
            data = source.read_bytes()
            assert hashlib.sha256(data).hexdigest() == part["sha256"]
            category, metallic, roughness = finish(link, part)
            base_color = None
            if args.profile == "photo-v2":
                if category in {"dark_housing_dielectric", "coated_gripper_housing"}:
                    base_color = [3, 3, 3, 255]
                elif category == "dark_inset":
                    base_color = [1, 1, 1, 255]
            original_color = part["material"]["baseColorFactor"]
            output, binary_hash = patch_material(data, metallic, roughness, base_color)
            target = args.output / source.name
            target.write_bytes(output)
            part["original_path"] = part["path"]
            part["original_sha256"] = part["sha256"]
            part["path"] = str(target.relative_to(ASSETS))
            part["sha256"] = hashlib.sha256(output).hexdigest()
            part["finish_category"] = category
            part["material"].update(metallicFactor=metallic, roughnessFactor=roughness)
            if base_color is not None:
                part["material"]["baseColorFactor"] = base_color
            audit.append(
                {
                    "file": source.name,
                    "category": category,
                    "metallic": metallic,
                    "roughness": roughness,
                    "original_base_color_linear_u8": original_color,
                    "base_color_linear_u8": part["material"]["baseColorFactor"],
                    "unchanged_binary_sha256": binary_hash,
                }
            )
    result["materials"] = (
        "Photo-referenced roughness/metallic factors; photo-v2 uses near-black housing base colours. Qualitative single-image match, not a measured BRDF. Geometry, normals, logos and silver finishes preserved."
    )
    result["reflection_profile"] = {
        "version": args.profile,
        "basis": "User-provided real dual-Piper photograph; silver parts have broad directional highlights, dark housings retain softer dielectric highlights, finger pads are matte",
        "assumptions": "Material identities inferred from appearance; no metal/plastic composition measurements",
        "audit": audit,
    }
    if args.reference_photo:
        result["reflection_profile"]["reference_photo_sha256"] = hashlib.sha256(
            args.reference_photo.read_bytes()
        ).hexdigest()
    (args.output / "manifest.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2)
    )
    shutil.copyfile(SOURCE / "LICENSE", args.output / "LICENSE")
    print(
        f"Updated {len(audit)} material groups ({args.profile}); original GLB buffers preserved"
    )


if __name__ == "__main__":
    main()
