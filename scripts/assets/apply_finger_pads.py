"""Remap a scene's authored contacts onto rebuilt finite finger pads.

Geometry is supplied by ``rebuild_finger_pads``. Hard pieces retain their
source normal and sliding law with point contacts (condim 3); only the
separate inward pads retain the source torsional/rolling coefficients. Those
coefficients are inherited assumptions, not measured rubber calibration.
The input scene is never mutated and an existing output is never replaced.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import xml.etree.ElementTree as ET
from itertools import product
from pathlib import Path

from scripts.assets.contact_law import point_pair_law
from sim_exam.io import atomic_json


def _encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _point_contact(law, *, pair=False):
    result = copy.deepcopy(law)
    if isinstance(result["condim"], bool) or result["condim"] not in (1, 3, 4, 6):
        raise ValueError("Source contact dimension must be 1, 3, 4 or 6")
    friction = result["friction"]
    count = 5 if pair else 3
    if len(friction) != count:
        raise ValueError(f"Expected {count} source friction coefficients")
    result["condim"] = min(result["condim"], 3)
    sliding = 2 if pair else 1
    result["friction"] = [*friction[:sliding], *([0.0] * (count - sliding))]
    return result


def _source_targets(scene):
    """Original non-robot collision endpoints and their complete material laws."""
    targets = []
    for body in [
        dict(id="table", collision=[scene["table_contact"]]),
        *scene["objects"],
    ]:
        for ordinal, part in enumerate(body["collision"]):
            material = {**body, **part}
            if material.get("collision_mode", "all") == "fluid":
                continue
            law = {
                "condim": material["contact_dimension"],
                "friction": [
                    material["friction"],
                    material["torsional_friction"],
                    material["rolling_friction"],
                ],
                "solref": material["mujoco_solref"],
                "solimp": material["mujoco_solimp"],
                "priority": material["mujoco_priority"],
                "solmix": 1.0,
                "margin": material.get("margin", 0.0),
                "gap": material["gap"],
            }
            mask = material["collision_filter"]
            if len(mask) != 2 or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in mask
            ):
                raise ValueError(
                    "Source collision masks require two nonnegative integers"
                )
            targets.append(
                (
                    dict(body=body["id"], collision=ordinal),
                    law,
                    mask,
                )
            )
    return targets


def _pair_key(first, second):
    return tuple(
        sorted((shape["body"], shape["collision"]) for shape in (first, second))
    )


def remap_finger_contacts(source_scene, rebuilds):
    """Return an independent scene with exact ordinal and material remapping.

    ``rebuilds`` maps robot IDs to an asset-relative URDF, ordinal map, finite
    contact faces, and generator provenance. Conflicting source laws for a
    merged pad or duplicate explicit pair are rejected rather than averaged.
    Other robots, joints, objects, cameras, and pair laws retain their values.
    """
    result = copy.deepcopy(source_scene)
    endpoints, hard_endpoints = {}, []
    for identity, rebuilt in rebuilds.items():
        robot = result["robots"][identity]
        relative = Path(rebuilt["urdf"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Rebuilt URDF must be relative to the asset root")
        faces = copy.deepcopy(rebuilt["contact_faces"])
        if set(faces) != set(rebuilt["ordinal_map"]):
            raise ValueError("Rebuilt contact faces and collision links must match")
        for link, mapping in rebuilt["ordinal_map"].items():
            old_materials = robot["collision_materials"][link]
            if len(old_materials) != mapping["old_collision_count"]:
                raise ValueError("Source material count does not match the ordinal map")
            roles = mapping["roles"]
            count = mapping["new_collision_count"]
            names = rebuilt["collision_names"][link]
            if len(names) != count or len(set(names)) != count or not all(names):
                raise ValueError("Rebuilt collision names must be complete and unique")
            if sorted(role["ordinal"] for role in roles) != list(range(count)):
                raise ValueError(
                    "Rebuilt collision ordinals must be complete and unique"
                )
            sources = mapping["pad_source_old_ordinals"]
            if not sources:
                raise ValueError("Rebuilt pad has no source material provenance")
            laws = [
                {k: v for k, v in old_materials[index].items() if k != "name"}
                for index in sources
            ]
            if len({_encoded(law) for law in laws}) != 1:
                raise ValueError("Merged pad has conflicting source material laws")
            pad = mapping["pad_ordinal"]
            if faces[link]["pad_collision_ordinal"] != pad:
                raise ValueError("Pad face and collision ordinal disagree")
            materials = [None] * count
            for role in roles:
                index = role["ordinal"]
                if role["role"] == "pad":
                    if index != pad:
                        raise ValueError(
                            "Only the declared pad may retain soft contact"
                        )
                    material = copy.deepcopy(laws[0])
                elif role["role"] == "hard":
                    material = _point_contact(old_materials[role["old_ordinal"]])
                    hard_endpoints.append(
                        (
                            identity,
                            dict(body=f"{identity}/{link}", collision=index),
                            old_materials[role["old_ordinal"]],
                        )
                    )
                else:
                    raise ValueError("Unknown rebuilt contact role")
                material["name"] = names[index]
                materials[index] = material
            body = f"{identity}/{link}"
            rows = mapping["old_to_new"]
            if sorted(row["old_ordinal"] for row in rows) != list(
                range(len(old_materials))
            ):
                raise ValueError("Every original collision ordinal must be mapped")
            for row in rows:
                old = row["old_ordinal"]
                expected = sorted(
                    role["ordinal"]
                    for role in roles
                    if role["role"] == "hard" and role["old_ordinal"] == old
                )
                if sorted(row["new_hard_ordinals"]) != expected:
                    raise ValueError(
                        "Hard collision roles and ordinal mapping disagree"
                    )
                children = [
                    (dict(body=body, collision=i), True)
                    for i in row["new_hard_ordinals"]
                ]
                if old in sources:
                    children.append((dict(body=body, collision=pad), False))
                endpoints[(body, old)] = children
            robot["collision_materials"][link] = materials
        robot["urdf"] = str(relative)
        robot["finger_pad_contact_faces"] = faces
        robot["pad_contact_model"] = {
            "geometry": "Visible CAD exterior; inward finite pad with authored thickness, visual-envelope-clipped hard parts",
            "additional_outward_thickness_m": 0.0,
            "thickness_source": "Approximate operator description; visible raised face assumed to be the pad exterior",
            "materials": "Source normal/sliding law; hard condim3; pad source moments retained and uncalibrated",
            "generator": copy.deepcopy(rebuilt["provenance"]),
        }

    pairs, seen = [], {}
    for source in source_scene.get("contact_pairs", []):
        if not any(
            (source[field]["body"], source[field]["collision"]) in endpoints
            for field in ("shape0", "shape1")
        ):
            pair = copy.deepcopy(source)
            key = _pair_key(pair["shape0"], pair["shape1"])
            law = _encoded(
                {k: v for k, v in pair.items() if k not in {"shape0", "shape1"}}
            )
            if key in seen and seen[key] != law:
                raise ValueError(f"Conflicting original explicit pair: {key}")
            if key not in seen:
                pairs.append(pair)
                seen[key] = law
            continue
        options = [
            endpoints.get(
                (source[field]["body"], source[field]["collision"]),
                [(source[field], False)],
            )
            for field in ("shape0", "shape1")
        ]
        for (first, hard_first), (second, hard_second) in product(*options):
            pair = (
                _point_contact(source, pair=True)
                if hard_first or hard_second
                else copy.deepcopy(source)
            )
            pair["shape0"], pair["shape1"] = copy.deepcopy(first), copy.deepcopy(second)
            key = _pair_key(first, second)
            law = _encoded(
                {k: v for k, v in pair.items() if k not in {"shape0", "shape1"}}
            )
            if key in seen:
                if seen[key] != law:
                    raise ValueError(
                        f"Conflicting explicit pair after pad remapping: {key}"
                    )
                continue
            seen[key] = law
            pairs.append(pair)

    # A geom-level condim=3 does not cap an implicit contact: a higher-priority
    # prop or an equal-priority condim=4 prop can restore torsional friction.
    # Retain the native mixed normal/sliding law in an explicit point pair.
    # Robot masks are the policy used by tasks.common.real_replay; never add
    # robot/robot pairs, since explicit pairs bypass that mask and body filters.
    robot_mask = (2, 1)
    targets = _source_targets(source_scene)
    counts = dict.fromkeys(rebuilds, 0)
    for identity, first, material in hard_endpoints:
        for second, other, mask in targets:
            if not (robot_mask[0] & mask[1] or mask[0] & robot_mask[1]):
                continue
            key = _pair_key(first, second)
            if key in seen:
                continue
            pair = dict(
                shape0=copy.deepcopy(first),
                shape1=copy.deepcopy(second),
                **point_pair_law(material, other),
            )
            seen[key] = _encoded(
                {k: v for k, v in pair.items() if k not in {"shape0", "shape1"}}
            )
            pairs.append(pair)
            counts[identity] += 1
    for identity, count in counts.items():
        result["robots"][identity]["pad_contact_model"][
            "implicit_hard_contact_resolution"
        ] = {
            "method": "Native MuJoCo geom mixing resolved offline into explicit point pairs",
            "added_pair_count": count,
            "robot_collision_filter": list(robot_mask),
            "partners": "Compatible original object collision parts and table only; source explicit laws take precedence",
        }
    result["contact_pairs"] = pairs
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-scene", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument(
        "--rebuild", action="append", required=True, metavar="ROBOT=DIRECTORY"
    )
    parser.add_argument("--output-scene", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output_scene.exists():
        raise FileExistsError(args.output_scene)
    source = json.loads(args.source_scene.read_text())
    rebuilds = {}
    for value in args.rebuild:
        identity, folder = value.split("=", 1)
        if identity in rebuilds:
            raise ValueError("Each robot rebuild must be supplied once")
        folder = Path(folder).resolve()
        manifest_path = folder / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if (
            manifest["source_scene_canonical_sha256"]
            != hashlib.sha256(_encoded(source).encode()).hexdigest()
        ):
            raise ValueError("Rebuild was generated from a different source scene")
        for relative, expected in manifest["files"].items():
            if hashlib.sha256((folder / relative).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Rebuilt asset hash mismatch: {relative}")
        tree = ET.parse(folder / manifest["output_urdf"])
        rebuilds[identity] = {
            "urdf": str(
                (folder / manifest["output_urdf"]).relative_to(
                    args.asset_root.resolve()
                )
            ),
            "ordinal_map": json.loads((folder / "ordinal-map.json").read_text()),
            "collision_names": {
                link.get("name"): [
                    part.get("name") for part in link.findall("collision")
                ]
                for link in tree.findall("link")
            },
            "contact_faces": json.loads((folder / "contact-faces.json").read_text())[
                "finger_pad_contact_faces"
            ],
            "provenance": {
                "manifest": str(manifest_path.relative_to(args.asset_root.resolve())),
                "sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                "source_urdf_sha256": manifest["source_urdf_sha256"],
            },
        }
    result = remap_finger_contacts(source, rebuilds)
    atomic_json(args.output_scene, result)
    print(
        json.dumps(
            {
                "output": str(args.output_scene),
                "pair_count": len(result["contact_pairs"]),
            }
        )
    )


if __name__ == "__main__":
    main()
