"""Convert pinned official Piper DAE visuals without transferring or repainting materials.

Each source node keeps its exact geometry and authored diffuse material. Nodes
sharing an identical glTF material are grouped only to reduce renderer draw calls.
"""

import argparse
import copy
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
REVISION = "f6642ce0d7872c686f29c99e9e10cd23d1d49313"


def origin(element):
    matrix = np.eye(4)
    if element is not None:
        matrix[:3, 3] = np.fromstring(element.get("xyz", "0 0 0"), sep=" ")
        matrix[:3, :3] = Rotation.from_euler(
            "xyz", np.fromstring(element.get("rpy", "0 0 0"), sep=" ")
        ).as_matrix()
    return matrix


def material_data(material):
    result = {}
    for key in [
        "baseColorFactor",
        "metallicFactor",
        "roughnessFactor",
        "emissiveFactor",
        "doubleSided",
        "alphaMode",
        "alphaCutoff",
    ]:
        value = getattr(material, key, None)
        if isinstance(value, np.ndarray):
            value = value.tolist()
        result[key] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=ASSETS / "robot/piper/official-source/source"
    )
    parser.add_argument(
        "--output", type=Path, default=ASSETS / "robot/piper/official-f6642ce"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    download = json.loads(
        (args.source.parent / "verified-download-manifest.json").read_text()
    )
    assert download["revision"] == REVISION and all(download["files"])
    for item in download["files"]:
        assert (
            hashlib.sha256((args.source / item["path"]).read_bytes()).hexdigest()
            == item["sha256"]
        )
    shutil.copyfile(args.source / "LICENSE", args.output / "LICENSE")
    old = ET.parse(ASSETS / "robot/piper/piper.urdf").getroot()
    official = ET.parse(
        args.source / "piper/urdf/piper_with_gripper_description.xacro"
    ).getroot()
    old_base = origin(old.find("joint[@name='joint6_to_gripper_base']/origin"))
    flange = origin(official.find("joint[@name='flange_joint']/origin"))
    new_base = flange @ origin(
        official.find("joint[@name='gripper_base_joint']/origin")
    )
    bindings = {
        name: [(name, np.eye(4))]
        for name in ["base_link", *[f"link{i}" for i in range(1, 7)]]
    }
    bindings["link6"].append(("flange", flange))
    bindings["gripper_base"] = [("gripper_base", np.linalg.inv(old_base) @ new_base)]
    for number, source_number in [(7, 1), (8, 2)]:
        target_pose = old_base @ origin(
            old.find(f"joint[@name='joint{number}']/origin")
        )
        source_pose = new_base @ origin(
            official.find(f"joint[@name='gripper_joint{source_number}']/origin")
        )
        bindings[f"link{number}"] = [
            (f"gripper_link{source_number}", np.linalg.inv(target_pose) @ source_pose)
        ]
    records = {}
    node_total = 0
    for link, sources in bindings.items():
        groups = {}
        source_records = []
        for source_name, binding in sources:
            path = args.source / f"piper/meshes/dae/{source_name}.dae"
            scene = trimesh.load(path, force="scene")
            # Keep a complete native-node GLB for review and future importers.
            scene.export(args.output / f"{source_name}-source.glb")
            source_records.append(
                {
                    "file": str(path.relative_to(args.source)),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "binding_transform": binding.tolist(),
                    "nodes": len(scene.graph.nodes_geometry),
                }
            )
            for node in scene.graph.nodes_geometry:
                tf, key = scene.graph[node]
                mesh = scene.geometry[key].copy()
                mesh.apply_transform(binding @ tf)
                assert mesh.visual.kind == "texture"
                signature = json.dumps(
                    material_data(mesh.visual.material), sort_keys=True
                )
                group = groups.setdefault(
                    signature,
                    {
                        "material": copy.deepcopy(mesh.visual.material),
                        "meshes": [],
                        "source_nodes": [],
                    },
                )
                group["meshes"].append(mesh)
                group["source_nodes"].append(f"{source_name}/{node}")
                node_total += 1
        parts = []
        for i, (signature, group) in enumerate(groups.items()):
            vertices = []
            faces = []
            normals = []
            offset = 0
            for mesh in group["meshes"]:
                vertices.append(mesh.vertices)
                faces.append(mesh.faces + offset)
                normals.append(mesh.vertex_normals)
                offset += len(mesh.vertices)
            mesh = trimesh.Trimesh(
                vertices=np.vstack(vertices),
                faces=np.vstack(faces),
                vertex_normals=np.vstack(normals),
                process=False,
            )
            mesh.visual = trimesh.visual.texture.TextureVisuals(
                uv=np.zeros((len(mesh.vertices), 2)), material=group["material"]
            )
            filename = f"{link}-material-{i:02}.glb"
            dest = args.output / filename
            mesh.export(dest)
            loaded = trimesh.load(dest, force="mesh")
            np.testing.assert_allclose(loaded.triangles, mesh.triangles, atol=1e-7)
            assert material_data(loaded.visual.material) == material_data(
                group["material"]
            )
            parts.append(
                {
                    "path": str(dest.relative_to(ASSETS)),
                    "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                    "material": json.loads(signature),
                    "source_nodes": group["source_nodes"],
                    "triangles": len(mesh.faces),
                }
            )
        records[link] = {"parts": parts, "sources": source_records}
        print(link, len(parts), "material groups", flush=True)
    manifest = {
        "repository": "https://github.com/agilexrobotics/agx_arm_urdf",
        "revision": REVISION,
        "source_node_count": node_total,
        "materials": "Authored DAE Lambert diffuse colours retained; neutral glTF metallic=0 roughness=1 conversion, no painted textures, no nearest-surface transfer, no photographic PBR calibration",
        "physics": "Existing robot joints and collision meshes unchanged. Official flange and gripper mounting offsets applied to visuals; new gripper shell differs from old collider and is not collision-qualified.",
        "links": records,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    print("Preserved", node_total, "source nodes")


if __name__ == "__main__":
    main()
