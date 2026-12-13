"""Shared hand PBR must survive transfer and offline export on source CAD."""

import hashlib
import io
import json
import struct

import numpy as np
import pytest
import trimesh

from scripts.assets.real_replay_materials import (
    hand_material_parts,
    inherit_hand_materials,
)
from sim_exam.core.vulkan import shaded_glb
from sim_exam.paths import asset_root


def glb_document(data):
    length = struct.unpack_from("<I", data, 12)[0]
    return json.loads(data[20 : 20 + length])


def active_materials(data):
    document = glb_document(data)
    indices = {
        part["material"] for mesh in document["meshes"] for part in mesh["primitives"]
    }
    return {
        json.dumps(document["materials"][i]["pbrMetallicRoughness"], sort_keys=True)
        for i in indices
    }


def oriented_triangles(data):
    scene = trimesh.load(
        io.BytesIO(data), file_type="glb", force="scene", process=False
    )
    triangles = []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name].copy().apply_transform(transform)
        triangles.append(mesh.triangles.reshape(-1, 9))
    triangles = np.concatenate(triangles)
    return triangles[np.lexsort(triangles.T[::-1])]


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("link", ["link6", "gripper_base", "link7", "link8"])
def test_shared_hand_pbr_preserves_delivered_cad_and_offline_materials(side, link):
    root = asset_root()
    original = (root / f"tasks/r9/real-replay-v1/robot/{side}-{link}.glb").read_bytes()
    restored, provenance = inherit_hand_materials(original, link)

    # Compare actual triangles through a separate GLB consumer. In particular,
    # the longer delivered housing must not become the shared shorter housing.
    np.testing.assert_array_equal(
        oriented_triangles(restored), oriented_triangles(original)
    )
    references = set()
    for source in provenance["sources"]:
        payload = (root / source["path"]).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == source["sha256"]
        references.update(active_materials(payload))
    assert active_materials(restored) == references

    parts = hand_material_parts(restored)
    triangles = np.concatenate([oriented_triangles(part) for part in parts])
    np.testing.assert_array_equal(
        triangles[np.lexsort(triangles.T[::-1])], oriented_triangles(original)
    )
    exported = set()
    for part in parts:
        assert len(active_materials(part)) == 1
        mesh = trimesh.load(
            io.BytesIO(part), file_type="glb", force="mesh", process=False
        )
        # Authored robot overrides use the renderer's material-preserving path.
        mesh.metadata["preserve_material"] = True
        exported.update(active_materials(shaded_glb(mesh)))
    assert exported == references
    repeated, repeated_provenance = inherit_hand_materials(restored, link)
    assert repeated == restored
    assert repeated_provenance == provenance
