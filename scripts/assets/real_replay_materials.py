"""Reuse shared hand PBR on delivered geometry without rewriting its vertices.

Finger surfaces correspond to the shared CAD triangles. The delivered V100
housing is different: only its own long central rail receives the shared rail
material; its other surfaces receive the shared housing coating.
"""

from __future__ import annotations

import copy
import hashlib
import json
import struct
from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from sim_exam.io import atomic_bytes
from sim_exam.paths import asset_root

HAND_LINKS = ("link6", "gripper_base", "link7", "link8")
RECIPE = "sim_exam.shared-hand-pbr.v1"
_TAG = "sim_exam_hand_materials"
_DTYPES = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _read_glb(data):
    magic, version, length = struct.unpack_from("<4sII", data)
    if magic != b"glTF" or version != 2 or length != len(data):
        raise ValueError("Hand material transfer requires a complete GLB 2 asset")
    chunks = {}
    offset = 12
    while offset < len(data):
        size, kind = struct.unpack_from("<II", data, offset)
        chunks[kind] = data[offset + 8 : offset + 8 + size]
        offset += 8 + size
    document = json.loads(chunks[0x4E4F534A])
    if len(document.get("buffers", [])) != 1:
        raise ValueError("Hand GLB must use one embedded binary buffer")
    return document, chunks[0x004E4942][: document["buffers"][0]["byteLength"]]


def _write_glb(document, binary):
    raw = json.dumps(document, separators=(",", ":"), allow_nan=False).encode()
    raw += b" " * (-len(raw) % 4)
    binary = bytes(binary) + b"\0" * (-len(binary) % 4)
    return (
        struct.pack("<4sII", b"glTF", 2, 28 + len(raw) + len(binary))
        + struct.pack("<II", len(raw), 0x4E4F534A)
        + raw
        + struct.pack("<II", len(binary), 0x004E4942)
        + binary
    )


def _accessor(document, binary, index):
    accessor = document["accessors"][index]
    view = document["bufferViews"][accessor["bufferView"]]
    dtype = np.dtype(_DTYPES[accessor["componentType"]])
    width = _WIDTHS[accessor["type"]]
    return np.ndarray(
        (accessor["count"], width),
        dtype=dtype,
        buffer=binary,
        offset=view.get("byteOffset", 0) + accessor.get("byteOffset", 0),
        strides=(view.get("byteStride", dtype.itemsize * width), dtype.itemsize),
    ).copy()


def _geometry(document, binary):
    """Geometry signature independent of how faces are grouped by material."""
    attributes, triangles = {}, []
    for mesh in document["meshes"]:
        for primitive in mesh["primitives"]:
            if primitive.get("mode", 4) != 4:
                raise ValueError("Hand visual primitives must contain triangles")
            for name, index in primitive["attributes"].items():
                attributes[(name, index)] = _sha(
                    _accessor(document, binary, index).tobytes()
                )
            vertices = _accessor(document, binary, primitive["attributes"]["POSITION"])
            faces = _accessor(document, binary, primitive["indices"]).reshape(-1, 3)
            triangles.append(vertices[faces].reshape(-1, 9))
    triangles = np.concatenate(triangles)
    order = np.lexsort(triangles.T[::-1])
    return {
        "vertex_attributes": {f"{k[0]}:{k[1]}": v for k, v in attributes.items()},
        "triangle_count": len(triangles),
        "oriented_triangle_sha256": _sha(triangles[order].tobytes()),
    }


@lru_cache(maxsize=16)
def _references(root, link):
    root = Path(root)
    path = "robot/piper/rig-gripper/manifest.json"
    manifest_bytes = (root / path).read_bytes()
    manifest = json.loads(manifest_bytes)
    materials, triangles, labels, extents, sources = [], [], [], [], []
    for descriptor in manifest["links"][link]["parts"]:
        raw = (root / descriptor["path"]).read_bytes()
        digest = _sha(raw)
        if digest != descriptor["sha256"]:
            raise ValueError("Shared hand material reference digest mismatch")
        document, _ = _read_glb(raw)
        if document.get("textures") or len(document["materials"]) != 1:
            raise ValueError("Shared hand reference requires untextured PBR materials")
        material = document["materials"][0]
        scene = trimesh.load(root / descriptor["path"], force="scene", process=False)
        meshes = []
        for node in scene.graph.nodes_geometry:
            transform, geometry = scene.graph[node]
            meshes.append(scene.geometry[geometry].copy().apply_transform(transform))
        mesh = trimesh.util.concatenate(meshes)
        triangles.append(mesh.triangles)
        labels.extend([len(materials)] * len(mesh.faces))
        extents.append(mesh.extents)
        materials.append(material)
        sources.append({"path": descriptor["path"], "sha256": digest})
    return {
        "materials": materials,
        "triangles": np.concatenate(triangles),
        "face_materials": np.asarray(labels),
        "extents": np.asarray(extents),
        "sources": sources,
        "manifest": {"path": path, "sha256": _sha(manifest_bytes)},
    }


def _face_materials(vertices, faces, link, references):
    if link == "link6":
        return np.zeros(len(faces), dtype=int), {"method": "shared flange coating"}
    if link in {"link7", "link8"}:
        triangles = vertices[faces]
        reference = references["triangles"]
        _, candidates = cKDTree(reference.mean(axis=1)).query(
            triangles.mean(axis=1), k=4
        )
        candidate_vertices = reference[candidates]
        distance = np.linalg.norm(
            triangles[:, None, :, None, :] - candidate_vertices[:, :, None, :, :],
            axis=-1,
        )
        error = np.maximum(
            distance.min(axis=2).max(axis=2), distance.min(axis=3).max(axis=2)
        )
        selected = error.argmin(axis=1)
        maximum = float(error[np.arange(len(faces)), selected].max())
        if maximum > 1e-6:
            raise ValueError(
                "Delivered finger triangles do not match shared material regions"
            )
        matched = candidates[np.arange(len(faces)), selected]
        return references["face_materials"][matched], {
            "method": "shared CAD triangle material regions",
            "maximum_correspondence_error_m": maximum,
        }
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    adjacency = mesh.face_adjacency
    graph = coo_matrix(
        (np.ones(len(adjacency)), (adjacency[:, 0], adjacency[:, 1])),
        shape=(len(faces), len(faces)),
    )
    count, components = connected_components(graph, directed=False)
    metallic = [
        m.get("pbrMetallicRoughness", {}).get("metallicFactor", 1)
        for m in references["materials"]
    ]
    rail = int(np.argmax(metallic))
    coating = int(np.argmin(metallic))
    reference_extent = references["extents"][rail]
    extents = np.array(
        [
            np.ptp(vertices[np.unique(faces[components == i])], axis=0)
            for i in range(count)
        ]
    )
    ratios = extents / reference_extent
    score = np.sum(np.log(np.maximum(ratios, 1e-20)) ** 2, axis=1)
    chosen = int(score.argmin())
    if np.max(np.abs(np.log(ratios[chosen]))) > np.log(1.25):
        raise ValueError("Delivered housing has no matching central rail component")
    labels = np.full(len(faces), coating)
    labels[components == chosen] = rail
    return labels, {
        "method": "source housing coating and source central rail component",
        "source_rail_extent_m": extents[chosen].tolist(),
        "reference_rail_extent_m": reference_extent.tolist(),
    }


def inherit_hand_materials(data, link):
    """Return GLB bytes and provenance with source geometry/attributes intact.

    Only material JSON and triangle grouping/index buffers change. An embedded
    source document/buffer boundary makes subsequent recipe rebuilds repeatable;
    it is the unchanged geometry input, not an alternate runtime implementation.
    """
    if link not in HAND_LINKS:
        raise ValueError(f"Not a hand visual link: {link}")
    document, binary = _read_glb(data)
    restored = document.get("asset", {}).get("extras", {}).get(_TAG)
    if restored:
        original = restored["source_document"]
        binary = binary[: restored["source_binary_length"]]
    else:
        original = copy.deepcopy(document)
    references = _references(str(asset_root().resolve()), link)
    lineage = {
        "recipe": RECIPE,
        "reference_manifest": references["manifest"],
        "sources": references["sources"],
    }
    fingerprint = _sha(json.dumps(lineage, sort_keys=True).encode())
    document = copy.deepcopy(original)
    before = _geometry(document, binary)
    output = bytearray(binary)
    document["materials"] = copy.deepcopy(references["materials"])
    correspondence = []
    for mesh in document["meshes"]:
        primitives = []
        for primitive in mesh["primitives"]:
            vertices = _accessor(original, binary, primitive["attributes"]["POSITION"])
            faces = _accessor(original, binary, primitive["indices"]).reshape(-1, 3)
            labels, evidence = _face_materials(vertices, faces, link, references)
            correspondence.append(evidence)
            for material in np.unique(labels):
                part = copy.deepcopy(primitive)
                part["material"] = int(material)
                if np.all(labels == material):
                    primitives.append(part)
                    continue
                indices = np.asarray(faces[labels == material], dtype="<u4").ravel()
                output.extend(b"\0" * (-len(output) % 4))
                view = len(document["bufferViews"])
                document["bufferViews"].append(
                    {
                        "buffer": 0,
                        "byteOffset": len(output),
                        "byteLength": indices.nbytes,
                        "target": 34963,
                    }
                )
                output.extend(indices.tobytes())
                part["indices"] = len(document["accessors"])
                document["accessors"].append(
                    {
                        "bufferView": view,
                        "componentType": 5125,
                        "count": len(indices),
                        "type": "SCALAR",
                    }
                )
                primitives.append(part)
        mesh["primitives"] = primitives
    document["buffers"][0]["byteLength"] = len(output)
    if _geometry(document, output) != before:
        raise ValueError("Material restoration changed delivered geometry")
    provenance = {
        **lineage,
        "recipe_sha256": fingerprint,
        "geometry": before,
        "correspondence": correspondence,
    }
    document.setdefault("asset", {}).setdefault("extras", {})[_TAG] = {
        "source_document": original,
        "source_binary_length": len(binary),
        "recipe_sha256": fingerprint,
        "provenance": provenance,
    }
    return _write_glb(document, output), provenance


def hand_material_parts(data):
    """Split a styled GLB into single-material parts without changing triangles.

    Robot overrides load each part as one mesh. Separate parts preserve the
    authored PBR factors instead of asking that loader to create a texture atlas.
    """
    document, binary = _read_glb(data)
    parts = []
    for mesh_index, mesh in enumerate(document["meshes"]):
        for primitive in mesh["primitives"]:
            part = copy.deepcopy(document)
            part["meshes"] = [{**copy.deepcopy(mesh), "primitives": [primitive]}]
            for node in part.get("nodes", []):
                if "mesh" in node:
                    if node["mesh"] == mesh_index:
                        node["mesh"] = 0
                    else:
                        node.pop("mesh")
            part.get("asset", {}).get("extras", {}).pop(_TAG, None)
            parts.append(_write_glb(part, binary))
    return parts


def write_hand_visual(data, link, path):
    """Write a rebuildable source GLB and renderer-ready material parts.

    Return the visual override and its material/geometry provenance. The complete
    source geometry stays at ``path`` so this operation can be repeated there.
    """
    path = Path(path)
    payload, provenance = inherit_hand_materials(data, link)
    atomic_bytes(path, payload)
    parts = hand_material_parts(payload)
    descriptors = []
    for index, part in enumerate(parts):
        destination = (
            path if len(parts) == 1 else path.with_stem(f"{path.stem}-material-{index}")
        )
        atomic_bytes(destination, part if len(parts) > 1 else payload)
        descriptors.append(
            {
                "path": str(destination.resolve().relative_to(asset_root().resolve())),
                "sha256": _sha(destination.read_bytes()),
                "material_sources": provenance["sources"],
                "material_recipe_sha256": provenance["recipe_sha256"],
            }
        )
    return {"parts": descriptors}, provenance
