"""Rebuild finite inward finger pads without changing the visible exterior.

Assumption A treats the source visual's Z=0 face as the rubber exterior. Its
specified thickness points into the finger. Original convex pieces first
intersect the complete visual convex envelope, removing only definite exterior
overrun. They are then split around the pad footprint. Geometry inside that
envelope but outside the footprint remains unchanged. Contact laws are recorded
for the caller to remap, never silently applied by this generator.

The output directory must not exist. Source assets are always read-only.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shlex
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation
from shapely.geometry import Polygon
from shapely.ops import unary_union

from sim_exam.io import atomic_json
from sim_exam.paths import asset_path


@dataclass(frozen=True)
class ConvexPiece:
    """One full-dimensional convex collision piece in link coordinates."""

    vertices: np.ndarray
    faces: np.ndarray
    volume: float

    @property
    def planes(self):
        return ConvexHull(self.vertices).equations


@dataclass(frozen=True)
class PadFace:
    """A finite outward face; thickness extends opposite ``normal``."""

    vertices: np.ndarray
    normal: np.ndarray
    center: np.ndarray
    area: float

    def prism(self, thickness_m):
        if not np.isfinite(thickness_m) or thickness_m <= 0:
            raise ValueError("Pad thickness must be positive and finite")
        return convex_piece(
            np.r_[self.vertices, self.vertices - self.normal * thickness_m]
        )

    def removal_planes(self, thickness_m):
        """Footprint, unbounded outward from the rubber backing plane."""
        self.prism(thickness_m)
        planes = []
        for a, b in zip(self.vertices, np.roll(self.vertices, -1, axis=0)):
            normal = np.cross(b - a, self.normal)
            normal /= np.linalg.norm(normal)
            planes.append(np.r_[normal, -normal @ a])
        backing = self.center - self.normal * thickness_m
        planes.append(np.r_[-self.normal, self.normal @ backing])
        return np.asarray(planes)


def convex_piece(vertices, *, tolerance_m=1e-10):
    """Build a convex solid, returning ``None`` for a zero-volume section."""
    vertices = np.unique(np.asarray(vertices, dtype=float), axis=0)
    if vertices.ndim != 2 or vertices.shape[1:] != (3,):
        raise ValueError("Convex vertices must have shape (N, 3)")
    if not np.isfinite(vertices).all():
        raise ValueError("Convex vertices must be finite")
    if (
        len(vertices) < 4
        or np.linalg.matrix_rank(vertices - vertices.mean(axis=0), tol=tolerance_m) < 3
    ):
        return None
    try:
        hull = ConvexHull(vertices)
    except QhullError as error:
        raise ValueError(
            "Cannot reconstruct a full-dimensional convex solid"
        ) from error
    selected = vertices[hull.vertices]
    indices = np.zeros(len(vertices), dtype=int)
    indices[hull.vertices] = np.arange(len(selected))
    faces = indices[hull.simplices].copy()
    triangles = selected[faces]
    normal = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    reverse = np.sum(normal * hull.equations[:, :3], axis=1) < 0
    faces[reverse] = faces[reverse][:, [0, 2, 1]]
    return ConvexPiece(selected, faces, float(hull.volume))


def clip_convex(piece, plane, *, tolerance_m=1e-10):
    """Intersect a convex solid with ``normal @ point + offset <= 0``."""
    if piece is None:
        return None
    plane = np.asarray(plane, dtype=float)
    if plane.shape != (4,) or not np.isfinite(plane).all():
        raise ValueError("A clipping plane requires four finite coefficients")
    length = np.linalg.norm(plane[:3])
    if length == 0:
        raise ValueError("A clipping plane requires a nonzero normal")
    plane = plane / length
    signed = piece.vertices @ plane[:3] + plane[3]
    if signed.max() <= tolerance_m:
        return piece
    if signed.min() >= -tolerance_m:
        return None
    vertices = piece.vertices.copy()
    near = np.abs(signed) <= tolerance_m
    vertices[near] -= signed[near, None] * plane[:3]
    signed[near] = 0
    points = list(vertices[signed <= 0])
    edges = np.unique(
        np.sort(
            np.r_[piece.faces[:, :2], piece.faces[:, 1:], piece.faces[:, ::2]], axis=1
        ),
        axis=0,
    )
    for first, second in edges:
        a, b = signed[first], signed[second]
        if (a < 0 < b) or (b < 0 < a):
            points.append(
                vertices[first] + (vertices[second] - vertices[first]) * a / (a - b)
            )
    return convex_piece(points, tolerance_m=tolerance_m)


def intersect_convex(piece, planes, *, tolerance_m=1e-10):
    """Intersect a solid with a convex envelope without adding any volume."""
    planes = np.asarray(planes, dtype=float)
    if planes.ndim != 2 or planes.shape[1] != 4:
        raise ValueError("Envelope planes must have shape (N, 4)")
    # Triangulated planar faces repeat the same supporting plane. Keep the
    # original coefficients, rather than rounding the actual clipping planes.
    _, indices = np.unique(np.round(planes, 12), axis=0, return_index=True)
    for plane in planes[np.sort(indices)]:
        piece = clip_convex(piece, plane, tolerance_m=tolerance_m)
        if piece is None:
            break
    return piece


def partition_convex(piece, removal_planes, *, tolerance_m=1e-10):
    """Return disjoint hard pieces and the removed convex intersection.

    At each plane the exterior is retained and only the interior proceeds to
    the next cut. Their union, including the final removed region, is the
    original solid; shared boundaries have zero volume.
    """
    retained = []
    remainder = piece
    for plane in np.asarray(removal_planes, dtype=float):
        outside = clip_convex(remainder, -plane, tolerance_m=tolerance_m)
        if outside is not None:
            retained.append(outside)
        remainder = clip_convex(remainder, plane, tolerance_m=tolerance_m)
        if remainder is None:
            break
    accounted = sum(p.volume for p in retained) + (remainder.volume if remainder else 0)
    error = abs(accounted - piece.volume)
    if error > max(1e-15, piece.volume * 1e-8):
        raise ValueError(f"Convex partition does not conserve volume: {error:.6g} m3")
    return retained, remainder


def extract_pad_face(mesh, *, mesh_to_link=None, plane_z_m=0.0, expected_sides=6):
    """Extract the source visual's finite inward Z-plane, without a new cap."""
    triangles = np.asarray(mesh.triangles)
    normals = np.asarray(mesh.face_normals)
    chosen = (np.max(np.abs(triangles[:, :, 2] - plane_z_m), axis=1) <= 1e-8) & (
        normals[:, 2] < -1 + 1e-6
    )
    if not chosen.any():
        raise ValueError("Visual mesh has no outward -Z face on the requested plane")
    patch = unary_union([Polygon(t[:, :2]) for t in triangles[chosen]])
    if patch.geom_type != "Polygon" or patch.interiors:
        raise ValueError(
            "The inward visual face must be one finite polygon without holes"
        )
    points = np.asarray(patch.exterior.coords)[:-1]
    hull = ConvexHull(points)
    polygon = Polygon(points[hull.vertices])
    if abs(polygon.area - patch.area) > max(1e-14, patch.area * 1e-8):
        raise ValueError("The inward visual face is not convex")
    if expected_sides is not None and len(hull.vertices) != expected_sides:
        raise ValueError(
            f"Expected {expected_sides} pad edges, got {len(hull.vertices)}"
        )
    transform = np.eye(4) if mesh_to_link is None else np.asarray(mesh_to_link)
    outer = np.c_[points[hull.vertices], np.full(len(hull.vertices), plane_z_m)]
    outer = outer @ transform[:3, :3].T + transform[:3, 3]
    normal = np.linalg.solve(transform[:3, :3].T, [0, 0, -1.0])
    normal /= np.linalg.norm(normal)
    area_vector = sum(
        (np.cross(a, b) for a, b in zip(outer, np.roll(outer, -1, axis=0))), np.zeros(3)
    )
    if area_vector @ normal < 0:
        outer = outer[::-1]
    area = float(np.linalg.norm(area_vector) / 2)
    center = transform @ [polygon.centroid.x, polygon.centroid.y, plane_z_m, 1]
    return PadFace(outer, normal, center[:3], area)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _mesh_path(urdf, node):
    if node is None:
        raise ValueError("Expected mesh geometry in source URDF")
    filename = node.get("filename")
    if not filename or "://" in filename:
        raise ValueError("URDF mesh filenames must be filesystem paths")
    path = Path(filename)
    return (path if path.is_absolute() else urdf.parent / path).resolve()


def _geometry_transform(node):
    matrix = np.eye(4)
    origin = node.find("origin")
    if origin is not None:
        matrix[:3, :3] = Rotation.from_euler(
            "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
        ).as_matrix()
        matrix[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
    mesh = node.find("geometry/mesh")
    if mesh is None:
        raise ValueError("Finger visual and collision geometry must be mesh geometry")
    scale = np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
    if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Mesh scale must contain three positive finite values")
    matrix[:3, :3] = matrix[:3, :3] @ np.diag(scale)
    return matrix


def _load_mesh(path):
    return trimesh.load(path, force="mesh", process=False)


def _copy_source_mesh(source, output_dir, imported):
    directory = Path("meshes") / f"source-{_sha(source)[:16]}"
    pending = [(source, Path(source.name))]
    while pending:
        path, relative = pending.pop()
        destination = directory / relative
        digest = _sha(path)
        if destination.as_posix() in imported:
            if imported[destination.as_posix()]["sha256"] != digest:
                raise ValueError("Source meshes reference conflicting material files")
            continue
        target = output_dir / destination
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        imported[destination.as_posix()] = {"source": str(path), "sha256": digest}
        if path.suffix.lower() not in {".obj", ".mtl"}:
            continue
        for line in path.read_text().splitlines():
            words = shlex.split(line, comments=True)
            if not words:
                continue
            if path.suffix.lower() == ".obj" and words[0] == "mtllib":
                dependencies = words[1:]
            elif path.suffix.lower() == ".mtl" and (
                words[0].lower().startswith("map_")
                or words[0].lower() in {"bump", "disp", "decal", "norm", "refl"}
            ):
                dependencies = words[-1:]
            else:
                dependencies = []
            for name in dependencies:
                dependency = Path(name)
                if dependency.is_absolute() or ".." in dependency.parts:
                    raise ValueError(
                        "Material dependencies must stay within the mesh directory"
                    )
                pending.append((path.parent / dependency, relative.parent / dependency))
    return (directory / source.name).as_posix()


def _write_piece(piece, path):
    # Full precision avoids moving a gripping face during OBJ serialization.
    with path.open("x") as stream:
        for vertex in piece.vertices:
            stream.write("v " + " ".join(f"{v:.17g}" for v in vertex) + "\n")
        for face in piece.faces:
            stream.write("f " + " ".join(str(int(v) + 1) for v in face) + "\n")


def _collision(name, mesh, template=None):
    node = ET.Element("collision") if template is None else copy.deepcopy(template)
    node.set("name", name)
    for child in list(node):
        if child.tag in {"origin", "geometry"}:
            node.remove(child)
    ET.SubElement(node, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(ET.SubElement(node, "geometry"), "mesh", filename=mesh)
    return node


def _robot(scene, identity):
    robots = scene.get("robots", [])
    if isinstance(robots, dict):
        robots = [{"id": key, **value} for key, value in robots.items()]
    chosen = [r for r in robots if r.get("id") == identity]
    if len(chosen) != 1:
        raise ValueError("Source scene must identify exactly one requested robot")
    return chosen[0]


def _material_provenance(scene, identity, links):
    if scene is None:
        return {"source_contact_laws": None, "source_scene_provided": False}
    robot = _robot(scene, identity)
    groups = {}
    for pair in scene.get("contact_pairs", []):
        for endpoint in ("shape0", "shape1"):
            shape = pair[endpoint]
            prefix, _, link = shape["body"].rpartition("/")
            if prefix != identity or link not in links:
                continue
            key = f"{link}/{shape['collision']}"
            law = {k: v for k, v in pair.items() if k not in {"shape0", "shape1"}}
            encoded = json.dumps(law, sort_keys=True, separators=(",", ":"))
            values = groups.setdefault(key, {})
            if encoded not in values:
                values[encoded] = {"law": law, "explicit_pair_count": 0}
            values[encoded]["explicit_pair_count"] += 1
    return {
        "source_scene_provided": True,
        "source_scene_hash": scene.get("scene_hash"),
        "source_contact_laws": robot.get(
            "source_contact", robot.get("collision_materials")
        ),
        "explicit_pair_laws_by_old_ordinal": {
            key: list(values.values()) for key, values in groups.items()
        },
        "application": "Provenance only; caller remaps contacts using ordinal-map.json",
    }


def rebuild_finger_pads(
    source_urdf,
    output_dir,
    *,
    links=("link7", "link8"),
    thickness_m=0.001,
    source_scene=None,
    robot_id=None,
):
    """Generate a new self-contained URDF, convex pieces and face metadata."""
    source_urdf, output_dir = Path(source_urdf).resolve(), Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    if not np.isfinite(thickness_m) or thickness_m <= 0:
        raise ValueError("Pad thickness must be positive and finite")
    if not links or len(set(links)) != len(links):
        raise ValueError("Finger links must be nonempty and unique")
    if any(Path(name).name != name or name in {".", ".."} for name in links):
        raise ValueError("Finger link names must be plain identifiers")
    if source_scene is not None:
        declared = Path(_robot(source_scene, robot_id)["urdf"])
        declared = declared if declared.is_absolute() else asset_path(declared)
        if _sha(declared) != _sha(source_urdf):
            raise ValueError("Source scene robot URDF does not match the input URDF")
    tree = ET.parse(source_urdf)
    source_tree = copy.deepcopy(tree)
    selected = {name: tree.find(f"link[@name='{name}']") for name in links}
    if any(node is None for node in selected.values()):
        raise ValueError("Requested finger link is missing from source URDF")
    visuals = {}
    for name, node in selected.items():
        if len(node.findall("visual")) != 1:
            raise ValueError("Each finger must have one source visual mesh")
        visual = node.find("visual")
        path = _mesh_path(source_urdf, visual.find("geometry/mesh"))
        mesh = _load_mesh(path)
        matrix = _geometry_transform(visual)
        envelope = convex_piece(
            np.asarray(mesh.vertices) @ matrix[:3, :3].T + matrix[:3, 3]
        )
        if envelope is None:
            raise ValueError("A complete source finger visual must enclose 3-D volume")
        face = extract_pad_face(mesh, mesh_to_link=matrix)
        pad = face.prism(thickness_m)
        if (
            np.max(pad.vertices @ envelope.planes[:, :3].T + envelope.planes[:, 3])
            > 1e-9
        ):
            raise ValueError("Inward pad thickness exceeds the source visual envelope")
        visuals[name] = path, face, envelope
    if len({_sha(path) for path, _, _ in visuals.values()}) != 1:
        raise ValueError("Finger visuals must share the same source mesh SHA256")
    materials = _material_provenance(source_scene, robot_id, links)
    output_dir.mkdir(parents=True)
    meshes = output_dir / "meshes"
    meshes.mkdir()
    imported = {}
    for mesh in tree.findall(".//mesh"):
        source = _mesh_path(source_urdf, mesh)
        mesh.set("filename", _copy_source_mesh(source, output_dir, imported))
    mapping, faces, metrics = {}, {}, {}
    for name, link in selected.items():
        _, face, envelope = visuals[name]
        mask = face.removal_planes(thickness_m)
        pad = face.prism(thickness_m)
        original_link = source_tree.find(f"link[@name='{name}']")
        original_collisions = original_link.findall("collision")
        old_nodes = link.findall("collision")
        old_indices = {id(node): i for i, node in enumerate(old_nodes)}
        children = []
        ordinal = 0
        rows, volumes, roles = [], [], []
        pad_sources = []
        max_vertices = len(pad.vertices)
        for child in list(link):
            if child.tag != "collision":
                children.append(child)
                continue
            old_ordinal = old_indices[id(child)]
            original = original_collisions[old_ordinal]
            source = _mesh_path(source_urdf, original.find("geometry/mesh"))
            mesh = _load_mesh(source)
            matrix = _geometry_transform(original)
            piece = convex_piece(
                np.asarray(mesh.vertices) @ matrix[:3, :3].T + matrix[:3, 3]
            )
            if piece is None:
                raise ValueError("Source collision must have positive convex volume")
            clipped = intersect_convex(piece, envelope.planes)
            if clipped is None:
                retained, removed = [], None
            else:
                retained, removed = partition_convex(clipped, mask)
            indices, names = [], []
            if clipped is piece and removed is None:
                replacements = [(child, piece)]
            else:
                if removed is not None:
                    pad_sources.append(old_ordinal)
                replacements = []
                for index, hard in enumerate(retained):
                    relative = f"meshes/{name}-old{old_ordinal}-hard{index}.obj"
                    _write_piece(hard, output_dir / relative)
                    replacements.append(
                        (
                            _collision(
                                f"{name}_old{old_ordinal}_hard{index}",
                                relative,
                                template=child,
                            ),
                            hard,
                        )
                    )
            for node, hard in replacements:
                children.append(node)
                indices.append(ordinal)
                names.append(node.get("name"))
                roles.append(
                    {"ordinal": ordinal, "role": "hard", "old_ordinal": old_ordinal}
                )
                ordinal += 1
                max_vertices = max(max_vertices, len(hard.vertices))
            rows.append(
                {
                    "old_ordinal": old_ordinal,
                    "old_name": original.get("name"),
                    "new_hard_ordinals": indices,
                    "new_hard_names": names,
                }
            )
            volumes.append(
                {
                    "old_ordinal": old_ordinal,
                    "original_m3": piece.volume,
                    "envelope_clipped_m3": clipped.volume if clipped else 0.0,
                    "outside_visual_envelope_m3": max(
                        0.0, piece.volume - (clipped.volume if clipped else 0.0)
                    ),
                    "retained_m3": sum(p.volume for p in retained),
                    "removed_m3": removed.volume if removed else 0.0,
                }
            )
        pad_relative = f"meshes/{name}-inner-pad.obj"
        _write_piece(pad, output_dir / pad_relative)
        pad_node = _collision(f"{name}_inner_pad", pad_relative)
        children.append(pad_node)
        roles.append(
            {"ordinal": ordinal, "role": "pad", "source_old_ordinals": pad_sources}
        )
        link[:] = children
        mapping[name] = {
            "old_collision_count": len(old_nodes),
            "new_collision_count": ordinal + 1,
            "old_to_new": rows,
            "pad_ordinal": ordinal,
            "pad_source_old_ordinals": pad_sources,
            "roles": roles,
        }
        faces[name] = {
            "center_in_finger_m": face.center.tolist(),
            "normal_in_finger": face.normal.tolist(),
            "polygon_in_finger_m": face.vertices.tolist(),
            "thickness_m": thickness_m,
            "additional_outward_thickness_m": 0.0,
            "pad_collision_ordinal": ordinal,
        }
        metrics[name] = {
            "outer_area_m2": face.area,
            "pad_volume_m3": pad.volume,
            "source_piece_volume_partition": volumes,
            "largest_new_mesh_vertex_count": max_vertices,
            "visual_convex_envelope_volume_m3": envelope.volume,
            "visual_convex_envelope_planes_in_finger": envelope.planes.tolist(),
            "hard_removal_halfspaces_in_finger": mask.tolist(),
        }
    destination = output_dir / source_urdf.name
    ET.indent(tree, space="  ")
    tree.write(destination, encoding="utf-8", xml_declaration=True)
    atomic_json(output_dir / "ordinal-map.json", mapping)
    atomic_json(output_dir / "contact-faces.json", {"finger_pad_contact_faces": faces})
    atomic_json(output_dir / "material-provenance.json", materials)
    manifest = {
        "schema": "sim_exam.finger_pad_rebuild.v1",
        "assumption": "A: visual Z=0 face is rubber exterior; thickness points into finger",
        "source_urdf": str(source_urdf),
        "source_urdf_sha256": _sha(source_urdf),
        "source_scene_canonical_sha256": hashlib.sha256(
            json.dumps(source_scene, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if source_scene is not None
        else None,
        "generator_sha256": _sha(__file__),
        "output_urdf": destination.name,
        "thickness_m": thickness_m,
        "additional_outward_thickness_m": 0.0,
        "joint_inertia_visual_geometry_unchanged": True,
        "contact_laws_applied": False,
        "material_recommendations": {
            "hard": "Caller assigns condim3; retain source normal/sliding parameters",
            "pad": "Caller retains source normal/sliding and explicit source soft coefficients",
            "calibration": "Finite-face torsion/rolling coefficients remain uncalibrated",
        },
        "imported_meshes": imported,
        "geometry_metrics": metrics,
        "files": {
            str(path.relative_to(output_dir)): _sha(path)
            for path in sorted(output_dir.rglob("*"))
            if path.is_file()
        },
    }
    atomic_json(output_dir / "manifest.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-urdf", type=Path)
    parser.add_argument("--source-scene", type=Path)
    parser.add_argument("--robot-id")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--links", nargs="+", default=["link7", "link8"])
    parser.add_argument("--thickness-m", type=float, default=0.001)
    args = parser.parse_args(argv)
    scene = json.loads(args.source_scene.read_text()) if args.source_scene else None
    if args.source_urdf is None:
        if scene is None or not args.robot_id:
            parser.error("Provide --source-urdf, or --source-scene with --robot-id")
        args.source_urdf = asset_path(_robot(scene, args.robot_id)["urdf"])
    if scene is not None and not args.robot_id:
        parser.error("--source-scene requires --robot-id for material provenance")
    manifest = rebuild_finger_pads(
        args.source_urdf,
        args.output_dir,
        links=tuple(args.links),
        thickness_m=args.thickness_m,
        source_scene=scene,
        robot_id=args.robot_id,
    )
    print(
        json.dumps(
            {
                "output": str(args.output_dir),
                "urdf": manifest["output_urdf"],
                "links": list(manifest["geometry_metrics"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
