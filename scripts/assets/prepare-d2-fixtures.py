"""Build scanned-oak cabinet PBR and a rounded warm-white glazed picking tray."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
SOURCE = ASSETS / "tasks/d2/sources/oak-veneer-01"
DEST = ASSETS / "tasks/d2"


def load_helper():
    spec = importlib.util.spec_from_file_location(
        "d2_cabinet", ROOT / "scripts/assets/prepare-d2-cabinet.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def rounded_ring(sx, sy, r, z):
    points = []
    for cx, cy, a in [
        (sx / 2 - r, sy / 2 - r, 0),
        (-sx / 2 + r, sy / 2 - r, 90),
        (-sx / 2 + r, -sy / 2 + r, 180),
        (sx / 2 - r, -sy / 2 + r, 270),
    ]:
        for angle in np.deg2rad(np.linspace(a, a + 90, 9)):
            points.append([cx + r * np.cos(angle), cy + r * np.sin(angle), z])
    return np.asarray(points)


def main():
    h = load_helper()
    out = DEST / "cabinet-oak-v4"
    out.mkdir(parents=True, exist_ok=False)
    provenance = json.loads((SOURCE / "provenance.json").read_text())
    for info in provenance["maps"].values():
        assert h.sha(SOURCE / info["file"]) == info["sha256"]
    color = Image.open(SOURCE / provenance["maps"]["Diffuse"]["file"]).convert("RGB")
    n = (
        np.asarray(
            Image.open(SOURCE / provenance["maps"]["nor_gl"]["file"]).convert("RGB"),
            dtype=float,
        )
        / 127.5
        - 1
    )
    n[:, :, :2] *= 0.3
    n[:, :, 2] = np.sqrt(np.maximum(1 - (n[:, :, :2] ** 2).sum(2), 0))
    normal = Image.fromarray(np.rint((n + 1) * 127.5).clip(0, 255).astype(np.uint8))
    rough = (
        np.asarray(
            Image.open(SOURCE / provenance["maps"]["Rough"]["file"]).convert("L"),
            dtype=float,
        )
        / 255
    )
    mr = np.zeros((*rough.shape, 3), dtype=np.uint8)
    mr[:, :, 0] = 255
    mr[:, :, 1] = np.rint((0.34 + 0.2 * rough) * 255).astype(np.uint8)
    material = trimesh.visual.material.PBRMaterial(
        name="Scanned oak veneer, satin clear finish",
        baseColorTexture=color,
        normalTexture=normal,
        metallicRoughnessTexture=Image.fromarray(mr),
        metallicFactor=0,
        roughnessFactor=1,
        baseColorFactor=[255, 255, 255, 255],
    )
    catalog = {}
    for i, (name, size) in enumerate(h.PANELS.items()):
        mesh = h.panel(size, i, material)
        path = out / (name + ".glb")
        mesh.export(path)
        catalog[name] = dict(
            file=path.name,
            sha256=h.sha(path),
            bounds=mesh.bounds.tolist(),
            size_m=size,
            faces=len(mesh.faces),
        )
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                revision="d2-cabinet-oak-v4",
                source=provenance,
                material="Unmodified scanned oak diffuse; authored satin roughness; reduced pore normals",
                assets=catalog,
            ),
            indent=2,
        )
        + "\n"
    )
    out = DEST / "tray-glazed-v1"
    out.mkdir(parents=True, exist_ok=False)
    rings = [
        rounded_ring(*x)
        for x in [
            (0.216, 0.296, 0.013, 0),
            (0.22, 0.30, 0.016, 0.004),
            (0.22, 0.30, 0.016, 0.041),
            (0.216, 0.296, 0.014, 0.045),
            (0.208, 0.288, 0.012, 0.045),
            (0.204, 0.284, 0.010, 0.041),
            (0.204, 0.284, 0.010, 0.010),
            (0.198, 0.278, 0.007, 0.008),
        ]
    ]
    count = len(rings[0])
    vertices = np.concatenate(rings)
    faces = []
    for j in range(len(rings) - 1):
        for i in range(count):
            a = j * count + i
            b = j * count + (i + 1) % count
            c = (j + 1) * count + i
            d = (j + 1) * count + (i + 1) % count
            faces.extend([[a, b, c], [b, d, c]])
    vertices = np.vstack([vertices, [0, 0, 0.008], [0, 0, 0]])
    for i in range(count):
        faces.extend(
            [
                [
                    (len(rings) - 1) * count + i,
                    (len(rings) - 1) * count + (i + 1) % count,
                    len(vertices) - 2,
                ],
                [(i + 1) % count, i, len(vertices) - 1],
            ]
        )
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    mesh.fix_normals()
    parts = {
        "basket_floor": ([0, 0, 0.004], [0.22, 0.30, 0.008]),
        "basket_x-1": ([-0.106, 0, 0.0225], [0.008, 0.30, 0.045]),
        "basket_x1": ([0.106, 0, 0.0225], [0.008, 0.30, 0.045]),
        "basket_y-1": ([0, -0.146, 0.0225], [0.22, 0.008, 0.045]),
        "basket_y1": ([0, 0.146, 0.0225], [0.22, 0.008, 0.045]),
    }
    centers = mesh.triangles_center
    assignment = []
    for c in centers:
        if c[2] <= 0.009:
            assignment.append("basket_floor")
        elif 0.11 - abs(c[0]) < 0.15 - abs(c[1]):
            assignment.append("basket_x" + ("1" if c[0] > 0 else "-1"))
        else:
            assignment.append("basket_y" + ("1" if c[1] > 0 else "-1"))
    assignment = np.array(assignment)
    catalog = {}
    # Fine ceramic glaze: dielectric, warm white, smooth reflection, no painted grime.
    size = 512
    rng = np.random.default_rng(23)
    noise = rng.normal(0, 0.4, (size, size))
    rgb = np.clip(np.array([231, 228, 218]) + noise[:, :, None], 0, 255).astype(
        np.uint8
    )
    packed = np.zeros((size, size, 3), dtype=np.uint8)
    packed[:, :, 0] = 255
    packed[:, :, 1] = np.clip(77 + noise, 0, 255).astype(np.uint8)
    normal = Image.new("RGB", (size, size), (128, 128, 255))
    material = trimesh.visual.material.PBRMaterial(
        name="Warm white glazed tray",
        baseColorTexture=Image.fromarray(rgb),
        normalTexture=normal,
        metallicRoughnessTexture=Image.fromarray(packed),
        metallicFactor=0,
        roughnessFactor=1,
        baseColorFactor=[255, 255, 255, 255],
    )
    for name, (center, physical_size) in parts.items():
        fragment = mesh.copy()
        fragment.update_faces(assignment == name)
        fragment.remove_unreferenced_vertices()
        fragment.apply_translation(-np.asarray(center))
        uv = (fragment.vertices[:, :2] + center[:2]) / 0.1
        fragment.visual = trimesh.visual.texture.TextureVisuals(
            uv=uv, material=material
        )
        path = out / (name + ".glb")
        fragment.export(path)
        catalog[name] = dict(
            file=path.name,
            sha256=h.sha(path),
            bounds=fragment.bounds.tolist(),
            size_m=physical_size,
            faces=len(fragment.faces),
        )
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                revision="d2-tray-glazed-v1",
                source="Project-authored rounded tray geometry and estimated glaze PBR",
                collision="Original rectangular shell retained; rounded visual corners differ by up to 5 mm",
                assets=catalog,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
