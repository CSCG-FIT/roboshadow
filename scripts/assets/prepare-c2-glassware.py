"""Prepare calibrated glassware with large, opaque graduation printing.

The archive has degenerate bridge triangles connecting otherwise separate props.
Discard those before component selection. Units are metres; exported vessels are
Z-up, centred on their axis, with their outer base at z=0. Calibration stretches
vertical bands only, so each original printed mark encloses its labelled volume.
Without an archive, regenerate only the printing on the existing vessels.
"""

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy.integrate import cumulative_trapezoid
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_path, asset_root  # noqa: E402

ASSETS = asset_root()
PRINT_ROWS = {
    "erlenmeyer": {150: 79, 200: 398, 250: 885},
    "beaker": {50: 1176, 100: 1358, 150: 1541, 200: 1727, 250: 1911},
}
PRINT_STYLE = (
    "Generated DejaVu Sans Bold numerals and 18 px ticks at the original "
    "calibrated heights; opaque non-transmissive ink, unchanged vessel geometry."
)


def graduation_mask():
    """Keep each calibrated tick centre, and replace the small atlas lettering."""
    mask = Image.new("L", (2048, 2048))
    draw = ImageDraw.Draw(mask)
    font = ImageFont.truetype(str(asset_path("fonts/DejaVuSans-Bold.ttf")), 120)
    unit = ImageFont.truetype(str(asset_path("fonts/DejaVuSans-Bold.ttf")), 72)
    for marks in PRINT_ROWS.values():
        rows = list(marks.values())
        draw.line((1126, min(rows), 1126, max(rows)), fill=255, width=16)
        for amount, row in marks.items():
            draw.line((1126, row, 1265, row), fill=255, width=18)
            text = Image.new("L", (360, 150))
            ImageDraw.Draw(text).text(
                (6, 75), str(amount), font=font, fill=255, anchor="lm", stroke_width=3
            )
            # These UV islands run upward in image-row coordinates.
            text = text.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            mask.paste(text, (1285, row - 75), text)
        text = Image.new("L", (180, 100))
        ImageDraw.Draw(text).text(
            (0, 50), "mL", font=unit, fill=255, anchor="lm", stroke_width=2
        )
        text = text.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        mask.paste(text, (1285, rows[-1] + 50), text)
    return mask


def apply_print(mesh, destination, mask):
    ink = np.asarray(mask, dtype=float) / 255
    rgba = np.full((*ink.shape, 4), 255, dtype=np.uint8)
    rgba[:, :, :3] = np.rint(
        255 - ink[:, :, None] * (255 - np.array([8, 12, 16]))
    ).astype(np.uint8)
    rgba[:, :, 3] = np.rint(35 + 220 * ink).astype(np.uint8)
    mr = np.zeros((*ink.shape, 3), dtype=np.uint8)
    mr[:, :, 0] = np.rint(255 * (1 - ink)).astype(np.uint8)
    mr[:, :, 1] = np.rint(20 + 165 * ink).astype(np.uint8)
    mesh.visual.material = trimesh.visual.material.PBRMaterial(
        name="laboratory_glass_with_bold_graduations",
        baseColorTexture=Image.fromarray(rgba),
        metallicRoughnessTexture=Image.fromarray(mr),
        baseColorFactor=[255, 255, 255, 255],
        metallicFactor=0.0,
        roughnessFactor=1.0,
        alphaMode="BLEND",
        doubleSided=True,
    )
    extensions = {
        "KHR_materials_ior": {"ior": 1.47},
        "KHR_materials_transmission": {"transmissionFactor": 0.95},
    }

    def material_extensions(tree):
        material = tree["materials"][0]
        extensions["KHR_materials_transmission"]["transmissionTexture"] = dict(
            material["pbrMetallicRoughness"]["metallicRoughnessTexture"]
        )
        material["extensions"] = extensions
        tree["extensionsUsed"] = list(extensions)

    mesh.export(destination, tree_postprocessor=material_extensions)
    return extensions


def regenerate_print(output):
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    mask = graduation_mask()
    for name, info in manifest["vessels"].items():
        path = output / f"{name}.glb"
        mesh = trimesh.load(path, force="mesh", process=False)
        before = (mesh.vertices.copy(), mesh.faces.copy(), mesh.visual.uv.copy())
        info["material_extensions"] = apply_print(mesh, path, mask)
        check = trimesh.load(path, force="mesh", process=False)
        for expected, actual in zip(
            before, (check.vertices, check.faces, check.visual.uv)
        ):
            if not np.array_equal(expected, actual):
                raise ValueError(f"{name}: printing changed the calibrated geometry")
        info["mesh_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest["print_color_srgb"] = [8, 12, 16]
    manifest["print_geometry"] = PRINT_STYLE
    mask.save(output / "graduations-mask.png")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def target_card(info, level, volume, destination, *, variant=0):
    """Design reference to the calibrated print height, never a rollout image."""
    image = Image.new("RGB", (800, 640), "#f2f1ec")
    draw = ImageDraw.Draw(image)
    title = ImageFont.truetype(str(asset_path("fonts/DejaVuSans.ttf")), 30)
    font = ImageFont.truetype(str(asset_path("fonts/DejaVuSans.ttf")), 22)
    draw.text(
        (32, 24),
        f"C2 / L{level}     "
        + ("POUR ALL 200 mL" if level == 1 else f"TARGET {volume} mL"),
        font=title,
        fill="#253c47",
    )
    draw.text(
        (32, 72),
        "Return: source pad / "
        + (
            "32 mm forward (+X)" if level == 1 and variant == 1 else "original position"
        ),
        font=ImageFont.truetype(str(asset_path("fonts/DejaVuSans.ttf")), 19),
        fill="#253c47",
    )
    profile = np.asarray(info["profile"])
    z, radius = profile[:, 0], profile[:, 1]
    scale = min(430 / z[-1], 170 / radius.max())
    cx, bottom = 335, 555
    left = [(cx - r * scale, bottom - h * scale) for r, h in zip(radius, z)]
    right = [
        (cx + r * scale, bottom - h * scale) for r, h in zip(radius[::-1], z[::-1])
    ]
    draw.polygon(left + right, fill="#dce7e8", outline="#496776", width=3)
    target_height = info["marks_ml"][str(volume)]
    rows = z <= target_height
    fill = [(cx - r * scale, bottom - h * scale) for r, h in zip(radius[rows], z[rows])]
    fill += [
        (cx + r * scale, bottom - h * scale)
        for r, h in zip(radius[rows][::-1], z[rows][::-1])
    ]
    draw.polygon(fill, fill="#83bfd3")
    for amount, height in info["marks_ml"].items():
        y = bottom - height * scale
        draw.line((cx + 50, y, cx + 110, y), fill="#294653", width=3)
        draw.text((cx + 125, y - 12), amount + " mL", font=font, fill="#294653")
    y = bottom - target_height * scale
    draw.line((cx - 175, y, cx + 112, y), fill="#b44532", width=4)
    draw.text(
        (32, 599), "REFERENCE / calibrated print height", font=font, fill="#516974"
    )
    image.save(destination)


def components(mesh):
    valid = mesh.area_faces > 1e-12
    _, inverse = np.unique(np.round(mesh.vertices, 6), axis=0, return_inverse=True)
    faces = inverse[mesh.faces[valid]]
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    graph = coo_matrix(
        (np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
        shape=(int(inverse.max()) + 1,) * 2,
    )
    _, labels = connected_components(graph, directed=False)
    return labels[inverse[mesh.faces[:, 0]]], valid


def mark_point(mesh, u, image_row):
    """Locate a supplied horizontal print line by barycentric UV interpolation."""
    point = np.array([u, 1 - image_row / 2048])
    uv = mesh.visual.uv[mesh.faces]
    a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    d = point - uv[:, 0]
    det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    safe = np.where(np.abs(det) > 1e-12, det, np.inf)
    s = (d[:, 0] * b[:, 1] - d[:, 1] * b[:, 0]) / safe
    t = (a[:, 0] * d[:, 1] - a[:, 1] * d[:, 0]) / safe
    use = (np.abs(det) > 1e-12) & (s >= 0) & (t >= 0) & (s + t <= 1)
    if not use.any():
        raise ValueError(f"Print line at {point} is not on the selected glassware")
    tri = mesh.triangles[use]
    points = (1 - s[use] - t[use])[:, None] * tri[:, 0]
    points += s[use, None] * tri[:, 1] + t[use, None] * tri[:, 2]
    return np.median(points, axis=0)


def radial_profile(mesh, floor):
    heights = np.linspace(floor, mesh.bounds[1, 2] - 0.0002, 321)
    inner, outer = [], []
    for height in heights:
        segments = trimesh.intersections.mesh_plane(mesh, [0, 0, 1], [0, 0, height])
        radii = np.linalg.norm(segments.reshape(-1, 3)[:, :2], axis=1)
        # Two concentric walls; ignore the beaker's small pouring lip.
        inner.append(float(np.percentile(radii, 25)))
        outer.append(float(np.percentile(radii, 75)))
    return heights, np.array(inner), np.array(outer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?")
    parser.add_argument("--output", type=Path, default=ASSETS / "tasks/c2/glassware-v2")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.archive is None:
        regenerate_print(args.output)
        print(args.output / "manifest.json")
        return
    archive_bytes = args.archive.read_bytes()
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        original = archive.read("laboratory-glassware-set/model.glb")
        label_bytes = archive.read(
            "laboratory-glassware-set/textures/glassware_labels.jpg"
        )
    original_scene = trimesh.load_scene(
        io.BytesIO(original), file_type="glb", process=False
    )
    combined = original_scene.geometry["Glass_1"]
    labels, valid = components(combined)
    mask = graduation_mask()
    manifest = {
        "schema": "robobench.c2-glassware.v2",
        "print_color_srgb": [8, 12, 16],
        "print_geometry": PRINT_STYLE,
        "source_archive": args.archive.name,
        "source_archive_sha256": hashlib.sha256(archive_bytes).hexdigest(),
        "source_glb_sha256": hashlib.sha256(original).hexdigest(),
        "license": "User-provided archive; no license file included. No third-party license asserted.",
        "units": "m",
        "up_axis": "Z",
        "calibration": "Piecewise vertical scaling to the supplied print lines; cavity volumes integrate pi*r(z)^2.",
        "vessels": {},
    }
    specs = {
        "erlenmeyer": (2, 0.0030, 0.61, {150: 79, 200: 398, 250: 885}),
        "beaker": (
            7,
            0.0025,
            0.65,
            {50: 1176, 100: 1358, 150: 1541, 200: 1727, 250: 1911},
        ),
    }
    for name, (component, floor, u, marks) in specs.items():
        mesh = combined.submesh(
            [np.flatnonzero((labels == component) & valid)], append=True, repair=False
        )
        xyz = mesh.vertices[:, [0, 2, 1]].copy()
        xyz[:, 1] *= -1
        xyz[:, :2] -= (xyz[:, :2].min(0) + xyz[:, :2].max(0)) / 2
        xyz[:, 2] -= xyz[:, 2].min()
        # The supplied 250 mL flask is oversized. Bring its diameter into a
        # laboratory 250 mL range before the small vertical-band calibration.
        if name == "erlenmeyer":
            xyz[:, :2] *= 0.84
        mesh.vertices = xyz
        marked = {
            volume: float(mark_point(mesh, u, row)[2]) for volume, row in marks.items()
        }
        label_point = mark_point(mesh, 0.68, next(iter(marks.values())))
        label_heading = float(np.arctan2(label_point[1], label_point[0]))
        z, ri, ro = radial_profile(mesh, floor)
        # Include print heights exactly in the numerical integration grid.
        zs = np.unique(np.r_[z, list(marked.values())])
        ri, ro = np.interp(zs, z, ri), np.interp(zs, z, ro)
        z = zs
        volumes = cumulative_trapezoid(np.pi * ri**2, z, initial=0) * 1e6
        anchors = np.r_[floor, list(marked.values())]
        measured = np.interp(anchors, z, volumes)
        band_scale = np.diff([0, *marks]) / np.diff(measured)
        mapped = np.r_[floor, floor + np.cumsum(np.diff(anchors) * band_scale)]

        def calibrate(heights):
            result = np.interp(heights, anchors, mapped)
            result = np.where(heights < floor, heights, result)
            return np.where(
                heights > anchors[-1],
                mapped[-1] + (heights - anchors[-1]) * band_scale[-1],
                result,
            )

        mesh.vertices[:, 2] = calibrate(xyz[:, 2])
        z = calibrate(z)
        calibrated_volume = cumulative_trapezoid(np.pi * ri**2, z, initial=0) * 1e6
        extensions = apply_print(mesh, args.output / f"{name}.glb", mask)
        solid = mesh.copy()
        solid.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=5)
        if not solid.is_watertight or solid.volume <= 0:
            raise ValueError(f"{name}: the glass wall must be a closed solid")
        marks_out = {str(v): float(calibrate(np.array(h))) for v, h in marked.items()}
        manifest["vessels"][name] = {
            "source_geometry": "Glass_1",
            "source_component": component,
            "size_m": mesh.extents.tolist(),
            "bounds_m": mesh.bounds.tolist(),
            "center_of_mass_m": solid.center_mass.tolist(),
            "unit_mass_inertia_m2": (solid.moment_inertia / solid.volume).tolist(),
            "floor_m": floor,
            "rim_m": float(mesh.bounds[1, 2]),
            "profile": np.column_stack([z, ri, ro]).tolist(),
            "marks_ml": marks_out,
            "label_heading_rad": label_heading,
            "capacity_ml": float(calibrated_volume[-1]),
            "calibrated_mark_volumes_ml": {
                v: float(np.interp(h, z, calibrated_volume))
                for v, h in marks_out.items()
            },
            "vertical_band_scale": band_scale.tolist(),
            "mouth_radius_m": float(ri[-1]),
            "material_extensions": extensions.copy(),
            "mesh_sha256": hashlib.sha256(
                (args.output / f"{name}.glb").read_bytes()
            ).hexdigest(),
        }
        if name == "erlenmeyer":
            for volume in (200, 250):
                top = np.interp(volume, calibrated_volume, z)
                selected = z < top
                outline = np.column_stack(
                    [
                        np.r_[0, ri[selected], np.interp(top, z, ri), 0],
                        np.r_[floor, z[selected], top, top],
                    ]
                )
                water = trimesh.creation.revolve(outline, sections=64)
                water.visual = trimesh.visual.TextureVisuals(
                    material=trimesh.visual.material.PBRMaterial(
                        name="water",
                        baseColorFactor=[160, 215, 235, 255],
                        roughnessFactor=0.08,
                        metallicFactor=0,
                        doubleSided=True,
                    )
                )
                water.export(args.output / f"initial-water-{volume}ml.glb")
    (args.output / "glassware_labels.jpg").write_bytes(label_bytes)
    mask.save(args.output / "graduations-mask.png")
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for level, kind, volumes in [
        (1, "beaker", [200, 200]),
        (2, "beaker", [100, 200]),
        (3, "erlenmeyer", [150, 200]),
    ]:
        for variant, volume in enumerate(volumes):
            target_card(
                manifest["vessels"][kind],
                level,
                volume,
                args.output / f"target-L{level}-{variant}.png",
                variant=variant,
            )
    print(args.output / "manifest.json")


if __name__ == "__main__":
    main()
