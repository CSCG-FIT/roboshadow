"""Cover the V100 fingers' inner faces with thin black foam sheets.

  python scripts/assets/prepare-piper-foam-pads.py

A visual-only sheet follows the whole inner finger face, from the white tip
face back to the base step. The recorded openings already measure the gap
between the real sponges (the gripper reads about 0 m when it closes on
nothing), so the delivered collision fingers stay as they are.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from sim_exam.paths import asset_root

CONFIG = Path(__file__).with_name("piper-foam-pads-v100.json")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def diamond_textures(config):
    """Seamless tile of raised diagonal ridges over dark open cells.

    A construction matched by eye to the real wrist RGB, not a scan.
    """
    width, height = config["texture_resolution"]
    cells = config["tile_cells"]
    x = (np.arange(width)[None, :] + 0.5) * cells / width
    y = (np.arange(height)[:, None] + 0.5) * cells / height
    # Ridges along both diagonals; integer cells keep the tile seamless.
    ridge = np.maximum(np.cos(np.pi * (x + y)) ** 16, np.cos(np.pi * (x - y)) ** 16)
    rng = np.random.default_rng(1729)
    pores = rng.random((height, width))
    relief = np.clip(0.75 * ridge + 0.12 * pores, 0, 1)
    low, high = config["shade"]
    shade = np.rint(low + (high - low) * relief).astype(np.uint8)
    color = Image.fromarray(np.repeat(shade[..., None], 3, axis=2), "RGB")
    dy, dx = np.gradient(relief)
    normal = np.dstack((-dx * 2.0, -dy * 2.0, np.ones_like(relief)))
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    normal = Image.fromarray(
        np.rint((normal * 0.5 + 0.5) * 255).astype(np.uint8), "RGB"
    )
    low, high = config["roughness_range"]
    packed = np.zeros((height, width, 3), dtype=np.uint8)
    packed[..., 0] = 255
    packed[..., 1] = np.rint((high - (high - low) * relief) * 255).astype(np.uint8)
    return color, normal, Image.fromarray(packed, "RGB")


def finger_geometry(root, paths):
    """Order-independent digest of the triangles of one finger's visual parts."""
    triangles = np.concatenate(
        [
            trimesh.load(root / path, force="mesh", process=False).triangles
            for path in paths
        ]
    ).reshape(-1, 9)
    rows = np.round(triangles, 7) + 0.0
    rows = rows[np.lexsort(rows.T[::-1])]
    return hashlib.sha256(rows.tobytes()).hexdigest()


def inner_profile(finger, length, step):
    """Height and half width of the inner face at stations from the tip.

    The V100 inner face is flat across the finger at every station: it is
    the white tip face at z=0, then recedes to z=2 mm and widens toward the
    base. Stations include the white face's corner rows, so its tapered
    outline is kept exactly.
    """
    corners = -np.unique(np.round(-finger["white"].vertices[:, 1], 9))
    rows = np.r_[-np.arange(0, length, step), -length, corners, -1e-7]
    stations = np.unique(rows)[::-1]
    stations = stations[(stations <= -1e-7) & (stations >= -length)]
    profile = []
    for y in stations:
        segments = trimesh.intersections.mesh_plane(
            finger["all"], [0, 1, 0], [0, y, 0]
        ).reshape(-1, 3)
        z = segments[:, 2].min()
        face = segments[segments[:, 2] < z + 5e-5]
        low, high = face[:, 0].min(), face[:, 0].max()
        if abs(low + high) > 2e-5:
            raise ValueError(f"Inner finger face is not symmetric at y={y:.4f}")
        profile.append((y, max(z, 0.0), (high - low) / 2))
    return np.asarray(profile)


def sheet(profile, thickness, embed, columns):
    """Closed sheet: gap-side surface offset by ``thickness`` from the face."""
    u = np.linspace(-1, 1, columns)
    rows = []
    for depth in (-thickness, embed):
        rows.append(
            np.stack(
                [
                    np.outer(profile[:, 2], u),
                    np.repeat(profile[:, 0, None], columns, 1),
                    np.repeat(profile[:, 1, None] + depth, columns, 1),
                ],
                axis=-1,
            )
        )
    front, back = rows
    n, m = front.shape[:2]
    vertices = np.concatenate([front.reshape(-1, 3), back.reshape(-1, 3)])
    offset = n * m

    def index(i, j, layer=0):
        return layer * offset + i * m + j

    faces = []
    for i in range(n - 1):
        for j in range(m - 1):
            a, b = index(i, j), index(i, j + 1)
            c, d = index(i + 1, j), index(i + 1, j + 1)
            faces += [[a, b, d], [a, d, c]]
            faces += [[a + offset, d + offset, b + offset]]
            faces += [[a + offset, c + offset, d + offset]]
    ring = (
        [(0, j) for j in range(m)]
        + [(i, m - 1) for i in range(1, n)]
        + [(n - 1, j) for j in range(m - 2, -1, -1)]
        + [(i, 0) for i in range(n - 2, 0, -1)]
    )
    for (i0, j0), (i1, j1) in zip(ring, ring[1:] + ring[:1]):
        a, b = index(i0, j0), index(i1, j1)
        faces += [[a, a + offset, b], [b, a + offset, b + offset]]
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    if not mesh.is_watertight or mesh.volume <= 0:
        raise ValueError("The V100 pad sheet must be closed with positive volume")
    return mesh


def sheet_mesh(mesh, images, tile_m):
    """Metric, tiled UVs on the gap-side face so the ridges keep their pitch."""
    vertices = mesh.triangles.reshape(-1, 3).copy()
    faces = np.arange(len(vertices)).reshape(-1, 3)
    normals = np.repeat(mesh.face_normals, 3, axis=0)
    uv = np.zeros((len(vertices), 2))
    for axis in range(3):
        selected = np.argmax(np.abs(normals), axis=1) == axis
        axes = [i for i in range(3) if i != axis]
        uv[selected] = vertices[selected][:, axes] / tile_m
    color, normal, packed = images
    material = trimesh.visual.material.PBRMaterial(
        name="black_diamond_foam",
        baseColorFactor=[255, 255, 255, 255],
        baseColorTexture=color,
        normalTexture=normal,
        metallicFactor=0,
        roughnessFactor=1,
        metallicRoughnessTexture=packed,
    )
    textured = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    textured.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    return textured


def v100(root):
    spec = json.loads(CONFIG.read_text())
    destination = root / spec["directory"]
    destination.mkdir(parents=True, exist_ok=True)
    reference = [root / path for path in spec["finger_sources"]]
    parts = [trimesh.load(path, force="mesh", process=False) for path in reference]
    white = parts[-1]
    if not np.all(np.asarray(white.visual.material.baseColorFactor)[:3] >= 240):
        raise ValueError("The last V100 finger source must be the white tip face")
    finger = {
        "white": white,
        "all": trimesh.util.concatenate(
            [trimesh.Trimesh(p.vertices, p.faces, process=False) for p in parts]
        ),
    }
    geometry = finger_geometry(root, spec["finger_sources"])
    # Every recorded V100 finger must be the one the pad was fitted to.
    fits, checked = set(), 0
    for task in sorted(root.glob("tasks/r*/real-replay-v1/robot")):
        for side in ("left", "right"):
            for link in ("link7", "link8"):
                paths = sorted(task.glob(f"{side}-{link}-material-*.glb"))
                relative = [path.relative_to(root) for path in paths]
                if finger_geometry(root, relative) != geometry:
                    raise ValueError(
                        f"{task}/{side}-{link} differs from the pad source"
                    )
                fits.update(digest(path) for path in paths)
                checked += 1
    profile = inner_profile(finger, spec["cover_from_tip_m"], spec["station_step_m"])
    thickness = spec["thickness_m"]
    body = sheet(profile, thickness, spec["embed_m"], spec["columns"])
    texture = spec["texture"]
    tile = texture["tile_cells"] * texture["cell_m"]
    images = diamond_textures(texture)
    for name, image in zip(("basecolor", "normal", "roughness"), images):
        image.save(destination / f"{name}.png")
    sheet_mesh(body, images, tile).export(destination / "pad.glb")
    relative = f"{spec['directory']}/pad.glb"
    visual = {"path": relative, "sha256": digest(destination / "pad.glb")}
    manifest = {
        "generator": "scripts/assets/prepare-piper-foam-pads.py",
        "config_sha256": digest(CONFIG),
        "source": "Inner face of the delivered V100 finger visual, from the white tip face to the base step; diamond foam appearance matched by eye to the R1-R9 wrist RGB",
        "license": "Repository-generated geometry and textures",
        "finger_sources": [
            {"path": path, "sha256": digest(root / path)}
            for path in spec["finger_sources"]
        ],
        "finger_geometry_sha256": geometry,
        "fits_part_sha256": sorted(fits),
        "fingers_checked": checked,
        "thickness_m": thickness,
        "cover_from_tip_m": spec["cover_from_tip_m"],
        "size_m": body.extents.tolist(),
        "covered_area_m2": float(np.trapezoid(2 * profile[:, 2], -profile[:, 0])),
        "links": {link: {"visual": visual} for link in ("link7", "link8")},
        "physical_model": "Visual only: no collision, mass or friction. The recorded V100 openings already measure the gap between the real sponges (closing on nothing reads about 0 m), and the delivered collision fingertip lies 0.42 mm proud of the visual face.",
        "appearance_model": "Black procedural diamond ridges with micropores over the whole inner finger face; basecolor, normal and roughness maps; texture relief is visual only.",
        "files": {
            name: {"sha256": digest(destination / name)}
            for name in ("pad.glb", "basecolor.png", "normal.png", "roughness.png")
        },
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"{destination}: {thickness * 1000:g} mm visual sheet, "
        f"{manifest['covered_area_m2'] * 1e6:.1f} mm2 per finger, {checked} fingers checked"
    )


def main():
    root = asset_root()
    if (root / "RELEASE").exists():
        raise SystemExit("Use assets dev and SIM_EXAM_ASSETS; releases are read-only")
    v100(root)


if __name__ == "__main__":
    main()
