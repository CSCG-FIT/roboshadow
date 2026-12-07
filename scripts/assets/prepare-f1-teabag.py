"""Procedural filter-paper tea-bag and printed-tag appearance for F1.

Outputs (deterministic, seed 7) under tasks/f1/teabag-v2/:
bag-basecolor.png / bag-normal.png for the embedded bag surface from
``sim_exam/tasks/t2/teabag_visual.py`` (left half front, right half back),
and tag.glb, a 34 x 3 x 18 mm printed card whose size equals the physical tag.
Appearance only; no physical parameter is read or changed.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_path, asset_root  # noqa: E402

ASSETS = asset_root()
DEST = ASSETS / "tasks/f1/teabag-v2"
BAG_MM = (24.0, 32.0)
SEAM_MM = 3.5
TAG_M = (0.034, 0.003, 0.018)
FONT = str(asset_path("fonts/DejaVuSans-Bold.ttf"))
FONT_REGULAR = str(asset_path("fonts/DejaVuSans.ttf"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fibers(rng, width, height, count, length, tone):
    """Random short paper fibres as a greyscale height/tint field."""
    image = Image.new("L", (width, height), 128)
    draw = ImageDraw.Draw(image)
    for _ in range(count):
        x, y = rng.uniform(0, width), rng.uniform(0, height)
        angle = rng.uniform(0, np.pi)
        size = rng.uniform(0.4, 1.0) * length
        dx, dy = np.cos(angle) * size / 2, np.sin(angle) * size / 2
        value = int(128 + rng.choice([-1, 1]) * rng.uniform(10, tone))
        draw.line([(x - dx, y - dy), (x + dx, y + dy)], fill=value, width=1)
    return np.asarray(image.filter(ImageFilter.GaussianBlur(0.6)), float) / 255 - 0.5


def leaves(rng, width, height, count):
    """Crushed green-tea leaves (RGBA) seen through the paper."""
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    palette = [(70, 76, 34), (92, 94, 44), (58, 62, 28), (108, 98, 50), (80, 66, 34)]
    for _ in range(count):
        x, y = rng.uniform(0, width), rng.uniform(0, height)
        r = rng.uniform(3, 9)
        points = [
            (
                x + r * rng.uniform(0.5, 1.2) * np.cos(a),
                y + r * rng.uniform(0.3, 0.9) * np.sin(a),
            )
            for a in np.sort(rng.uniform(0, 2 * np.pi, 7))
        ]
        color = palette[rng.integers(len(palette))]
        draw.polygon(points, fill=(*color, int(rng.uniform(150, 235))))
    return layer.filter(ImageFilter.GaussianBlur(1.6))


def bag_textures(rng, size=1024):
    """Each half (front/back) is size x size; u spans 24 mm, v spans 32 mm."""
    half = size
    mm_u, mm_v = half / BAG_MM[0], size / BAG_MM[1]
    paper = np.array([236, 229, 211], float)
    halves, heights = [], []
    for side in range(2):
        fiber = fibers(rng, half, size, 26000, 22, 34)
        v_mm = (np.arange(size)[:, None] + 0.5) / mm_v
        u_mm = (np.arange(half)[None, :] + 0.5) / mm_u
        # Image rows run top-down; v=0 (bag bottom) is the last row.
        z_mm = BAG_MM[1] - v_mm
        seam = (z_mm < SEAM_MM) | (z_mm > BAG_MM[1] - SEAM_MM)
        crimp = 0.5 + 0.5 * np.cos(2 * np.pi * u_mm / 1.1)
        pillow = np.clip(
            np.minimum(z_mm - SEAM_MM, BAG_MM[1] - SEAM_MM - z_mm) / 2.5, 0, 1
        ) * np.clip(np.minimum(u_mm, BAG_MM[0] - u_mm) / 2.0, 0, 1)
        rgb = paper * (1 + 0.16 * fiber[..., None])
        rgb = np.where(seam[..., None], rgb * (0.96 + 0.05 * crimp[..., None]), rgb)
        base = Image.fromarray(np.uint8(np.clip(rgb, 0, 255)))
        tea = leaves(rng, half, size, 3200)
        tea_rgba = np.asarray(tea, float)
        # Paper diffuses the leaves: show them only inside the filled pillow,
        # over a faint olive tint from the tea dust behind the paper.
        dust = 0.22 * pillow[..., None]
        base_rgb = (
            np.asarray(base, float) * (1 - dust) + np.array([150, 146, 96]) * dust
        )
        alpha = tea_rgba[..., 3:] / 255 * (0.72 * pillow[..., None])
        mixed = base_rgb * (1 - alpha) + tea_rgba[..., :3] * alpha
        # Faint print-free watermark dots of the perforation line near seams.
        edge = (np.abs(z_mm - SEAM_MM) < 0.15) | (
            np.abs(z_mm - (BAG_MM[1] - SEAM_MM)) < 0.15
        )
        mixed = np.where(edge[..., None], mixed * 0.93, mixed)
        halves.append(np.clip(mixed, 0, 255))
        height = 0.6 * fiber + np.where(seam, 0.8 * crimp, 0) + 0.5 * alpha[..., 0]
        heights.append(height)
    color = np.concatenate(halves, axis=1)
    height = np.concatenate(heights, axis=1)
    gy, gx = np.gradient(height)
    normal = np.stack([-1.4 * gx, 1.4 * gy, np.ones_like(gx)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    return Image.fromarray(np.uint8(color)), Image.fromarray(
        np.uint8(np.clip((normal + 1) * 127.5, 0, 255))
    )


def tag_texture(width=1024):
    """Left half: front print; right half: back print; bottom strip: edges."""
    height = width // 2
    face_w = width // 2
    face_h = int(face_w * TAG_M[2] / TAG_M[0])
    image = Image.new("RGB", (width, height), (243, 238, 226))
    draw = ImageDraw.Draw(image)
    green, gold = (46, 96, 62), (176, 140, 72)
    big = ImageFont.truetype(FONT, 46)
    small = ImageFont.truetype(FONT_REGULAR, 22)
    for side in range(2):
        x0 = side * face_w
        draw.rectangle(
            [x0 + 10, 10, x0 + face_w - 11, face_h - 11], outline=green, width=6
        )
        draw.rectangle(
            [x0 + 22, 22, x0 + face_w - 23, face_h - 23], outline=gold, width=2
        )
        if side == 0:
            cx, cy = x0 + 70, face_h // 2
            # Two-leaf sprig: pointed leaves on a gold stem.
            draw.line([(cx, cy + 40), (cx, cy - 34)], fill=gold, width=4)
            for sign, base_y in [(-1, cy - 6), (1, cy + 14)]:
                angle = np.radians(35) * sign
                t = np.linspace(0, np.pi, 24)
                leaf = np.c_[
                    np.r_[t, t[::-1]] / np.pi * 42,
                    np.r_[np.sin(t), -np.sin(t[::-1])] * 12,
                ]
                rotated = (
                    leaf
                    @ np.array(
                        [
                            [np.cos(angle), -np.sin(angle)],
                            [np.sin(angle), np.cos(angle)],
                        ]
                    ).T
                )
                points = [(cx + sign * x, base_y + y) for x, y in rotated]
                draw.polygon(points, fill=green)
            draw.text((x0 + 118, cy - 44), "GREEN", font=big, fill=green)
            draw.text((x0 + 118, cy + 2), "TEA", font=big, fill=green)
        else:
            lines = ["Steep 2-3 min", "80 °C water", "Remove bag"]
            for i, line in enumerate(lines):
                draw.text((x0 + 44, 44 + i * 42), line, font=small, fill=green)
    # Edge strip: plain card stock.
    draw.rectangle([0, face_h, width, height], fill=(236, 230, 216))
    return image, face_h / height


def tag_mesh(face_fraction):
    """Box with per-face UVs: +Y front, -Y back, thin edges on the edge strip."""
    hx, hy, hz = (s / 2 for s in TAG_M)
    faces = []
    verts, uvs = [], []

    def quad(corners, uv):
        base = len(verts)
        verts.extend(corners)
        uvs.extend(uv)
        faces.extend([[base, base + 1, base + 2], [base, base + 2, base + 3]])

    top = 1.0
    bottom = 1.0 - face_fraction
    # Front (+Y), seen from +Y: +X is to the left.
    quad(
        [[hx, hy, -hz], [-hx, hy, -hz], [-hx, hy, hz], [hx, hy, hz]],
        [[0, bottom], [0.5, bottom], [0.5, top], [0, top]],
    )
    # Back (-Y), seen from -Y: +X is to the right.
    quad(
        [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]],
        [[0.5, bottom], [1, bottom], [1, top], [0.5, top]],
    )
    edge = [[0.1, 0.02], [0.9, 0.02], [0.9, 0.08], [0.1, 0.08]]
    quad([[hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz], [hx, -hy, hz]], edge)
    quad([[-hx, hy, -hz], [-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz]], edge)
    quad([[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]], edge)
    quad([[-hx, hy, -hz], [hx, hy, -hz], [hx, -hy, -hz], [-hx, -hy, -hz]], edge)
    mesh = trimesh.Trimesh(np.array(verts), np.array(faces), process=False)
    return mesh, np.array(uvs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if DEST.exists() and not args.overwrite:
        parser.error(f"{DEST} exists; pass --overwrite")
    DEST.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    color, normal = bag_textures(rng)
    color.save(DEST / "bag-basecolor.png")
    normal.save(DEST / "bag-normal.png")
    tag_image, face_fraction = tag_texture()
    tag_image.save(DEST / "tag-basecolor.png")
    mesh, uv = tag_mesh(face_fraction)
    mesh.visual = trimesh.visual.texture.TextureVisuals(
        uv=uv,
        material=trimesh.visual.material.PBRMaterial(
            name="printed laminated card",
            baseColorTexture=tag_image,
            roughnessFactor=0.55,
            metallicFactor=0.0,
        ),
    )
    (DEST / "tag.glb").write_bytes(mesh.export(file_type="glb"))
    files = ["bag-basecolor.png", "bag-normal.png", "tag-basecolor.png", "tag.glb"]
    manifest = {
        "schema": "robobench.f1-teabag-appearance.v2",
        "script": "scripts/assets/prepare-f1-teabag.py",
        "seed": 7,
        "bag": {
            "geometry": "sim_exam/tasks/t2/teabag_visual.py (embedded in FEM rest cells)",
            "texture_layout": "u in [0, 0.5] front sheet, [0.5, 1] back sheet; v=0 bag bottom",
            "size_mm": [24, 8, 32],
            "seam_mm": SEAM_MM,
            "material": {"roughness": 0.92, "metallic": 0.0},
            "string_rgb": [236, 230, 214],
            "staple": {"rgb": [168, 172, 178], "roughness": 0.35, "metallic": 1.0},
        },
        "tag": {"size_m": list(TAG_M), "print": "GREEN TEA front, steeping note back"},
        "files": {name: {"sha256": digest(DEST / name)} for name in files},
        "license": "Procedurally generated for RoboBench; no third-party content.",
    }
    previous = DEST / "manifest.json"
    if previous.exists():
        # Keep the stand written by prepare-f1-holder.py.
        old = json.loads(previous.read_text())
        if "holder" in old:
            manifest["holder"] = old["holder"]
            manifest["files"].update(
                {k: v for k, v in old["files"].items() if k.startswith("holder")}
            )
    previous.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["files"], indent=1))


if __name__ == "__main__":
    main()
