"""Bake the physical A3 board and piece faces for seeded, upright chess diagrams."""

import argparse
import copy
import hashlib
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sim_exam.core.assets import visual_mesh  # noqa: E402
from sim_exam.core.render import save_png  # noqa: E402
from sim_exam.core.scene import Scene, add_body, primitive_asset  # noqa: E402
from sim_exam.core.vulkan import (  # noqa: E402
    Z_TO_Y,
    OfflineSceneRenderer,
    studio_project,
)
from sim_exam.io import atomic_json  # noqa: E402
from sim_exam.paths import asset_root  # noqa: E402
from sim_exam.tasks import level_config  # noqa: E402
from sim_exam.tasks.s1.visuals import apply_visual  # noqa: E402

DIRECTORY = "tasks/a3/diagram"


def lighting():
    project = studio_project()
    for light, strength, radius in zip(
        project["lights"]["assets"], [5.0, 0.65, 0.0], [0.16, 0.35, 0.30]
    ):
        light.update(intensity=strength, radius=radius)
    for instance, position in zip(
        project["lights"]["instances"],
        [[-0.25, -0.55, 0.85], [0.65, 0.45, 1.1], [0.65, -0.50, 0.45]],
    ):
        instance["translation"] = (Z_TO_Y[:3, :3] @ position).tolist()
    project["renderer"].update(rtxMaxBounces=8, rtxSecondaryRayOffset=0.00002)
    project["tonemapping"]["exposure"] = 1.15
    return project


def bake(asset, *, extent, resolution, rotation, output, icon=False):
    scene = Scene("S1", 1, 0, "test", "Authored chess artwork", {})
    add_body(
        scene,
        "item",
        copy.deepcopy(asset),
        [0, 0, 0],
        quaternion=rotation.as_quat().tolist(),
        static=True,
    )
    mesh = visual_mesh(asset)
    floor = float(mesh.bounds[0, 2])
    add_body(
        scene,
        "paper",
        primitive_asset("paper", [5, 5, 0.01], "#f4eee3"),
        [0, 0, floor - 0.005],
        static=True,
    )
    scene.metadata["offline_project"] = lighting()
    top = float(mesh.bounds[1, 2])
    distance = 5.0
    camera = {
        "eye": [0, 0, top + distance],
        "center": [0, 0, top],
        "up": [-1, 0, 0],
        "fov": float(np.rad2deg(2 * np.arctan(extent / (2 * distance)))),
    }
    poses = {b["id"]: [*b["position"], *b["quaternion"]] for b in scene.bodies}
    with OfflineSceneRenderer(
        scene, tuple(poses), output, width=resolution, height=resolution
    ) as renderer:
        for _ in range(4):
            rgba = renderer.capture(poses, **camera, spp=256)
        image = Image.fromarray(np.asarray(rgba)[:, :, :3])
        stats = renderer.renderer.render_stats()
    if icon:
        vertices = rotation.apply(mesh.vertices)
        # Camera right = +Y and up = -X. Clip to the true projected disk rim,
        # retaining antialiasing without a rectangle of paper over the wood.
        depth = camera["eye"][2] - vertices[:, 2]
        normalized = np.column_stack([vertices[:, 1], vertices[:, 0]]) / depth[:, None]
        pixels = (
            (normalized / np.tan(np.deg2rad(camera["fov"]) / 2) + 1) * resolution / 2
        )
        low, high = pixels.min(axis=0), pixels.max(axis=0)
        alpha = Image.new("L", (resolution * 4, resolution * 4), 0)
        ImageDraw.Draw(alpha).ellipse(
            tuple(np.rint(np.r_[low, high] * 4).astype(int)), fill=255
        )
        image = image.convert("RGBA")
        image.putalpha(alpha.resize((resolution, resolution), Image.Resampling.LANCZOS))
        image = image.resize((512, 512), Image.Resampling.LANCZOS)
    return image, camera, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New authored-artwork review directory",
    )
    args = parser.parse_args()
    root = asset_root()
    if (root / "RELEASE").exists():
        raise ValueError("Use assets dev; published releases are read-only")
    args.output.mkdir(parents=True, exist_ok=False)
    destination = root / DIRECTORY
    destination.mkdir(parents=True, exist_ok=True)
    params = level_config("S1", 1)["params"]
    size, extent, resolution = params["board_size_m"], 0.56, 2048
    board = primitive_asset(
        "chess_board", [size, size, params["board_thickness_m"]], "#d1b784"
    )
    apply_visual(board, "board-full")
    image, camera, stats = bake(
        board,
        extent=extent,
        resolution=resolution,
        rotation=Rotation.identity(),
        output=args.output / "board",
    )
    save_png(image, destination / "board.png")
    save_png(image, args.output / "board.png")
    files = {
        "board.png": hashlib.sha256(
            (destination / "board.png").read_bytes()
        ).hexdigest()
    }
    sources = {"board-full": board["visual"][0]["mesh_sha256"]}
    for side in ("red", "black"):
        for kind in ("rook", "cannon", "horse", "pawn", "king", "advisor", "elephant"):
            name = f"{side}-{kind}"
            piece = primitive_asset(
                name,
                [params["diameter_m"]] * 2 + [params["height_m"]],
                "#bca074",
                shape="cylinder",
            )
            apply_visual(piece, name)
            # Red and black lettering face opposite players in the source set.
            # These yaw-equivalent placements make both readable in a diagram.
            rotation = Rotation.from_euler(
                "z", 180 if side == "red" else 0, degrees=True
            )
            icon, _, _ = bake(
                piece,
                extent=params["diameter_m"] * 1.1,
                resolution=768,
                rotation=rotation,
                output=args.output / name,
                icon=True,
            )
            path = destination / f"{name}.png"
            save_png(icon, path)
            files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            sources[name] = piece["visual"][0]["mesh_sha256"]
            print(name, flush=True)
    scale = resolution / extent
    manifest = {
        "kind": "authored_goal_reference_components",
        "physics_executed": False,
        "generator": "scripts/assets/render-a3-card.py",
        "recipe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source": "tasks/a3/chinese_chess/manifest.json",
        "license": "CC BY 4.0",
        "author": "chung_the_artist",
        "source_meshes": sources,
        "board_size_m": size,
        "size_px": resolution,
        "extent_m": extent,
        "piece_image_size_px": int(round(params["diameter_m"] * 1.1 * scale)),
        "grid_x_px": [
            resolution / 2 + y * scale for y in params["board_file_positions_m"]
        ],
        "grid_y_px": [
            resolution / 2 + (x - params["board_center_x"]) * scale
            for x in params["board_rank_positions_m"]
        ],
        "orientation": "Black home rank at top; red home rank at bottom; piece lettering upright for the reader.",
        "camera": camera,
        "lighting": lighting(),
        "render_stats": stats,
        "files": files,
    }
    atomic_json(destination / "manifest.json", manifest)
    atomic_json(args.output / "manifest.json", manifest)
    print(destination, flush=True)


if __name__ == "__main__":
    main()
