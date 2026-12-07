"""Build A1's physical workpiece cards and printed base mats.

Every level and split gets the cards and mats of every combination of its
shape groups and colour schemes (task.yaml ``shapes``, ``color_schemes``),
from the first seed that draws it. Files already in the asset tree are kept,
so earlier cards stay byte-identical.
"""

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from PIL import Image, ImageDraw, ImageFont

from sim_exam.core.render import save_png
from sim_exam.core.scene import canonical_hash
from sim_exam.core.vulkan import EXPORTER_VERSION
from sim_exam.paths import asset_path, asset_root, cache_root  # noqa: E402
from sim_exam.tasks import generate_scene

ASSETS = asset_root()


def a1_card(scene, variant, cache):
    """Bake satin PBR, cast shadows and contact shadows into the printed card."""
    from sim_exam.tasks.p1 import fitted_view

    script = Path(__file__).with_name("render-a1-card.py")
    targets = scene.goals[variant]["targets"]
    key = canonical_hash(
        {
            "targets": targets,
            "view": fitted_view(scene, targets),
            "assets": {t["asset_id"]: scene.assets[t["asset_id"]] for t in targets},
            "files": {
                p: h
                for p, h in scene.asset_files.items()
                if p.startswith(("tasks/a1/bricks/", "common/wood-pbr/"))
            },
            "renderer_recipe": hashlib.sha256(script.read_bytes()).hexdigest(),
            "mesh_exporter": EXPORTER_VERSION,
        }
    )
    cache.mkdir(parents=True, exist_ok=True)
    cached = cache / f"{key}.json"
    if cached.exists():
        folder = Path(json.loads(cached.read_text())["folder"])
    else:
        folder = Path(
            tempfile.mkdtemp(
                prefix=f"A1-L{scene.level}-{scene.split}-{variant}-", dir=cache
            )
        )
        source = folder / "scene.json"
        source.write_text(json.dumps(scene.to_dict(), ensure_ascii=False))
        rendered = folder / "render"
        with (folder / "renderer.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    str(script),
                    str(source),
                    "--variant",
                    str(variant),
                    "--output",
                    str(rendered),
                ],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        folder = rendered
        cached.write_text(json.dumps({"folder": str(folder.resolve())}) + "\n")
    card = Image.open(folder / "reference.png").convert("RGB")
    draw = ImageDraw.Draw(card)
    draw.rounded_rectangle((16, 16, 1583, 1183), radius=24, outline="#566158", width=4)
    font = ImageFont.truetype(str(asset_path("fonts/DejaVuSans.ttf")), 34)
    label = f"L{scene.level} · {variant + 1} · {scene.goals[variant]['id'].upper()}"
    draw.text((52, 42), label, font=font, fill="#566158")
    return card


def save_scene_cards(scene):
    if (ASSETS / "RELEASE").exists():
        raise ValueError("Use assets dev and SIM_EXAM_ASSETS; releases are read-only")
    scene = copy.deepcopy(scene)
    if scene.task != "P1":
        raise ValueError("Only A1 uses pre-rendered workpiece cards")
    dest = ASSETS / "cards"
    dest.mkdir(parents=True, exist_ok=True)
    cache = cache_root() / "card-references"
    for variant, goal in enumerate(scene.goals):
        path = ASSETS / goal["card_image"]
        if not path.parent.resolve().is_relative_to(dest.resolve()):
            raise ValueError("Task cards must be inside cards")
        if not path.exists():
            save_png(a1_card(scene, variant, cache), path)
            print(path, flush=True)
        # Printed base mat: the bottom layer's footprint for this goal.
        from sim_exam.tasks.p1.mat import mat_image, mat_path

        mat = ASSETS / mat_path(scene, variant)
        if not mat.parent.resolve().is_relative_to(dest.resolve()):
            raise ValueError("Base mats must be inside cards")
        if not mat.exists():
            save_png(mat_image(scene, goal), mat)
            print(mat, flush=True)


def combination_seeds(level):
    """First seed of every combination of shape groups and colour scheme."""
    from sim_exam.tasks.p1 import draw_colors, draw_shapes
    from sim_exam.tasks.p1.templates import templates

    authored = templates(level)
    wanted = {
        (tuple(kinds), scheme)
        for kinds in product(*(options for _, _, options in authored.shapes))
        for scheme in range(len(authored.color_schemes))
    }
    seeds = {}
    for seed in range(100000):
        key = (
            tuple(draw_shapes(authored, seed, level)[0].values()),
            draw_colors(authored, seed, level),
        )
        seeds.setdefault(key, seed)
        if len(seeds) == len(wanted):
            return sorted(seeds.values())
    raise ValueError(f"A1 L{level}: no seed draws {sorted(wanted - set(seeds))}")


def main():
    for level in [1, 2, 3]:
        for seed in combination_seeds(level):
            for split in ["train", "test"]:
                save_scene_cards(
                    generate_scene("P1", level, seed, split=split, variant=0)
                )
    print(ASSETS / "cards")


if __name__ == "__main__":
    main()
