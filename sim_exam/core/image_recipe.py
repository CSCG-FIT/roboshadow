"""Deterministic CPU drawings stored as scene data, backed by published sources."""

import io

from PIL import Image, ImageDraw, ImageFont, ImageOps

from sim_exam.core.asset_files import referenced_asset_files
from sim_exam.core.scene import canonical_hash
from sim_exam.io import atomic_bytes
from sim_exam.paths import asset_path, image_recipe_cache


def reference_image(item, destination):
    """Draw authored geometry with the same CPU renderer as goal references."""
    from sim_exam.core.render import render_reference
    from sim_exam.core.scene import Scene

    view = {**item["view"], "width": item["size"][0], "height": item["size"][1]}
    scene = Scene("reference", 0, 0, "test", "Authored reference artwork", {})
    scene.assets = item["assets"]
    scene.goals = [
        {
            "targets": item["objects"],
            "views": [view],
            # The nested render cache must change if a source mesh or texture
            # changes at the same relative path, just like the recipe cache.
            "source_files": referenced_asset_files(item),
        }
    ]
    path = render_reference(scene, 0, 0, destination)
    with Image.open(path) as rendered:
        return rendered.convert("RGB")


def recipe_image(recipe):
    """Rasterize text, images and geometry without writing to the asset release."""
    key = canonical_hash({"recipe": recipe, "sources": referenced_asset_files(recipe)})
    path = image_recipe_cache(key)
    if path.is_file():
        with Image.open(path) as cached:
            return cached.convert("RGB")
    width, height = recipe["size"]
    if not (0 < width <= 4096 and 0 < height <= 4096):
        raise ValueError("Drawing dimensions must be within 1..4096 pixels")
    canvas = Image.new("RGB", (width, height), recipe.get("background", "#f4eee3"))
    draw = ImageDraw.Draw(canvas)
    for item in recipe["layers"]:
        kind = item["kind"]
        color = item.get("color", "#28231f")
        if kind == "text":
            font = ImageFont.truetype(str(asset_path(item["font"])), item["size"])
            draw.text(
                tuple(item["xy"]),
                item["text"],
                fill=color,
                font=font,
                anchor=item.get("anchor", "mm"),
            )
        elif kind == "image":
            with Image.open(asset_path(item["image"])) as source:
                source = source.convert("RGBA")
                source = ImageOps.contain(
                    source, tuple(item["size"]), Image.Resampling.LANCZOS
                )
                xy = list(item["xy"])
                if item.get("align") == "center":
                    xy[0] += (item["size"][0] - source.width) // 2
                    xy[1] += (item["size"][1] - source.height) // 2
                canvas.paste(source, tuple(xy), source)
        elif kind == "reference":
            source = reference_image(item, path.parent)
            canvas.paste(source, tuple(item["xy"]))
        elif kind == "line":
            draw.line(
                [tuple(p) for p in item["points"]],
                fill=color,
                width=item.get("width", 2),
                joint="curve",
            )
        elif kind == "polygon":
            draw.polygon(
                [tuple(p) for p in item["points"]],
                fill=item.get("fill", color),
                outline=item.get("outline"),
                width=item.get("width", 1),
            )
        elif kind in {"rectangle", "ellipse"}:
            getattr(draw, kind)(
                tuple(item["box"]),
                fill=item.get("fill"),
                outline=item.get("outline", color),
                width=item.get("width", 2),
            )
        else:
            raise ValueError(f"Unknown drawing layer: {kind}")
    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG")
    atomic_bytes(path, buffer.getvalue())
    return canvas
