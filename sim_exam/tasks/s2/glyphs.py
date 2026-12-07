"""Printed copybook contours from the same licensed glyphs as the stroke medians."""

import json
import re
from functools import lru_cache

import numpy as np

from sim_exam.paths import asset_path


def _curve(points, tolerance=0.5):
    """Flatten a quadratic/cubic Bézier to half a source-font unit."""
    direction = points[-1] - points[0]
    length = np.linalg.norm(direction)
    if length:
        relative = points[1:-1] - points[0]
        distance = (
            np.max(
                np.abs(direction[0] * relative[:, 1] - direction[1] * relative[:, 0])
            )
            / length
        )
    else:
        distance = np.max(np.linalg.norm(points - points[0], axis=1))
    if distance <= tolerance:
        return [points[-1]]
    rows = [points]
    while len(rows[-1]) > 1:
        rows.append((rows[-1][:-1] + rows[-1][1:]) / 2)
    return _curve(np.array([row[0] for row in rows]), tolerance) + _curve(
        np.array([row[-1] for row in reversed(rows)]), tolerance
    )


def _outline(path):
    tokens = re.findall(r"[MLQCZ]|-?(?:\d*\.\d+|\d+)", path)
    points, index, command = [], 0, None
    while index < len(tokens):
        if tokens[index].isalpha():
            command = tokens[index]
            index += 1
        if command == "Z":
            if index != len(tokens):
                raise ValueError("A handwriting stroke must have one closed contour")
            return np.array(points)
        count = {"M": 1, "L": 1, "Q": 2, "C": 3}[command]
        control = np.array(tokens[index : index + 2 * count], dtype=float).reshape(
            -1, 2
        )
        index += 2 * count
        if command in {"M", "L"}:
            points.append(control[0])
            command = "L"
        else:
            points.extend(_curve(np.vstack([points[-1], control])))
    raise ValueError("A handwriting stroke must end with Z")


@lru_cache(maxsize=128)
def _load_contours(path, size, modified):
    from pathlib import Path

    return [
        _outline(stroke) for stroke in json.loads(Path(path).read_text())["strokes"]
    ]


def stroke_contours(character):
    """World XY outlines, preserving the median's scale, origin and orientation."""
    path = asset_path(character["source"])
    status = path.stat()
    source = _load_contours(str(path), status.st_size, status.st_mtime_ns)
    center, scale = np.asarray(character["center"]), character["side_m"] * 0.8 / 1024
    return [
        center + np.column_stack((contour[:, 1] - 450, 512 - contour[:, 0])) * scale
        for contour in source[: len(character["strokes"])]
    ]


def paper_recipe(characters, size, tracing, stroke_color):
    """One flat, printed surface for reference cards and ordinary observations."""
    pixels_per_m = 8000
    dimensions = np.rint(np.asarray(size[:2]) * pixels_per_m).astype(int)
    origin = np.array([0.3, 0.0]) - np.asarray(size[:2]) / 2

    def pixels(points):
        result = (np.asarray(points) - origin) * pixels_per_m
        result[..., 1] = dimensions[1] - result[..., 1]
        return np.round(result, 3).tolist()

    layers = []
    for character in characters:
        center = np.asarray(character["center"])
        half = character["side_m"] / 2
        low, high = center - half, center + half
        for a, b in (
            ([low[0], low[1]], [high[0], low[1]]),
            ([low[0], high[1]], [high[0], high[1]]),
            ([low[0], low[1]], [low[0], high[1]]),
            ([high[0], low[1]], [high[0], high[1]]),
            ([low[0], center[1]], [high[0], center[1]]),
            ([center[0], low[1]], [center[0], high[1]]),
            (low, high),
            ([low[0], high[1]], [high[0], low[1]]),
        ):
            layers.append(
                {
                    "kind": "line",
                    "points": pixels([a, b]),
                    "color": "#c3978a",
                    "width": 4,
                }
            )
        if tracing:
            contours = stroke_contours(character)
            colors = character.get("stroke_colors", [stroke_color] * len(contours))
            layers.extend(
                {"kind": "polygon", "points": pixels(contour), "fill": color}
                for contour, color in zip(contours, colors)
            )
    return {
        "size": dimensions.tolist(),
        "background": "#efe8d4",
        "layers": layers,
        "source_files": sorted({char["source"] for char in characters})
        if tracing
        else [],
        "kind": "authored_copybook_contours",
        "physics_executed": False,
    }


def stroke_order_recipe(characters, size_m, labels, pixels_per_m=4000):
    """A printed stroke-order sheet: one row per character, one frame per stroke.

    The image is authored in the robot's reading frame: image right is the
    robot's right (-Y) and image up is the far side (+X), so the card body
    lies at yaw -90 deg. Frame k of a row shows that character after k
    strokes, earlier strokes grey and stroke k blue, with k printed under it.
    The contours are the same licensed outlines as the paper tracing.
    """
    width, height = (int(round(side * pixels_per_m)) for side in size_m[:2])
    margin, gap, title, label, number = 30, 20, 90, 45, 55
    columns = max(len(character["strokes"]) for character in characters)
    row = (height - title - margin) / len(characters)
    frame = min(
        (width - 2 * margin - (columns - 1) * gap) / columns,
        row - label - number - gap,
    )
    bold = "fonts/DejaVuSans-Bold.ttf"
    layers = [
        {
            "kind": "text",
            "text": "STROKE ORDER",
            "xy": [width / 2, title / 2],
            "size": 44,
            "color": "#28231f",
            "font": bold,
        }
    ]
    for index, (character, text) in enumerate(zip(characters, labels)):
        top = title + index * row
        layers.append(
            {
                "kind": "text",
                "text": text,
                "xy": [margin, top + label / 2],
                "size": 32,
                "color": "#28231f",
                "font": bold,
                "anchor": "lm",
            }
        )
        contours = stroke_contours(character)
        center = np.asarray(character["center"])
        scale = frame / character["side_m"]
        for step in range(1, len(contours) + 1):
            x0, y0 = margin + (step - 1) * (frame + gap), top + label
            x1, y1 = x0 + frame, y0 + frame
            mx, my = x0 + frame / 2, y0 + frame / 2
            for a, b in (
                ([x0, my], [x1, my]),
                ([mx, y0], [mx, y1]),
                ([x0, y0], [x1, y1]),
                ([x0, y1], [x1, y0]),
            ):
                layers.append(
                    {"kind": "line", "points": [a, b], "color": "#dcc3b8", "width": 2}
                )
            layers.append(
                {
                    "kind": "rectangle",
                    "box": [x0, y0, x1, y1],
                    "outline": "#c3978a",
                    "width": 4,
                }
            )
            for stroke, contour in enumerate(contours[:step]):
                # World +X (far) is image up and world +Y (left) image left.
                offset = contour - center
                points = np.column_stack(
                    (mx - offset[:, 1] * scale, my - offset[:, 0] * scale)
                )
                layers.append(
                    {
                        "kind": "polygon",
                        "points": np.round(points, 3).tolist(),
                        "fill": "#263d70" if stroke == step - 1 else "#aaa299",
                    }
                )
            layers.append(
                {
                    "kind": "text",
                    "text": str(step),
                    "xy": [mx, y1 + number / 2],
                    "size": 40,
                    "color": "#263d70",
                    "font": bold,
                }
            )
    return {
        "size": [width, height],
        "background": "#efe8d4",
        "layers": layers,
        "source_files": sorted({char["source"] for char in characters}),
        "kind": "authored_stroke_order_card",
        "physics_executed": False,
    }
