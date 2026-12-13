"""Pictorial order card lying on the table, upright in the top camera image."""

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.scene import add_body, primitive_asset
from sim_exam.core.station import TABLE_TOP_Z

MENU_SIZE = (0.30, 0.22, 0.0008)


def menu_items(goal):
    return (
        [
            {"sku": sku, "quantity": count, "status": "pick"}
            for sku, count in goal["shopping_list"].items()
        ]
        + [
            {"sku": sku, "quantity": 0, "status": "out_of_stock"}
            for sku in goal["out_of_stock"]
        ]
        + [
            {"sku": sku, "quantity": 0, "status": "excluded"}
            for sku in goal["excluded"]
        ]
    )


def menu_image(items):
    """Large product portraits with explicit, readable quantity/status labels."""
    from sim_exam.tasks.common.drawings import text

    font = "fonts/DejaVuSans-Bold.ttf"
    layers = []

    def label(value, xy, size, color="#26362e", anchor="mm"):
        result = text(value, xy, size, color, font)
        result["anchor"] = anchor
        return result

    picks = [item for item in items if item["status"] == "pick"]
    for index, item in enumerate(picks):
        x, width = 16 + index * 594, 580
        layers += [
            {
                "kind": "rectangle",
                "box": [x, 16, x + width, 914],
                "fill": "#ffffff",
                "outline": "#ddd6c9",
                "width": 2,
            },
            label(item["sku"].upper(), [x + width / 2, 58], 48),
            {
                "kind": "rectangle",
                "box": [x + 16, 100, x + width - 16, 188],
                "fill": "#215b43",
                "outline": "#215b43",
            },
            label(f"PICK {item['quantity']}", [x + width / 2, 142], 68, "#ffffff"),
            {
                "kind": "image",
                "image": f"tasks/d2/icons/{item['sku'].replace(' ', '-')}.png",
                "xy": [x + 16, 208],
                "size": [548, 688],
                "align": "center",
            },
        ]
    for index, item in enumerate(i for i in items if i["status"] != "pick"):
        x, y, width = 16 + index * 894, 934, 874
        missing = item["status"] == "out_of_stock"
        color = "#805519" if missing else "#982f35"
        layers += [
            {
                "kind": "rectangle",
                "box": [x, y, x + width, 1304],
                "fill": "#fff4dd" if missing else "#fae9e7",
                "outline": "#ddd6c9",
                "width": 2,
            },
            {
                "kind": "image",
                "image": f"tasks/d2/icons/{item['sku'].replace(' ', '-')}.png",
                "xy": [x + 12, y + 12],
                "size": [282, 344],
                "align": "center",
            },
            label(item["sku"].upper(), [x + 330, y + 75], 48, anchor="lm"),
            label(
                "OUT OF STOCK" if missing else "DO NOT PICK",
                [x + 330, y + 183],
                57,
                color,
                "lm",
            ),
            label(
                "SKIP THIS ITEM" if missing else "LEAVE ON SHELF",
                [x + 330, y + 273],
                43,
                color,
                "lm",
            ),
        ]
    return {"size": [1800, 1320], "background": "#f4efe4", "layers": layers}


def add_menu(scene, xy):
    camera = next(c for c in scene.cameras if c["id"] == "top")
    camera_pose = np.asarray(camera["camera_to_world"])
    width, height, thickness = MENU_SIZE
    position = np.array([*xy, TABLE_TOP_Z + thickness / 2])
    normal = np.array([0.0, 0.0, 1.0])
    right = camera_pose[:3, 0].copy()
    right[2] = 0
    right /= np.linalg.norm(right)
    rotation = np.column_stack((right, np.cross(normal, right), normal))
    asset = primitive_asset(
        "paper_list",
        MENU_SIZE,
        "#fffaf0",
        mass=0.018,
        texture={"image": menu_image(menu_items(scene.goal))},
        uv_axes=[0, 1],
        uv_scale=[1 / width, -1 / height],
        uv_offset=[0.5, 0.5],
        menu_items=menu_items(scene.goal),
        menu_format="product_portraits_with_english_actions",
        friction=0.8,
        contact_dimension=6,
    )
    add_body(
        scene,
        "paper_list",
        asset,
        position.tolist(),
        quaternion=Rotation.from_matrix(rotation).as_quat().tolist(),
        tags=["paper_list"],
    )
