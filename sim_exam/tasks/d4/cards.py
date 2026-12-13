"""Large photographs and English quantities from the selected episode order."""

from collections import Counter

from sim_exam.tasks import config
from sim_exam.tasks.common.drawings import text

NAMES = config.load(__file__)["layout"]["food_names_en"]


def label(value, xy, size, color="#253b30"):
    return text(value, xy, size, color, font="fonts/DejaVuSans-Bold.ttf")


def order_image(classes, *, replacement=False):
    items = list(Counter(classes).items())
    layers = []
    width, height, margin, gap = 1680, 1200, 18, 12
    column = (width - 2 * margin - gap * (len(items) - 1)) // len(items)
    for index, (food, count) in enumerate(items):
        x = margin + index * (column + gap)
        center = x + column / 2
        layers += [
            label(NAMES[food], [center, 68], 76 if len(items) == 1 else 49),
            {
                "kind": "rectangle",
                "box": [x + 14, 112, x + column - 14, 226],
                "fill": "#215b43",
                "outline": "#215b43",
            },
            label(f"PICK {count}", [center, 170], 80, "#ffffff"),
            {
                "kind": "image",
                "image": f"tasks/e3/icons/{food}{'-close' if len(items) > 1 else ''}.png",
                "xy": [x, 246],
                "size": [column, 860 if replacement else 880],
                "align": "center",
            },
        ]
    layers.append(
        label(
            "THEN RETURN THE WAITING BOWL" if replacement else "KEEP FOOD IN THE BOWL",
            [width / 2, 1160],
            43,
        )
    )
    return {"size": [width, height], "background": "#f4eee3", "layers": layers}
