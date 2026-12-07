"""Task-authored drawings shared by physical cards and reference observations."""

from scipy.spatial.transform import Rotation

from sim_exam.core.scene import add_body, primitive_asset
from sim_exam.core.station import TABLE_TOP_Z


def card(scene, name, recipe, size, xy, yaw=0, *, static=True, mass=0.018, **metadata):
    asset = primitive_asset(
        name,
        size,
        "#f4eee3",
        mass=mass,
        texture={"image": recipe},
        uv_axes=[0, 1],
        uv_scale=[1 / size[0], -1 / size[1]],
        uv_offset=[0.5, 0.5],
        **metadata,
    )
    return add_body(
        scene,
        name,
        asset,
        [*xy, TABLE_TOP_Z + size[2] / 2],
        quaternion=Rotation.from_euler("z", yaw).as_quat().tolist(),
        static=static,
        tags=["goal_card"],
    )


def view(recipe, identity="diagram"):
    return {
        "id": identity,
        "diagram": True,
        "image": recipe,
        "width": 512,
        "height": 512,
    }


def text(value, xy, size=28, color="#28231f", font="fonts/DejaVuSans.ttf"):
    return {
        "kind": "text",
        "text": str(value),
        "xy": list(xy),
        "size": size,
        "color": color,
        "font": font,
    }
