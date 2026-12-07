"""Two physical laboratory supports, one under each vessel."""

from sim_exam.core.scene import primitive_asset

THICKNESS = 0.002
FOLDER = "tasks/c2/lab-pad-v1"


def lab_pad(diameter=0.11):
    asset = primitive_asset(
        f"c2-lab-pad-v1-{diameter:g}",
        [diameter, diameter, THICKNESS],
        "#394c52",
        shape="cylinder",
    )
    asset.update(
        friction=0.65,
        preserve_material=True,
        visual=[
            {
                "shape": "mesh",
                "path": f"{FOLDER}/visual.glb",
                "preserve_material": True,
                "scale": [diameter / 0.11, diameter / 0.11, 1],
            }
        ],
    )
    return asset
