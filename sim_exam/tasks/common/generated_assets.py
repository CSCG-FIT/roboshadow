"""Representative generated visuals; authored task collision geometry stays separate."""

import copy
import json
from functools import lru_cache

from sim_exam.paths import asset_root


@lru_cache(maxsize=16)
def generated_manifest(name):
    if name not in {
        "salmon_nigiri",
        "tuna_nigiri",
        "steamed_bun",
        "strawberry",
        "e3_ceramic_bowl",
        "e3_wooden_turntable",
    }:
        raise ValueError(f"Unknown generated representative asset: {name}")
    path = asset_root() / "common/generated" / name / "manifest.json"
    return json.loads(path.read_text())


def generated_visual(name, size, *, position=(0, 0, 0), quaternion=(0, 0, 0, 1)):
    """``size`` is the visual's overall extent in metres (X, Y, Z)."""
    if len(size) != 3 or min(size) <= 0:
        raise ValueError("Generated visual size must contain three positive metres")
    generated_manifest(name)
    path = f"common/generated/{name}/visual.glb"
    return {
        "shape": "mesh",
        "path": path,
        "scale": list(size),
        "position": list(position),
        "quaternion": list(quaternion),
        "preserve_material": True,
    }


def apply_generated_visual(
    asset, name, *, size=None, position=(0, 0, 0), quaternion=(0, 0, 0, 1)
):
    """Return an asset copy; never replace its physical geometry or mass properties."""
    result = copy.deepcopy(asset)
    result["visual"] = [
        generated_visual(
            name, size or asset["size"], position=position, quaternion=quaternion
        )
    ]
    result.pop("texture", None)
    result["preserve_material"] = True
    result["provenance"] = {
        "physics": asset.get("provenance"),
        "visual": copy.deepcopy(generated_manifest(name)),
    }
    result["visual_collision_alignment"] = (
        "Analytic task collision; generated detail and handles may differ. Prototype, not collision-qualified."
    )
    return result
