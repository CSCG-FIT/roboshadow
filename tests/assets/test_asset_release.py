"""The asset root holds every file current scenes reference, and nothing legacy;
scene assets keep the contact rules of docs/architecture.md."""

import json

import pytest

from sim_exam.paths import asset_path, asset_release, asset_root
from sim_exam.tasks import registry
from tests.scene_cache import generate_scene

PATH_KEYS = {
    "path",
    "image",
    "normal_map",
    "metallic_roughness",
    "urdf",
    "manifest",
    "card_image",
}


def asset_strings(value, found):
    if isinstance(value, dict):
        for key, item in value.items():
            if (
                key in PATH_KEYS
                and isinstance(item, str)
                and not item.startswith("http")
            ):
                found.add(item)
            asset_strings(item, found)
    elif isinstance(value, list):
        for item in value:
            asset_strings(item, found)
    return found


def scenes(task):
    """Seed 0 of every level, split and goal variant of ``task``."""
    for level in sorted(registry()[task].levels):
        for split in ("train", "test"):
            first = generate_scene(task, level, 0, split=split, variant=0)
            yield first
            for variant in range(1, len(first.goals)):
                yield generate_scene(task, level, 0, split=split, variant=variant)


def edge_holding_assets(scene):
    """Assets whose rolling friction would hold them tilted on an edge.

    A contact takes the larger rolling friction and condim of its two geoms,
    so once any geom has condim 6 an object's own value acts against the
    table, shelves and other objects (docs/architecture.md, "Rolling friction"). Only
    balls (``orientation_symmetries`` SO(3)), which have no edge, and P3's
    stud slabs (parts marked ``studs``), which stand in for the stud-in-tube
    interlock, keep more than the 0.1 mm default; grip resistance belongs to
    ``robot_contact.finger_rolling_friction``.
    """
    used = [scene.assets[body["asset_id"]] for body in scene.bodies]
    if not any(
        part.get("contact_dimension", asset.get("contact_dimension")) == 6
        for asset in used
        for part in [asset, *asset.get("collision", [])]
    ):
        return []
    return sorted(
        asset["id"]
        for asset in used
        if asset.get("orientation_symmetries") != "SO(3)"
        and any(
            part.get("rolling_friction", asset.get("rolling_friction", 0.0001)) > 0.0001
            and not part.get("studs")
            for part in asset.get("collision", [asset])
        )
    )


@pytest.mark.parametrize("task", sorted(registry()))
def test_every_referenced_asset_exists_and_no_legacy_paths(task):
    for scene in scenes(task):
        assert not edge_holding_assets(scene), (
            f"{task} L{scene.level}: rolling friction above 0.1 mm"
        )
        data = scene.to_dict()
        text = json.dumps(data, ensure_ascii=False)
        assert "public/models" not in text and '"/models/' not in text
        for relative in asset_strings(data, set()):
            assert asset_path(relative).is_file(), (
                f"{task} L{scene.level}: missing {relative}"
            )


def test_published_release_matches_its_manifest():
    if asset_release() is None:
        pytest.skip("asset root is a development tree, not a published release")
    from sim_exam.asset_store import verify

    assert verify(asset_root(), quick=True)
