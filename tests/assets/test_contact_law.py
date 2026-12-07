"""Public material resolution matches native contacts, including solver mixing."""

from copy import deepcopy
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import pytest

from scripts.assets.contact_law import (
    clear_contact_law_cache,
    contact_law_cache_info,
    mixed_pair_law,
    point_pair_law,
)


def material(**overrides):
    result = dict(
        condim=4,
        friction=[0.4, 0.02, 0.001],
        solref=[0.004, 1.0],
        solimp=[0.9, 0.99, 0.001, 0.5, 2.0],
        priority=0,
        solmix=1.0,
        margin=0.0,
        gap=0.0,
    )
    result.update(overrides)
    return result


def native_contact(first, second, *, pair=None, height=0.09):
    root = ET.Element("mujoco")
    ET.SubElement(root, "option", gravity="0 0 0")
    world = ET.SubElement(root, "worldbody")

    def attributes(values):
        return {
            k: " ".join(map(str, value))
            if isinstance(value, (tuple, list))
            else str(value)
            for k, value in values.items()
            if k != "name"
        }

    ET.SubElement(
        world, "geom", name="first", type="plane", size="1 1 .1", **attributes(first)
    )
    body = ET.SubElement(world, "body", pos=f"0 0 {height}")
    ET.SubElement(body, "freejoint")
    ET.SubElement(
        body, "geom", name="second", type="sphere", size=".1", **attributes(second)
    )
    if pair is not None:
        contact = ET.SubElement(root, "contact")
        ET.SubElement(
            contact, "pair", geom1="first", geom2="second", **attributes(pair)
        )
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return data


CASES = [
    ({}, {}),
    ({"priority": 2}, {"priority": 0}),
    ({"priority": 0}, {"priority": 2}),
    ({"solref": [-1000, -20]}, {"solref": [0.01, 2]}),
    ({"solref": [-1000, -20]}, {"solref": [-2000, -10]}),
    ({"solmix": 3.0}, {"solmix": 1.0}),
    ({"solmix": 0.0}, {"solmix": 0.0}),
    ({"condim": 1}, {"condim": 1}),
    ({"condim": 6}, {"condim": 3}),
]


@pytest.mark.parametrize("first_changes,second_changes", CASES)
def test_point_pair_preserves_native_normal_sliding_and_solver_law(
    first_changes, second_changes
):
    first = material(**first_changes)
    second = material(
        **{
            **dict(
                condim=3,
                friction=[0.8, 0.006, 0.002],
                solref=[0.012, 0.7],
                solimp=[0.8, 0.95, 0.003, 0.3, 3.0],
            ),
            **second_changes,
        }
    )
    original = deepcopy((first, second))
    native_data = native_contact(first, second)
    native = native_data.contact[0]
    mixed = mixed_pair_law(first, second)
    result = point_pair_law(first, second)
    assert (first, second) == original
    assert set(result) == {
        "condim",
        "friction",
        "solref",
        "solreffriction",
        "solimp",
        "margin",
        "gap",
    }
    assert mixed["condim"] == native.dim
    np.testing.assert_array_equal(mixed["friction"], native.friction)
    assert result["condim"] == min(native.dim, 3)
    np.testing.assert_array_equal(result["friction"][:2], native.friction[:2])
    assert result["friction"][2:] == [0.0, 0.0, 0.0]
    for name in ("solref", "solreffriction", "solimp"):
        np.testing.assert_array_equal(result[name], getattr(native, name))
    assert result["margin"] == native.includemargin
    assert result["gap"] == 0
    explicit_data = native_contact(first, second, pair=result)
    explicit = explicit_data.contact[0]
    assert explicit.dim == result["condim"]
    for name in ("solref", "solreffriction", "solimp"):
        np.testing.assert_array_equal(getattr(explicit, name), getattr(native, name))
    np.testing.assert_array_equal(explicit.friction[:2], native.friction[:2])


def test_nonzero_margin_is_read_from_native_contact_and_preserves_separated_contact():
    first, second = material(margin=0.012), material(margin=0.02)
    law = point_pair_law(first, second)
    for height in (0.09, 0.11, 0.13, 0.14):
        implicit = native_contact(first, second, height=height)
        explicit = native_contact(first, second, pair=law, height=height)
        assert implicit.ncon == explicit.ncon
        if implicit.ncon:
            assert law["margin"] == implicit.contact[0].includemargin
            assert (
                explicit.contact[0].includemargin == implicit.contact[0].includemargin
            )


def test_canonical_cache_ignores_names_and_returns_independent_materials():
    clear_contact_law_cache()
    first, second = material(name="original"), material(condim=3)
    first_before, second_before = deepcopy(first), deepcopy(second)
    returned = point_pair_law(first, second)
    info = contact_law_cache_info()
    assert info.misses == 1
    returned["friction"][0] = 999
    returned["solref"].append(12)
    equivalent = dict(reversed(list(first.items())))
    equivalent["name"] = "another source name"
    again = point_pair_law(equivalent, second)
    assert contact_law_cache_info().misses == 1
    assert contact_law_cache_info().hits == info.hits + 1
    assert again["friction"][0] != 999 and len(again["solref"]) == 2
    assert (first, second) == (first_before, second_before)
    first["friction"][0] = 2.0
    assert point_pair_law(first, second)["friction"][0] == 2.0
    assert contact_law_cache_info().misses == 2
