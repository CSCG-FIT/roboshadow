"""Public material resolution matches the rigid solver's implicit contact mixing."""

from copy import deepcopy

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


CASES = [
    (
        {},
        {},
        4,
        [0.8, 0.8, 0.02, 0.002, 0.002],
        [0.008, 0.85],
        [0.85, 0.97, 0.002, 0.4, 2.5],
    ),
    (
        {"priority": 2},
        {"priority": 0},
        4,
        [0.4, 0.4, 0.02, 0.001, 0.001],
        [0.004, 1.0],
        [0.9, 0.99, 0.001, 0.5, 2.0],
    ),
    (
        {"priority": 0},
        {"priority": 2},
        3,
        [0.8, 0.8, 0.006, 0.002, 0.002],
        [0.012, 0.7],
        [0.8, 0.95, 0.003, 0.3, 3.0],
    ),
    (
        {"solref": [-1000, -20]},
        {"solref": [0.01, 2]},
        4,
        [0.8, 0.8, 0.02, 0.002, 0.002],
        [-1000.0, -20.0],
        [0.85, 0.97, 0.002, 0.4, 2.5],
    ),
    (
        {"solref": [-1000, -20]},
        {"solref": [-2000, -10]},
        4,
        [0.8, 0.8, 0.02, 0.002, 0.002],
        [-2000.0, -20.0],
        [0.85, 0.97, 0.002, 0.4, 2.5],
    ),
    (
        {"solmix": 3.0},
        {"solmix": 1.0},
        4,
        [0.8, 0.8, 0.02, 0.002, 0.002],
        [0.006, 0.925],
        [0.875, 0.98, 0.0015, 0.45, 2.25],
    ),
    (
        {"solmix": 0.0},
        {"solmix": 0.0},
        4,
        [0.8, 0.8, 0.02, 0.002, 0.002],
        [0.008, 0.85],
        [0.85, 0.97, 0.002, 0.4, 2.5],
    ),
    (
        {"condim": 1},
        {"condim": 1},
        1,
        [0.8, 0.8, 0.02, 0.002, 0.002],
        [0.008, 0.85],
        [0.85, 0.97, 0.002, 0.4, 2.5],
    ),
    (
        {"condim": 6},
        {"condim": 3},
        6,
        [0.8, 0.8, 0.02, 0.002, 0.002],
        [0.008, 0.85],
        [0.85, 0.97, 0.002, 0.4, 2.5],
    ),
]


@pytest.mark.parametrize(
    "first_changes,second_changes,expected_dim,expected_friction,expected_solref,expected_solimp",
    CASES,
)
def test_point_pair_preserves_normal_sliding_and_solver_law(
    first_changes,
    second_changes,
    expected_dim,
    expected_friction,
    expected_solref,
    expected_solimp,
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
    assert mixed["condim"] == expected_dim
    np.testing.assert_allclose(mixed["friction"], expected_friction)
    assert result["condim"] == min(expected_dim, 3)
    np.testing.assert_allclose(result["friction"][:2], expected_friction[:2])
    assert result["friction"][2:] == [0.0, 0.0, 0.0]
    np.testing.assert_allclose(result["solref"], expected_solref)
    np.testing.assert_allclose(result["solreffriction"], [0.0, 0.0])
    np.testing.assert_allclose(result["solimp"], expected_solimp)
    assert result["margin"] == 0.0
    assert result["gap"] == 0.0


def test_nonzero_margin_is_summed_when_gaps_are_zero():
    first, second = material(margin=0.012), material(margin=0.02)
    law = point_pair_law(first, second)
    assert law["margin"] == pytest.approx(0.032)
    assert law["gap"] == 0.0
    with pytest.raises(ValueError, match="nonzero geom gap"):
        point_pair_law(material(gap=0.001), second)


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
