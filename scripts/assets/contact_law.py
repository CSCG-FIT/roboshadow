"""Resolve implicit geom mixing with native MuJoCo, without stepping a scene.

The tiny plane/sphere fixture supplies only contact material parameters. Its
cached result contains immutable numbers, never a shared model, data or result
dictionary. A point pair preserves the native normal/sliding law and disables
only the three moment coefficients. Global contact overrides are not applied.
"""

from collections.abc import Mapping
from functools import lru_cache
from math import isfinite
from numbers import Integral
from xml.etree import ElementTree as ET

import mujoco

_VECTORS = {"friction": 3, "solref": 2, "solimp": 5}
_SCALARS = ("solmix", "margin", "gap")
_FIELDS = {"condim", "priority", *_VECTORS, *_SCALARS}


def _material_key(material):
    if not isinstance(material, Mapping):
        raise ValueError("Contact material must be a mapping")
    if set(material) - _FIELDS - {"name"} or _FIELDS - set(material):
        raise ValueError("Expected complete native geom contact material fields")
    result = {}
    for name in ("condim", "priority"):
        value = material[name]
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(f"Contact {name} must be an integer")
        result[name] = int(value)
    if result["condim"] not in (1, 3, 4, 6):
        raise ValueError("Contact condim must be 1, 3, 4 or 6")
    try:
        for name, count in _VECTORS.items():
            values = tuple(float(value) for value in material[name])
            if len(values) != count or not all(map(isfinite, values)):
                raise ValueError(f"Contact {name} needs {count} finite values")
            result[name] = values
        for name in _SCALARS:
            result[name] = float(material[name])
            if not isfinite(result[name]):
                raise ValueError(f"Contact {name} must be finite")
    except (TypeError, OverflowError) as error:
        raise ValueError("Contact parameters must contain finite numbers") from error
    if min(result["friction"]) < 0 or result["solmix"] < 0:
        raise ValueError("Friction and solmix must be nonnegative")
    if result["gap"] != 0:
        # MjContact exposes an active include margin, not its independent gap.
        # Do not infer two explicit-pair fields from this one native value.
        raise ValueError("Cannot resolve a nonzero geom gap into a native pair law")
    return tuple((name, result[name]) for name in sorted(_FIELDS))


def _attributes(key):
    return {
        name: " ".join(format(item, ".17g") for item in value)
        if isinstance(value, tuple)
        else format(value, ".17g")
        for name, value in key
    }


@lru_cache(maxsize=4096)
def _native_mixed(first, second):
    root = ET.Element("mujoco")
    ET.SubElement(root, "option", gravity="0 0 0")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "geom", type="plane", size="1 1 .1", **_attributes(first))
    body = ET.SubElement(world, "body", pos="0 0 .09")
    ET.SubElement(body, "freejoint")
    ET.SubElement(body, "geom", type="sphere", size=".1", **_attributes(second))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    # Reject silent compiler substitutions, rather than resolving another law.
    for index, key in enumerate((first, second)):
        for name, expected in key:
            actual = getattr(model, f"geom_{name}")[index]
            values = (
                tuple(map(float, actual)) if isinstance(expected, tuple) else actual
            )
            if values != expected:
                raise ValueError(f"Native compiler changed geom {name}")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    if data.ncon != 1:
        raise ValueError("Native material fixture did not produce one contact")
    contact = data.contact[0]
    result = (
        ("condim", int(contact.dim)),
        ("friction", tuple(map(float, contact.friction))),
        ("solref", tuple(map(float, contact.solref))),
        ("solreffriction", tuple(map(float, contact.solreffriction))),
        ("solimp", tuple(map(float, contact.solimp))),
        # With both input gaps zero the native active margin is the pair
        # margin. Read it; do not reimplement priority or margin mixing.
        ("margin", float(contact.includemargin)),
        ("gap", 0.0),
    )
    if not all(
        isfinite(item)
        for _, value in result
        for item in (value if isinstance(value, tuple) else (value,))
    ):
        raise ValueError("Native material resolution produced non-finite values")
    return result


def mixed_pair_law(first, second):
    """Return a fresh explicit-pair law matching native implicit geom mixing.

    Inputs contain condim, friction(3), solref(2), solimp(5), priority, solmix,
    margin and gap. The optional source name does not affect the law or cache.
    Nonzero gaps fail closed because native contact data does not expose the
    separate mixed gap; finite margins are resolved natively when gaps are zero.
    """
    law = _native_mixed(_material_key(first), _material_key(second))
    return {
        name: list(value) if isinstance(value, tuple) else value for name, value in law
    }


def point_pair_law(first, second):
    """Retain the native normal/sliding law, capping dim at3 and removing moments."""
    result = mixed_pair_law(first, second)
    result["condim"] = min(result["condim"], 3)
    result["friction"][2:] = [0.0, 0.0, 0.0]
    return result


def contact_law_cache_info():
    """Return standard LRU statistics for offline generator diagnostics."""
    return _native_mixed.cache_info()


def clear_contact_law_cache():
    """Clear resolved material laws without retaining any native fixture state."""
    _native_mixed.cache_clear()
