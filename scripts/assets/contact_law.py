"""Resolve implicit geom mixing directly, matching the rigid contact law.

Pure-Python implementation of the solver's implicit contact material mixing
(see ``simphysica.solvers.contact_material``). Its cached result contains immutable
numbers, never a shared model, data, or result dictionary. A point pair
preserves the normal/sliding law and disables only the three moment
coefficients. Global contact overrides are not applied.
"""

from collections.abc import Mapping
from functools import lru_cache
from math import isfinite
from numbers import Integral

_VECTORS = {"friction": 3, "solref": 2, "solimp": 5}
_SCALARS = ("solmix", "margin", "gap")
_FIELDS = {"condim", "priority", *_VECTORS, *_SCALARS}
_MIN_FRICTION = 1.0e-5
_MINVAL = 1.0e-15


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


def _mix_weight(pa, pb, wa, wb):
    if pa != pb:
        return 1.0 if pa > pb else 0.0
    if wa < _MINVAL and wb < _MINVAL:
        return 0.5
    if wa < _MINVAL:
        return 0.0
    if wb < _MINVAL:
        return 1.0
    return wa / (wa + wb)


@lru_cache(maxsize=4096)
def _native_mixed(first, second):
    a = dict(first)
    b = dict(second)
    pa, pb = a["priority"], b["priority"]
    mix = _mix_weight(pa, pb, a["solmix"], b["solmix"])

    if pa > pb:
        dim = a["condim"]
        f = a["friction"]
    elif pb > pa:
        dim = b["condim"]
        f = b["friction"]
    else:
        dim = max(a["condim"], b["condim"])
        f = tuple(max(x, y) for x, y in zip(a["friction"], b["friction"], strict=True))

    slide = max(_MIN_FRICTION, f[0])
    twist = max(_MIN_FRICTION, f[1])
    roll = max(_MIN_FRICTION, f[2])
    friction = (slide, slide, twist, roll, roll)

    ra, rb = a["solref"], b["solref"]
    if ra[0] > 0.0 and rb[0] > 0.0:
        solref = tuple(mix * x + (1.0 - mix) * y for x, y in zip(ra, rb, strict=True))
    else:
        solref = tuple(min(x, y) for x, y in zip(ra, rb, strict=True))

    solimp = tuple(
        mix * x + (1.0 - mix) * y for x, y in zip(a["solimp"], b["solimp"], strict=True)
    )
    margin = a["margin"] + b["margin"]

    result = (
        ("condim", int(dim)),
        ("friction", friction),
        ("solref", solref),
        ("solreffriction", (0.0, 0.0)),
        ("solimp", solimp),
        ("margin", float(margin)),
        ("gap", 0.0),
    )
    if not all(
        isfinite(item)
        for _, value in result
        for item in (value if isinstance(value, tuple) else (value,))
    ):
        raise ValueError("Material resolution produced non-finite values")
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
