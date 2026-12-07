"""Atomic file writes that honour the process umask.

``tempfile`` creates files that only their owner can read. Run outputs live on
shared storage, so the final mode follows the umask like an ordinary write.
"""

import json
import os
import tempfile
from pathlib import Path


def _default_mode():
    mask = os.umask(0)
    os.umask(mask)
    return 0o666 & ~mask


def atomic_bytes(path, data, *, suffix=""):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=suffix, delete=False
    ) as stream:
        stream.write(data)
        temporary = Path(stream.name)
    temporary.chmod(_default_mode())
    temporary.replace(path)


def atomic_json(path, value):
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)
    atomic_bytes(path, text.encode("utf-8"))
