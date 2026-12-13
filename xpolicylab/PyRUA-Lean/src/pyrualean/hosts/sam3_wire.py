# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""What a SAM3 service and its clients say to each other (numpy and the standard library only).

One TCP connection carries any number of request/response pairs, strictly in turn.  A frame is
``!II`` (the JSON header's length, the payload's length), the UTF-8 JSON header, the payload.
An image travels as its raw RGB bytes deflated at level 1 (lossless: the service hashes what the
client had, so its feature cache sees the same picture as an in-process model would), a mask as
its bits packed and deflated.  Nothing is pickled: a client that is not trusted can do no more
than ask for a segmentation.

Requests (``"v"`` is :data:`VERSION`):

``{"op": "ping"}``
    The service's description (``ok``, ``replica``, ``model``, ``device``, counters).

``{"op": "segment", "shape": [h, w, 3], "text_prompt": str | None, "point": [row, col] | None,
"min_score": float}`` plus the image as payload
    One mask, as :meth:`pyrualean.hosts.sam3_local.LocalSam3.segment` returns it: ``ok``,
    ``found``, ``score``, ``box``, ``reason`` and, when found, ``mask_shape`` with the packed
    mask as payload; ``queue_s`` and ``compute_s`` say where the time went.

An answer that is not ``ok`` carries ``error`` (``"ValueError"`` for a request the model would
refuse in-process, ``"RuntimeError"`` for anything else) and ``message``.
"""

from __future__ import annotations

import json
import socket
import struct
import zlib
from typing import Any

import numpy as np

VERSION = 1
_FRAME = struct.Struct("!II")
MAX_HEADER_BYTES = 1 << 16
#: A frame's payload is at most this long (a 4K colour image is 25 MB raw).
MAX_PAYLOAD_BYTES = 1 << 28
#: A segmentation request accepts images up to this many pixels (8K).
MAX_PIXELS = 7680 * 4320


class WireError(ConnectionError):
    """The peer sent something that is not a frame of this protocol, or the line was cut."""


def _read(sock: socket.socket, count: int) -> bytes:
    chunks: list[bytes] = []
    while count:
        chunk = sock.recv(min(count, 1 << 20))
        if not chunk:
            raise WireError("connection closed in the middle of a frame")
        chunks.append(chunk)
        count -= len(chunk)
    return b"".join(chunks)


def send_frame(sock: socket.socket, header: dict[str, Any], payload: bytes = b"") -> None:
    head = json.dumps({"v": VERSION, **header}, separators=(",", ":")).encode("utf-8")
    sock.sendall(_FRAME.pack(len(head), len(payload)) + head + payload)


def recv_frame(sock: socket.socket) -> tuple[dict[str, Any], bytes] | None:
    """The next frame, or None when the peer closed the connection between two frames."""

    first = sock.recv(_FRAME.size)
    if not first:
        return None
    sizes = first + _read(sock, _FRAME.size - len(first))
    head_len, payload_len = _FRAME.unpack(sizes)
    if head_len > MAX_HEADER_BYTES or payload_len > MAX_PAYLOAD_BYTES:
        raise WireError(f"frame of {head_len} + {payload_len} bytes is over the limit")
    try:
        header = json.loads(_read(sock, head_len).decode("utf-8"))
    except ValueError as exc:
        raise WireError(f"frame header is not JSON: {exc}") from exc
    if not isinstance(header, dict) or header.get("v") != VERSION:
        raise WireError(f"not a frame of protocol version {VERSION}")
    return header, _read(sock, payload_len) if payload_len else b""


def _inflate(data: bytes, size: int, what: str) -> bytes:
    """``data`` inflated, which must be exactly ``size`` bytes (a bomb is stopped at ``size``)."""

    inflater = zlib.decompressobj()
    try:
        out = inflater.decompress(data, size + 1)
    except zlib.error as exc:
        raise ValueError(f"{what} is not deflated data: {exc}") from exc
    if len(out) != size or inflater.unconsumed_tail or not inflater.eof:
        raise ValueError(f"{what} does not inflate to {size} bytes")
    return out


def pack_image(pixels: np.ndarray) -> bytes:
    return zlib.compress(np.ascontiguousarray(pixels, dtype=np.uint8).tobytes(), 1)


def unpack_image(shape: Any, data: bytes) -> np.ndarray:
    """The ``h x w x 3`` uint8 image a request carries; ValueError when it is not one."""

    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 3
        or shape[2] != 3
        or not all(isinstance(n, int) and n > 0 for n in shape)
        or shape[0] * shape[1] > MAX_PIXELS
    ):
        raise ValueError(f"image shape must be [height, width, 3], got {shape!r}")
    raw = _inflate(data, shape[0] * shape[1] * 3, "image")
    return np.frombuffer(raw, dtype=np.uint8).reshape(shape)


def pack_mask(mask: np.ndarray) -> bytes:
    return zlib.compress(np.packbits(np.asarray(mask, dtype=bool)).tobytes(), 1)


def unpack_mask(shape: Any, data: bytes) -> np.ndarray:
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 2
        or not all(isinstance(n, int) and n > 0 for n in shape)
        or shape[0] * shape[1] > MAX_PIXELS
    ):
        raise ValueError(f"mask shape must be [height, width], got {shape!r}")
    count = shape[0] * shape[1]
    raw = _inflate(data, (count + 7) // 8, "mask")
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), count=count)
    return bits.reshape(shape).astype(bool)
