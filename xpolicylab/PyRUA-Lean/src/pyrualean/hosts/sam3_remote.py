# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""SAM3 behind the network: :class:`RemoteSam3` asks a :mod:`.sam3_service`.

It has :meth:`.sam3_local.LocalSam3.segment`'s signature and returns the same
:class:`.sam3_local.Segmented`, so the toolkits take either.  ``$PYRUALEAN_SAM3_SERVICE``
chooses (:func:`sam3_for`): unset, the process loads SAM3 itself as it always did; set, it is
the service to ask, as a comma-separated list of

* ``host:port``, one replica, and
* a path: a file with ``host:port`` lines, or a directory of ``*.addr`` files (what
  ``sam3_service --register`` writes).  A path is read again whenever the client has to
  connect and every 30 s, so a replica that starts or restarts is found; a path that does not
  exist yet holds no replica yet.

A picture goes to the replica that ranks first for it among the replicas known (rendezvous
hashing of the picture's hash), so the prompts put to one picture meet the same cache and the
pictures spread over the replicas.  When a replica does not answer (refused, reset, silent for
``$PYRUALEAN_SAM3_TIMEOUT_S``) the call goes to the next one, and a replica that failed is tried
last for the next few seconds.  When none answers, the call retries (backoff up to 5 s, the
paths read again) for ``$PYRUALEAN_SAM3_RETRY_S`` seconds (default 300) and then raises
:class:`Sam3Unavailable`.  It never answers "not found" for a mask it could not ask for.  What
the service refuses (a bad prompt) raises the ``ValueError`` an in-process model raises.
"""

from __future__ import annotations

import hashlib
import os
import re
import socket
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import sam3_wire as wire
from .sam3_local import Segmented, validate_request

ENV_SERVICE = "PYRUALEAN_SAM3_SERVICE"
ENV_RETRY = "PYRUALEAN_SAM3_RETRY_S"
ENV_TIMEOUT = "PYRUALEAN_SAM3_TIMEOUT_S"
ENV_WAIT = "PYRUALEAN_SAM3_WAIT_S"
DEFAULT_RETRY_S = 300.0
DEFAULT_TIMEOUT_S = 60.0
#: How long an episode's start waits for the first replica (a service job may still be
#: queued or loading the model): the wait is before the first action, so it is not charged.
DEFAULT_WAIT_S = 900.0
CONNECT_TIMEOUT_S = 5.0
RESOLVE_EVERY_S = 30.0
COOLDOWN_S = 5.0
_ENDPOINT = re.compile(r"(?P<host>[A-Za-z0-9_.\-]+):(?P<port>[0-9]{1,5})")

Endpoint = tuple[str, int]


class Sam3Unavailable(RuntimeError):
    """No replica of the SAM3 service answered within the retry time."""


def _seconds(name: str, default: float) -> float:
    text = os.environ.get(name, "").strip()
    if not text:
        return default
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{name} must be a number of seconds, got {text!r}") from None
    if value < 0:
        raise ValueError(f"{name} must not be negative, got {text!r}")
    return value


def _parse_endpoint(text: str) -> Endpoint | None:
    match = _ENDPOINT.fullmatch(text.strip())
    if match is None or not 0 < int(match["port"]) < 65536:
        return None
    return match["host"], int(match["port"])


def endpoints_of(service: str) -> list[Endpoint]:
    """The replicas a service description names right now (sorted, without duplicates)."""

    found: set[Endpoint] = set()
    for item in (part.strip() for part in service.split(",")):
        if not item:
            continue
        if "/" not in item:
            endpoint = _parse_endpoint(item)
            if endpoint is None:
                raise ValueError(f"{item!r} is neither host:port nor a path")
            found.add(endpoint)
            continue
        path = Path(item).expanduser()
        try:
            files = sorted(path.glob("*.addr")) if path.is_dir() else [path]
            for file in files:
                for line in file.read_text().splitlines():
                    line = line.strip()
                    endpoint = None if not line or line.startswith("#") else _parse_endpoint(line)
                    if endpoint is not None:
                        found.add(endpoint)
        except OSError:
            continue  # not there yet, or gone: no replica from it
    return sorted(found)


def _rank(endpoints: list[Endpoint], key: bytes) -> list[Endpoint]:
    """Rendezvous order: the same key ranks the same replica first, whoever else is up."""

    def weight(endpoint: Endpoint) -> bytes:
        return hashlib.blake2b(key + b"%s:%d" % (endpoint[0].encode(), endpoint[1])).digest()

    return sorted(endpoints, key=weight, reverse=True)


class RemoteSam3:
    """A client of one SAM3 service (see the module docstring); safe to share between threads."""

    def __init__(
        self,
        service: str,
        *,
        retry_s: float | None = None,
        timeout_s: float | None = None,
    ) -> None:
        self.service = service
        self.retry_s = _seconds(ENV_RETRY, DEFAULT_RETRY_S) if retry_s is None else retry_s
        self.timeout_s = (
            _seconds(ENV_TIMEOUT, DEFAULT_TIMEOUT_S) if timeout_s is None else timeout_s
        )
        endpoints_of(service)  # a description that is not one fails now, not mid-episode
        self._lock = threading.Lock()
        self._known: list[Endpoint] = []
        self._resolved = float("-inf")
        self._sockets: dict[Endpoint, socket.socket] = {}
        self._down: dict[Endpoint, float] = {}

    # -- replicas and connections --------------------------------------------------------

    def _replicas(self, *, fresh: bool = False) -> list[Endpoint]:
        if fresh or time.monotonic() - self._resolved > RESOLVE_EVERY_S:
            self._known = endpoints_of(self.service)
            self._resolved = time.monotonic()
        return self._known

    def _connect(self, endpoint: Endpoint) -> socket.socket:
        sock = self._sockets.get(endpoint)
        if sock is None:
            sock = socket.create_connection(endpoint, timeout=CONNECT_TIMEOUT_S)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            self._sockets[endpoint] = sock
        sock.settimeout(self.timeout_s)
        return sock

    def _drop(self, endpoint: Endpoint) -> None:
        sock = self._sockets.pop(endpoint, None)
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    def close(self) -> None:
        with self._lock:
            for endpoint in list(self._sockets):
                self._drop(endpoint)

    def _exchange(
        self, header: dict[str, Any], payload: bytes, key: bytes, *, retry_s: float
    ) -> tuple[dict[str, Any], bytes, Endpoint]:
        """The answer of the first replica that gives one, retrying for ``retry_s`` seconds."""

        deadline = time.monotonic() + retry_s
        delay = 0.25
        failures: dict[Endpoint, str] = {}
        with self._lock:
            fresh = False
            while True:
                replicas = self._replicas(fresh=fresh)
                now = time.monotonic()
                order = sorted(_rank(replicas, key), key=lambda e: self._down.get(e, 0.0) > now)
                for endpoint in order:
                    try:
                        sock = self._connect(endpoint)
                        wire.send_frame(sock, header, payload)
                        frame = wire.recv_frame(sock)
                        if frame is None:
                            raise wire.WireError("connection closed by the service")
                    except (OSError, wire.WireError) as exc:
                        self._drop(endpoint)
                        self._down[endpoint] = time.monotonic() + COOLDOWN_S
                        failures[endpoint] = f"{type(exc).__name__}: {exc}"
                        continue
                    self._down.pop(endpoint, None)
                    return frame[0], frame[1], endpoint
                if time.monotonic() >= deadline:
                    break
                time.sleep(min(delay, max(deadline - time.monotonic(), 0.0)))
                delay = min(delay * 2, 5.0)
                fresh = True  # a replica may have started, or restarted elsewhere
        tried = ", ".join(f"{h}:{p} ({why})" for (h, p), why in failures.items())
        raise Sam3Unavailable(
            f"no SAM3 service answered within {retry_s:g} s of {self.service!r}: "
            f"{tried or 'no replica is registered there'}"
        )

    # -- the interface of LocalSam3 --------------------------------------------------------

    def segment(
        self,
        image: Any,
        *,
        text_prompt: str | None = None,
        point: list[int] | None = None,
        min_score: float = 0.2,
    ) -> Segmented:
        has_text, min_score = validate_request(text_prompt, point, min_score)
        pixels = np.ascontiguousarray(np.asarray(image)[..., :3].astype(np.uint8))
        header: dict[str, Any] = {
            "op": "segment",
            "shape": list(pixels.shape),
            "text_prompt": text_prompt.strip() if has_text and text_prompt else None,
            "point": [int(point[0]), int(point[1])] if point is not None else None,
            "min_score": min_score,
        }
        key = hashlib.blake2b(pixels.tobytes(), digest_size=16).digest()
        answer, body, endpoint = self._exchange(
            header, wire.pack_image(pixels), key, retry_s=self.retry_s
        )
        if not answer.get("ok"):
            message = f"SAM3 service {endpoint[0]}:{endpoint[1]}: {answer.get('message')}"
            raise (ValueError if answer.get("error") == "ValueError" else RuntimeError)(message)
        mask = wire.unpack_mask(answer["mask_shape"], body) if answer.get("mask_shape") else None
        return Segmented(
            bool(answer["found"]),
            score=answer.get("score"),
            box=answer.get("box"),
            mask=mask,
            reason=answer.get("reason"),
        )

    def ping(self, *, retry_s: float = 0.0) -> dict[str, Any]:
        """The description of the replica that answered (Sam3Unavailable if none does)."""

        answer, _, endpoint = self._exchange({"op": "ping"}, b"", b"ping", retry_s=retry_s)
        return answer | {"address": f"{endpoint[0]}:{endpoint[1]}"}

    def wait_ready(self, timeout_s: float | None = None) -> dict[str, Any]:
        """Wait for a replica to answer a ping; the answer, else Sam3Unavailable."""

        return self.ping(
            retry_s=_seconds(ENV_WAIT, DEFAULT_WAIT_S) if timeout_s is None else timeout_s
        )

    def replicas(self) -> list[dict[str, Any]]:
        """Every replica now registered, each as ``ping`` describes it (``ok`` false if silent)."""

        found = []
        for host, port in endpoints_of(self.service):
            address = f"{host}:{port}"
            try:
                with RemoteSam3(address, retry_s=0.0, timeout_s=min(self.timeout_s, 10.0)) as one:
                    found.append(one.ping())
            except (OSError, RuntimeError) as exc:
                found.append({"ok": False, "address": address, "error": str(exc)})
        return found

    def __enter__(self) -> RemoteSam3:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


_CLIENTS: dict[str, RemoteSam3] = {}
_CLIENTS_LOCK = threading.Lock()


def shared(service: str) -> RemoteSam3:
    """The process's one client of a service: its connections are reused episode to episode."""

    with _CLIENTS_LOCK:
        if service not in _CLIENTS:
            _CLIENTS[service] = RemoteSam3(service)
        return _CLIENTS[service]


def sam3_for(cuda_device: int | None = None) -> Any:
    """What a host hands its toolkit as ``sam3``.

    The service ``$PYRUALEAN_SAM3_SERVICE`` names, once a replica of it answers (the wait is
    ``$PYRUALEAN_SAM3_WAIT_S``, 900 s by default; Sam3Unavailable after it), else SAM3 loaded
    in this process on ``cuda_device``.
    """

    service = os.environ.get(ENV_SERVICE, "").strip()
    if not service:
        from . import sam3_local

        return sam3_local.shared(cuda_device=cuda_device)
    client = shared(service)
    client.wait_ready()
    return client


def main(argv: list[str] | None = None) -> int:
    """``python -m pyrualean.hosts.sam3_remote [SERVICE]``: each replica, as one JSON line."""

    import argparse
    import json

    parser = argparse.ArgumentParser(prog="python -m pyrualean.hosts.sam3_remote")
    parser.add_argument("service", nargs="?", default=os.environ.get(ENV_SERVICE, ""))
    args = parser.parse_args(argv)
    if not args.service:
        parser.error(f"name a service (host:port or a directory) or set {ENV_SERVICE}")
    replicas = RemoteSam3(args.service).replicas()
    for replica in replicas:
        print(json.dumps(replica))
    return 0 if any(replica.get("ok") for replica in replicas) else 1


__all__ = ["RemoteSam3", "Sam3Unavailable", "endpoints_of", "sam3_for", "shared"]


if __name__ == "__main__":
    import sys as _sys

    _sys.exit(main())
