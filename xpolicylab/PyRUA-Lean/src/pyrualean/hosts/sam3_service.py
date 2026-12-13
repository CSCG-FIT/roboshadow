# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""One SAM3 on one GPU, shared by every episode that asks over the network.

A batch evaluation runs many policy servers at a time; loading SAM3 (about 6 GB of GPU memory
and a minute or more) in each of them is the largest cost of a slot.  A program asks SAM3 for
a mask a few times an episode and never advances the simulation by doing so, so one service
serves any number of slots (``sam3_remote.RemoteSam3`` is the client)::

    python -m pyrualean.hosts.sam3_service --register DIR [--interface ibp194s0] \
        [--checkpoint sam3.pt] [--cache-states 16]

It is :class:`.sam3_local.LocalSam3` itself behind the protocol of :mod:`.sam3_wire`: the same
calls and settings (every candidate kept, bfloat16 autocast, the best-scoring instance
returned), so a picture and a prompt give the mask they give in a program's own process.  What
differs is that requests are served one at a time in the order they arrived (a GPU does not
run two of them faster) and the features of the last ``--cache-states`` pictures are kept,
because the programs that ask interleave.

It listens on one interface's address (``--interface``, the InfiniBand one by default: the
Ethernet is 1 Gbit/s) or on ``--host``; it never listens on every address.  ``--register DIR``
writes ``DIR/<replica>.addr`` holding ``host:port`` once the model is loaded and warm, and
removes it at exit, so a client that was given DIR finds the replicas that are up.  Run
several replicas on different GPUs for redundancy; clients spread pictures over them.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import os
import queue
import signal
import socket
import socketserver
import struct
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from . import sam3_wire as wire
from .sam3_local import Segmented

DEFAULT_INTERFACE = "ibp194s0"
DEFAULT_CACHE_STATES = 16
#: How many recent requests the latency percentiles of ``ping`` and the log cover.
WINDOW = 4096


class Segmenter(Protocol):
    """What the service needs: :meth:`.sam3_local.LocalSam3.segment`."""

    def segment(
        self,
        image: Any,
        *,
        text_prompt: str | None = None,
        point: list[int] | None = None,
        min_score: float = 0.2,
    ) -> Segmented: ...


def interface_address(name: str) -> str:
    """The IPv4 address of a network interface, or RuntimeError when it has none."""

    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # SIOCGIFADDR
        packed = fcntl.ioctl(probe.fileno(), 0x8915, struct.pack("256s", name.encode()[:15]))
    except OSError as exc:
        raise RuntimeError(f"network interface {name!r} has no IPv4 address ({exc})") from exc
    finally:
        probe.close()
    return socket.inet_ntoa(packed[20:24])


def register(directory: Path, replica: str, host: str, port: int) -> Path:
    """Write ``directory/<replica>.addr`` (``host:port``) atomically and return its path."""

    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{replica}.addr"
    scratch = directory / f".{replica}.addr.{os.getpid()}"
    scratch.write_text(f"{host}:{port}\n")
    os.replace(scratch, target)
    return target


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


class _Job:
    def __init__(self, pixels: np.ndarray, request: dict[str, Any]) -> None:
        self.pixels = pixels
        self.request = request
        self.arrived = time.monotonic()
        self.done = threading.Event()
        self.result: Segmented | None = None
        self.error: Exception | None = None
        self.queue_s = 0.0
        self.compute_s = 0.0


class _Handler(socketserver.BaseRequestHandler):
    server: _TcpServer

    def handle(self) -> None:
        sock = self.request
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        connections = self.server.connections
        connections.add(sock)
        try:
            while True:
                frame = wire.recv_frame(sock)
                if frame is None:
                    return
                header, payload = frame
                answer, body = self.server.service.answer(header, payload)
                wire.send_frame(sock, answer, body)
        except (OSError, wire.WireError):
            return
        finally:
            connections.discard(sock)


class _TcpServer(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True
    #: One connection per slot of every evaluation, all arriving as the jobs start.
    request_queue_size = 1024
    service: Sam3Service

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.connections: set[socket.socket] = set()
        super().__init__(*args, **kwargs)


class Sam3Service:
    """The protocol over a :class:`Segmenter`; one worker thread runs the model."""

    def __init__(
        self,
        segmenter: Segmenter,
        host: str,
        port: int = 0,
        *,
        replica: str = "",
        model: str = "",
        device: str = "",
    ) -> None:
        self.segmenter = segmenter
        self.replica = replica or f"{socket.gethostname()}-{os.getpid()}"
        self.model = model
        self.device = device
        self.started = time.time()
        self._jobs: queue.Queue[_Job | None] = queue.Queue()
        self._lock = threading.Lock()
        self._requests = 0
        self._errors = 0
        self._queue_s: deque[float] = deque(maxlen=WINDOW)
        self._compute_s: deque[float] = deque(maxlen=WINDOW)
        self._server = _TcpServer((host, port), _Handler)
        self._server.service = self
        self._threads = [
            threading.Thread(target=self._work, name="sam3-model", daemon=True),
            threading.Thread(target=self._server.serve_forever, name="sam3-accept", daemon=True),
        ]

    @property
    def address(self) -> tuple[str, int]:
        host, port = self._server.server_address[:2]
        return str(host), int(port)

    def start(self) -> None:
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        """Stop listening and cut the open connections, as the end of the process does."""

        self._server.shutdown()
        self._server.server_close()
        self._jobs.put(None)
        for sock in list(self._server.connections):
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)

    # -- the model's thread ------------------------------------------------------------

    def _work(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            began = time.monotonic()
            job.queue_s = began - job.arrived
            try:
                request = job.request
                job.result = self.segmenter.segment(
                    job.pixels,
                    text_prompt=request.get("text_prompt"),
                    point=request.get("point"),
                    min_score=request.get("min_score", 0.2),
                )
            except Exception as exc:  # the answer carries it; the thread serves the next
                job.error = exc
            job.compute_s = time.monotonic() - began
            job.done.set()

    # -- one request -------------------------------------------------------------------

    def describe(self) -> dict[str, Any]:
        with self._lock:
            queued, computed = list(self._queue_s), list(self._compute_s)
            info: dict[str, Any] = {
                "ok": True,
                "replica": self.replica,
                "model": self.model,
                "device": self.device,
                "uptime_s": round(time.time() - self.started, 1),
                "requests": self._requests,
                "errors": self._errors,
                "queued": self._jobs.qsize(),
                "queue_p50_s": _percentile(queued, 0.5),
                "queue_p90_s": _percentile(queued, 0.9),
                "compute_p50_s": _percentile(computed, 0.5),
                "compute_p90_s": _percentile(computed, 0.9),
            }
        cache = {key: getattr(self.segmenter, key, None) for key in ("cache_hits", "cache_misses")}
        return info | {key: value for key, value in cache.items() if value is not None}

    def _fail(self, error: str, message: str) -> tuple[dict[str, Any], bytes]:
        with self._lock:
            self._errors += 1
        return {"ok": False, "error": error, "message": message}, b""

    def answer(self, header: dict[str, Any], payload: bytes) -> tuple[dict[str, Any], bytes]:
        op = header.get("op")
        if op == "ping":
            return self.describe(), b""
        if op != "segment":
            return self._fail("ValueError", f"unknown op {op!r}")
        try:
            pixels = wire.unpack_image(header.get("shape"), payload)
        except ValueError as exc:
            return self._fail("ValueError", str(exc))
        job = _Job(pixels, header)
        self._jobs.put(job)
        job.done.wait()
        with self._lock:
            self._requests += 1
            self._queue_s.append(job.queue_s)
            self._compute_s.append(job.compute_s)
        if job.error is not None:
            kind = "ValueError" if isinstance(job.error, ValueError) else "RuntimeError"
            return self._fail(kind, f"{type(job.error).__name__}: {job.error}")
        found = job.result
        assert found is not None
        answer: dict[str, Any] = {
            "ok": True,
            "found": bool(found.found),
            "score": found.score,
            "box": found.box,
            "reason": found.reason,
            "queue_s": round(job.queue_s, 4),
            "compute_s": round(job.compute_s, 4),
        }
        body = b""
        if found.found and found.mask is not None:
            answer["mask_shape"] = list(found.mask.shape)
            body = wire.pack_mask(found.mask)
        return answer, body


def _log(message: str) -> None:
    print(f"[sam3-service {time.strftime('%H:%M:%S')}] {message}", flush=True)


def _warm_up(segmenter: Segmenter) -> None:
    """Both prompt kinds on a synthetic picture, so the first real request is not the slow one."""

    pixels = np.random.default_rng(0).integers(0, 256, size=(360, 640, 3), dtype=np.uint8)
    segmenter.segment(pixels, text_prompt="a red cube", min_score=0.0)
    segmenter.segment(pixels, point=[180, 320], min_score=0.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m pyrualean.hosts.sam3_service",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--checkpoint", help="sam3.pt (default: $SAM3_CHECKPOINT_PATH)")
    where = parser.add_mutually_exclusive_group()
    where.add_argument(
        "--interface",
        default=DEFAULT_INTERFACE,
        help=f"listen on this interface's IPv4 address (default {DEFAULT_INTERFACE})",
    )
    where.add_argument("--host", help="listen on this address instead (127.0.0.1 for tests)")
    parser.add_argument("--port", type=int, default=0, help="TCP port (default: any free one)")
    parser.add_argument("--register", type=Path, metavar="DIR", help="write DIR/<replica>.addr")
    parser.add_argument("--replica", help="replica name (default: the Slurm job id, else host-pid)")
    parser.add_argument(
        "--cache-states",
        type=int,
        default=DEFAULT_CACHE_STATES,
        help=f"pictures whose features are kept (default {DEFAULT_CACHE_STATES})",
    )
    parser.add_argument("--stats-every", type=float, default=60.0, help="seconds between log lines")
    args = parser.parse_args(argv)

    host = args.host or interface_address(args.interface)
    replica = args.replica or os.environ.get("SLURM_JOB_ID") or ""
    from .sam3_local import LocalSam3

    _log(f"loading SAM3 on {os.environ.get('CUDA_VISIBLE_DEVICES', 'the default GPU')}")
    began = time.monotonic()
    segmenter = LocalSam3(args.checkpoint, cache_states=args.cache_states)
    _warm_up(segmenter)
    _log(f"SAM3 loaded and warm in {time.monotonic() - began:.1f} s")
    service = Sam3Service(
        segmenter,
        host,
        args.port,
        replica=replica,
        model=Path(args.checkpoint or os.environ.get("SAM3_CHECKPOINT_PATH", "")).name,
        device=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    )
    service.start()
    address = service.address
    registered = None
    if args.register is not None:
        registered = register(args.register, service.replica, *address)
    _log(f"serving {address[0]}:{address[1]} as replica {service.replica}")

    stopping = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, lambda *_: stopping.set())
    last = service.describe()
    while not stopping.wait(args.stats_every):
        now = service.describe()
        rate = (now["requests"] - last["requests"]) / args.stats_every
        _log(
            f"{now['requests']} requests ({rate:.2f}/s), {now['errors']} errors, "
            f"{now['queued']} queued, queue p90 {now['queue_p90_s']}, "
            f"compute p50 {now['compute_p50_s']} p90 {now['compute_p90_s']}, "
            f"cache {now.get('cache_hits')} hits / {now.get('cache_misses')} misses"
        )
        last = now
    _log("stopping")
    if registered is not None:
        with contextlib.suppress(OSError):
            registered.unlink()
    service.stop()
    return 0


__all__ = ["Sam3Service", "interface_address", "register"]


if __name__ == "__main__":
    sys.exit(main())
