# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0


"""What the model of the episode running in this process has generated so far.

A runtime that sees each model response's usage as it arrives (``openai``, ``pi``) calls
:func:`start` when its episode starts and :func:`record` after every response.  sim-exam's
token clock reads it between two actions (``deploy.py``'s session): the model calls and output
tokens, reasoning included, that the agent spent before its next action.  The Codex runtime
reports usage only when its episode ends, so it never starts the meter and :func:`read` stays
``None``.  One episode runs per process (one policy server per episode).
"""

from __future__ import annotations

import threading

_lock = threading.Lock()
_counts: dict[str, int] | None = None


def start() -> None:
    """A new episode whose runtime reports every response."""

    global _counts
    with _lock:
        _counts = {"model_calls": 0, "output_tokens": 0}


def record(output_tokens: int) -> None:
    """One model response with ``output_tokens`` (reasoning included)."""

    with _lock:
        if _counts is not None:
            _counts["model_calls"] += 1
            _counts["output_tokens"] += max(0, int(output_tokens))


def read() -> dict[str, int] | None:
    """The episode's totals, or ``None`` when its runtime does not report them as it goes."""

    with _lock:
        return None if _counts is None else dict(_counts)


def stop() -> None:
    """No episode is metered (the server was reset)."""

    global _counts
    with _lock:
        _counts = None
