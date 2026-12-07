"""Drive a policy episode on a virtual clock: the policy's time is simulated time.

The simulation cannot run in real time, so a policy must not gain from it
being slow, nor lose from it being fast. The scheduler keeps one time axis,
the simulated time, and places on it every call the policy takes:

1. A call made at the control boundary ``t`` (a multiple of ``1 / frequency``)
   starts at ``s = max(t, m)``, where ``m`` is when the policy finished its
   previous call: the policy does one thing at a time. While the call runs
   the simulation is paused, so its wall time ``L`` is measured cleanly; the
   policy is then busy until ``m = s + L``.
2. The actions a request returns are available from ``s + L`` and start at the
   first boundary at or after it. Until then the robot executes what it
   already has; with nothing left it repeats its last command (a ``wait``
   step: joint or pose targets held, the world moving on).
3. A call carries the observation of the boundary it is made at, never a
   later one.
4. The first request of an episode (and the observation sent before it) is
   free: its time covers loading and compiling, not thinking.

``L`` is the measured wall time (``latency="wall"``), zero (``"zero"``: the
simulation waits for the policy, the old paused clock), a fixed time per
request (``"fixed"``, observations free) for runs that must not depend on
the hardware, or the time a model at a nominal speed would take for what the
session reports it generated (``"tokens"``: ``call_overhead_s`` per model call
plus output tokens, reasoning included, at ``token_rate`` per second;
observations free). A ``"tokens"`` session sets ``usage`` after every
``request_chunk()`` to ``{"model_calls": n, "output_tokens": k}`` for that
request; the result then depends neither on the hardware nor on how fast the
model's API answered.

When to ask for new actions is ``replan_after``: ``None`` asks when the
current chunk is used up (a synchronous policy: the robot waits while it
thinks), ``k`` asks once ``k`` actions of the current chunk have run, so the
next chunk is computed while the robot keeps moving. A new chunk replaces
what is left of the old one; with ``align="start"`` it runs from its first
action, with ``align="time"`` the actions planned for boundaries that have
already passed are skipped (the default when ``replan_after`` is set, where
the robot moved on while the chunk was computed).

The policy is sent the observation after every action it chose (not after
``wait`` steps), when it is free at that boundary, and always before a
request. A policy cannot compute while the simulation steps, which is what
makes its time measurable: with ``inference="local"`` everything runs in one
thread, the simulation paused during every call.

With ``inference="remote"`` the policy computes elsewhere (an API, another
machine), so the simulation cannot slow it down, and it runs on while a
request is answered (*overlap*): ``request_chunk()`` runs in a thread of its
own, and the simulation executes the boundaries that the answer cannot change
whatever ``L`` turns out to be. ``L`` is at least the wall time ``e`` the call
has taken so far, so a boundary before ``s + charge(e)`` is neither the one
the chunk is delivered at nor one where the policy is free: the robot
executes what it already has or waits, exactly as it would without overlap.
At the first boundary that the answer could change, the simulation waits for
it. Nothing is executed ahead and rolled back, so actions, observations,
deliveries and ``inferences.jsonl`` are those of the same calls without
overlap; only the episode's wall time is shorter. ``"tokens"`` has no such
lower bound (a slow API may still be charged little), so with it the
simulation waits for every answer: remote inference changes nothing there. Observations are still sent
with the simulation paused, and the session is only ever used by one thread
at a time.

While the policy's time is measured, in either mode, the interpreter does no
automatic garbage collection and switches threads every 0.5 ms: a collection
of a long episode's trace would otherwise be charged to a request answered
while it runs (``_undisturbed``).

A *session* is the policy's side: ``begin()``, ``send_obs(message)``,
``request_chunk()`` (a sequence of actions) and ``end()``; the caller begins
and ends it, the scheduler only sends observations and requests. A session
that retries a request (an HTTP 429, a timeout) may set ``retries`` to how
often its last ``request_chunk()`` retried; the time those retries took is
part of ``L``.

Every request is a row of the episode's ``inferences.jsonl`` (written when
its chunk is replaced or the episode ends): the step and simulated time it
was made at, the measured ``obs_latency_s`` of the observation sent just
before it and ``latency_s`` of the request, the session's ``retries`` (null
when it does not say), its ``model_calls`` and ``output_tokens`` (null unless
it reports ``usage``), ``start_s``, ``charged_s`` and ``ready_s`` on the
simulated time axis, ``ready_step`` and ``delivered_step``, and how many of
its ``actions`` were ``skipped``, ``executed`` and left ``unexecuted``.
"""

import gc
import math
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

LATENCIES = ("wall", "zero", "fixed", "tokens")
ALIGNS = ("start", "time")
INFERENCES = ("local", "remote")
# Simulated times within this of a boundary are on it.
EPS_S = 1e-9
# Wall seconds the simulation waits at most before it looks again whether a
# request in flight lets it execute the next boundary.
POLL_S = 0.05
# The interpreter's switch interval while the policy's time is measured: a
# thread that has its answer waits at most this long for the GIL.
SWITCH_S = 0.0005


def _undisturbed():
    """Keep the evaluator out of the policy's measured time; returns the undo.

    No automatic garbage collection: a full collection over the episode's
    trace (millions of objects late in an episode) holds the GIL for 0.05 to
    0.15 s, and a request answered meanwhile would be charged for it (seen
    with overlap on the GPU). And a short switch interval, so that the thread
    whose call has returned takes its timer reading without waiting long for
    a simulation that holds the GIL. Collection resumes after the call.
    """
    enabled, switch = gc.isenabled(), sys.getswitchinterval()
    gc.disable()
    sys.setswitchinterval(min(switch, SWITCH_S))

    def undo():
        sys.setswitchinterval(switch)
        if enabled:
            gc.enable()

    return undo


@dataclass(frozen=True)
class Clock:
    """How the policy's calls are charged and when it is asked for actions."""

    latency: str = "wall"
    fixed_latency_s: float | None = None
    replan_after: int | None = None
    align: str | None = None
    inference: str = "local"
    token_rate: float | None = None
    call_overhead_s: float | None = None

    def __post_init__(self):
        if self.latency not in LATENCIES:
            raise ValueError(f"latency must be one of {', '.join(LATENCIES)}")
        if self.latency == "fixed":
            if not (
                isinstance(self.fixed_latency_s, (int, float))
                and math.isfinite(self.fixed_latency_s)
                and self.fixed_latency_s >= 0
            ):
                raise ValueError("a fixed latency needs fixed_latency_s >= 0")
        elif self.fixed_latency_s is not None:
            raise ValueError("fixed_latency_s is only for latency='fixed'")
        if self.latency == "tokens":
            if not (_number(self.token_rate) and self.token_rate > 0):
                raise ValueError("a token clock needs token_rate > 0")
            if not (_number(self.call_overhead_s) and self.call_overhead_s >= 0):
                raise ValueError("a token clock needs call_overhead_s >= 0")
        elif self.token_rate is not None or self.call_overhead_s is not None:
            raise ValueError("token_rate and call_overhead_s are only for 'tokens'")
        if self.replan_after is not None and not (
            isinstance(self.replan_after, int)
            and not isinstance(self.replan_after, bool)
            and self.replan_after >= 1
        ):
            raise ValueError("replan_after must be a positive integer or None")
        if self.align is not None and self.align not in ALIGNS:
            raise ValueError(f"align must be one of {', '.join(ALIGNS)}")
        if self.inference not in INFERENCES:
            raise ValueError(f"inference must be one of {', '.join(INFERENCES)}")

    @classmethod
    def parse_latency(cls, text):
        """``(latency, fixed_latency_s)`` of ``wall``, ``zero`` or a number of seconds.

        ``tokens:RATE,OVERHEAD`` (``tokens:50,2``: 50 output tokens per second,
        2 s per model call) is the token clock; its two numbers are
        ``parse_tokens``'s.
        """
        if text in ("wall", "zero"):
            return text, None
        if text.startswith("tokens:"):
            cls.parse_tokens(text)
            return "tokens", None
        try:
            seconds = float(text)
        except ValueError:
            raise ValueError(
                f"latency must be wall, zero or seconds, not {text!r}"
            ) from None
        if not (math.isfinite(seconds) and seconds >= 0):
            raise ValueError("a fixed latency must be a number of seconds >= 0")
        return "fixed", seconds

    @staticmethod
    def parse_tokens(text):
        """``(token_rate, call_overhead_s)`` of ``tokens:RATE,OVERHEAD``; None otherwise."""
        if not text.startswith("tokens:"):
            return None, None
        try:
            rate, overhead = (float(part) for part in text[len("tokens:") :].split(","))
        except ValueError:
            raise ValueError(
                f"a token clock is tokens:RATE,OVERHEAD (e.g. tokens:50,2), not {text!r}"
            ) from None
        return rate, overhead

    @property
    def alignment(self):
        """``align``, or its default: ``start`` for a synchronous policy, else ``time``."""
        if self.align is not None:
            return self.align
        return "start" if self.replan_after is None else "time"

    @property
    def overlap(self):
        """Whether the simulation runs on while a request is answered (remote inference)."""
        return self.inference == "remote"

    def charge(self, measured_s, call, usage=None):
        """Simulated seconds a ``call`` (``"obs"`` or ``"request"``) takes.

        ``usage`` is what a token clock charges a request for; without it (a
        request still in flight) the token clock charges nothing, its lower
        bound.
        """
        if self.latency == "wall":
            return measured_s
        if self.latency == "fixed" and call == "request":
            return self.fixed_latency_s
        if self.latency == "tokens" and call == "request" and usage is not None:
            return (
                usage["model_calls"] * self.call_overhead_s
                + usage["output_tokens"] / self.token_rate
            )
        return 0.0

    def describe(self):
        return {
            "latency": self.latency,
            "fixed_latency_s": self.fixed_latency_s,
            "replan_after": self.replan_after,
            "align": self.alignment,
            "inference": self.inference,
            "token_rate": self.token_rate,
            "call_overhead_s": self.call_overhead_s,
        }


def _number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _usage(usage):
    """A session's ``usage`` checked: None, or model calls and output tokens."""
    if usage is None:
        return None
    if not isinstance(usage, dict) or not all(
        isinstance(usage.get(key), int)
        and not isinstance(usage.get(key), bool)
        and usage[key] >= 0
        for key in ("model_calls", "output_tokens")
    ):
        raise ValueError(
            "A session's usage must be None or {model_calls, output_tokens} "
            "integers >= 0"
        )
    return {key: usage[key] for key in ("model_calls", "output_tokens")}


def _stats(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {"median": None, "p90": None, "max": None}
    return {
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "max": float(values.max()),
    }


class _Call:
    """A ``request_chunk()`` in flight in a thread of its own.

    ``started`` is taken before the thread starts. ``elapsed()`` and the
    final reading of ``measured`` hold one lock, so a wall time read while
    the call runs never exceeds the ``measured`` time it ends with (the timer
    being monotonic).
    """

    def __init__(self, ask, timer, *, step, start_s, obs_latency_s):
        self.step, self.start_s, self.obs_latency_s = step, start_s, obs_latency_s
        self.timer = timer
        self.lock = threading.Lock()
        self.done = threading.Event()
        self.answer = self.error = self.measured = None
        self.started = timer()
        self.thread = threading.Thread(
            target=self._run, args=(ask,), name="policy-request", daemon=True
        )
        self.thread.start()

    def _run(self, ask):
        try:
            self.answer = ask()
        except BaseException as error:  # handed to the episode's thread
            self.error = error
        finally:
            with self.lock:
                self.measured = self.timer() - self.started
                self.done.set()

    def elapsed(self):
        """Wall seconds the call has run so far, None once it has ended."""
        with self.lock:
            return None if self.done.is_set() else self.timer() - self.started


class Scheduler:
    """Run one ``PolicyEpisode`` with a policy session on a virtual clock.

    ``message(observation)`` turns ``episode.observe()`` into what the session
    sends; ``command(action)`` turns one returned action into the episode's
    14-D command. ``timer`` measures wall time (seconds); with overlap it is
    also read from the request's thread.
    """

    def __init__(self, episode, clock, *, message, command, timer=None):
        if episode.action_mode not in ("joint", "tcp"):
            raise ValueError(
                "A wait step repeats the last command, so the scheduler needs "
                "absolute targets (action mode joint or tcp)"
            )
        self.episode = episode
        self.session = None
        self.clock = clock
        self.message = message
        self.command = command
        self.timer = time.perf_counter if timer is None else timer
        self.step_s = episode.step_s
        # When the policy is free again (simulated seconds).
        self.free_at = 0.0
        self.queue = deque()
        self.chunk = None  # the row of the chunk being executed
        self.pending = None  # (row, commands) of the request answered, not delivered
        self.flight = None  # the request being answered (overlap only)
        self.undo = None  # ends _undisturbed() of the request in flight
        self.last = None
        self.last_source = None
        self.observed_step = None
        self.rows = []
        self.first_latency_s = None
        self.latencies_s = []
        self.obs_latencies_s = []
        self.charged_s = 0.0
        self.wait_steps = 0
        self.busy_boundaries = 0
        self.overlapped_steps = 0

    @property
    def free(self):
        return self.flight is None and self.free_at <= self.time + EPS_S

    @property
    def calling(self):
        """A request is still being answered: nobody else may use the session."""
        return self.flight is not None and not self.flight.done.is_set()

    @property
    def step(self):
        return len(self.episode.actions)

    @property
    def time(self):
        return self.step * self.step_s

    def _timed(self, call, *args):
        undo = _undisturbed()
        try:
            start = self.timer()
            result = call(*args)
            return result, self.timer() - start
        finally:
            undo()

    def _charge(self, measured_s, call, usage=None):
        # The first request and the observation before it are free.
        charged = 0.0 if not self.rows else self.clock.charge(measured_s, call, usage)
        self.charged_s += charged
        return charged

    def _send_obs(self):
        # The message is built before the call is timed: observing, rendering
        # and converting are the simulation's time, not the policy's.
        message = self.message(self.episode.observe())
        _, measured = self._timed(self.session.send_obs, message)
        charged = self._charge(measured, "obs")
        if self.rows:
            self.obs_latencies_s.append(measured)
        self.free_at = max(self.free_at, self.time) + charged
        self.observed_step = self.step
        return measured

    def _due(self):
        if self.pending is not None or self.flight is not None:
            return False
        if not self.queue:
            return True
        after = self.clock.replan_after
        return after is not None and self.chunk["executed"] >= after

    def _ask(self):
        actions = self.session.request_chunk()
        return (
            actions,
            getattr(self.session, "retries", None),
            getattr(self.session, "usage", None),
        )

    def _request(self, obs_latency_s):
        start_s = max(self.free_at, self.time)
        if self.clock.overlap:
            self.undo = _undisturbed()
            try:
                self.flight = _Call(
                    self._ask,
                    self.timer,
                    step=self.step,
                    start_s=start_s,
                    obs_latency_s=obs_latency_s,
                )
            except BaseException:
                self.undo()
                raise
            return
        answer, measured = self._timed(self._ask)
        self._answered(answer, measured, self.step, start_s, obs_latency_s)

    def _answered(self, answer, measured, step, start_s, obs_latency_s):
        """Record the answer to the request made at ``step`` as the pending chunk."""
        actions, retries, usage = answer
        if isinstance(actions, (str, bytes, dict)) or not hasattr(actions, "__len__"):
            raise ValueError("A request must return a sequence of actions")
        if not len(actions):
            raise ValueError("The policy returned no actions")
        if retries is not None and (
            isinstance(retries, bool) or not isinstance(retries, int) or retries < 0
        ):
            raise ValueError("A session's retries must be None or an integer >= 0")
        usage = _usage(usage)
        if usage is None and self.clock.latency == "tokens":
            raise ValueError(
                "latency 'tokens' needs a session that reports its usage "
                "(model_calls, output_tokens) after every request"
            )
        commands = [np.asarray(self.command(action), dtype=float) for action in actions]
        charged = self._charge(measured, "request", usage)
        if self.rows:
            self.latencies_s.append(measured)
        else:
            self.first_latency_s = measured
        ready_s = start_s + charged
        self.free_at = ready_s
        row = {
            "inference": len(self.rows),
            "step": step,
            "t": round(step * self.step_s, 9),
            "obs_latency_s": obs_latency_s,
            "start_s": start_s,
            "latency_s": measured,
            "retries": retries,
            "model_calls": None if usage is None else usage["model_calls"],
            "output_tokens": None if usage is None else usage["output_tokens"],
            "charged_s": charged,
            "ready_s": ready_s,
            "ready_step": max(step, math.ceil(ready_s / self.step_s - EPS_S)),
            "actions": len(commands),
            "delivered_step": None,
            "skipped": 0,
            "executed": 0,
            "unexecuted": len(commands),
        }
        self.rows.append(row)
        self.pending = (row, commands)

    def _grounded(self):
        """The request in flight, which has ended, as no longer in flight."""
        flight, self.flight = self.flight, None
        self.undo()
        return flight

    def _land(self):
        """Take the answer of the request in flight (already done); raise its error."""
        flight = self._grounded()
        if flight.error is not None:
            raise flight.error
        self._answered(
            flight.answer,
            flight.measured,
            flight.step,
            flight.start_s,
            flight.obs_latency_s,
        )

    def _unchanged(self, flight, elapsed):
        """Whether the answer cannot change this boundary, ``elapsed`` wall seconds in.

        ``L`` is at least ``elapsed``, so the chunk is ready at the earliest at
        ``start_s + charge(elapsed)``. Once that is past this boundary, the
        chunk is not delivered here (``ready_step`` as ``_answered`` computes
        it) and the policy is still busy (``free``), whatever ``L`` turns out
        to be.
        """
        earliest = flight.start_s
        if self.rows:  # the first request is free
            earliest += self.clock.charge(elapsed, "request")
        return earliest > self.time + EPS_S and (
            math.ceil(earliest / self.step_s - EPS_S) > self.step
        )

    def _wait(self):
        """Return when this boundary can be executed with the request in flight, if any."""
        while self.flight is not None:
            flight = self.flight
            elapsed = flight.elapsed()
            if elapsed is None:
                self._land()
                return
            if self._unchanged(flight, elapsed):
                return
            # A wall charge grows with the call: look again when it may have
            # passed this boundary, or when the answer comes.
            pause = POLL_S
            if self.rows and self.clock.latency == "wall":
                needed = max(self.time + EPS_S, (self.step + EPS_S) * self.step_s)
                pause = min(POLL_S, max(needed - flight.start_s - elapsed, 0) + 1e-6)
            flight.done.wait(pause)

    def _settle(self, *, keep_error):
        """Wait for the request in flight; its answer is recorded but never executed."""
        if self.flight is None:
            return
        self.flight.thread.join()
        if keep_error:
            self._land()
            return
        # The error the episode already ends with stays the one reported; an
        # answer that came is recorded as it would have been without overlap.
        if self.flight.error is not None:
            self._grounded()
            return
        try:
            self._land()
        except Exception:
            pass

    def _deliver(self):
        if self.pending is None or self.pending[0]["ready_step"] > self.step:
            return
        row, commands = self.pending
        self.pending = None
        skipped = 0
        if self.clock.alignment == "time":
            skipped = min(len(commands), self.step - row["step"])
        if self.chunk is not None:
            self._retire(self.chunk)
        row["delivered_step"], row["skipped"] = self.step, skipped
        self.chunk = row
        self.queue = deque(
            (index, command)
            for index, command in enumerate(commands)
            if index >= skipped
        )

    def _retire(self, row):
        row["unexecuted"] = row["actions"] - row["skipped"] - row["executed"]
        self.episode.record_inference(row)

    def _execute(self):
        self.overlapped_steps += self.flight is not None
        if self.queue:
            index, command = self.queue.popleft()
            self.chunk["executed"] += 1
            self.last, self.last_source = command, "policy"
            self.episode.act(
                command, source="policy", chunk=[self.chunk["inference"], index]
            )
            return
        if self.last is None:
            raise RuntimeError("The policy has not given a command to wait on")
        self.wait_steps += 1
        self.last_source = "wait"
        self.episode.act(self.last, source="wait")

    def run(self, session):
        """Run until the scorer ends the episode with ``session`` (already begun).

        Returns with no request in flight. An episode that ends while one is
        answered waits for the answer, records it like a chunk that was never
        delivered and raises the call's error, if it failed; when the episode
        fails first, its own error is raised once the call is over.
        """
        self.session = session
        try:
            while not self.episode.finished:
                self._wait()
                self._deliver()
                if self.free:
                    obs_latency_s = None
                    if self.step == 0 or self.last_source == "policy":
                        obs_latency_s = self._send_obs()
                    if self._due():
                        if self.observed_step != self.step:
                            obs_latency_s = self._send_obs()
                        self._request(obs_latency_s)
                        self._wait()
                        self._deliver()
                else:
                    self.busy_boundaries += 1
                self._execute()
        except BaseException:
            self._settle(keep_error=False)
            raise
        self._settle(keep_error=True)

    def close(self):
        """Record the chunks still held and return the clock summary."""
        for row in (self.chunk, self.pending and self.pending[0]):
            if row is not None:
                self._retire(row)
        self.chunk = self.pending = None
        return self.summary()

    def summary(self):
        return {
            **self.clock.describe(),
            "inferences": len(self.rows),
            "first_latency_s": self.first_latency_s,
            "latency_s": _stats(self.latencies_s),
            "obs_latency_s": _stats(self.obs_latencies_s),
            "charged_s": self.charged_s,
            "wait_steps": self.wait_steps,
            "wait_s": self.wait_steps * self.step_s,
            "busy_boundaries": self.busy_boundaries,
            "overlapped_steps": self.overlapped_steps,
            "unexecuted_actions": sum(row["unexecuted"] for row in self.rows),
        }
