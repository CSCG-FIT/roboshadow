"""The virtual clock: a policy's time is simulated time, whatever the simulation's speed."""

import contextlib
import dataclasses
import gc
import threading
import time

import numpy as np
import pytest

from sim_exam.episodes.scheduler import INFERENCES, Clock, Scheduler
from sim_exam.episodes.xpolicylab import StandardSession

W = "wait"


class Episode:
    """A recorder stand-in: ``limit`` steps of ``1 / frequency`` seconds.

    Each step takes ``step_wall`` seconds of real time (the simulation's
    cost); ``fail_at`` is a step whose execution raises.
    """

    action_mode = "joint"

    def __init__(self, limit, frequency=10, *, step_wall=0.0, fail_at=None):
        self.limit = limit
        self.frequency = frequency
        self.step_s = 1 / frequency
        self.step_wall, self.fail_at = step_wall, fail_at
        self.actions, self.steps, self.observed, self.inferences = [], [], [], []

    @property
    def finished(self):
        return len(self.actions) >= self.limit

    def observe(self):
        self.observed.append(len(self.actions))
        return {"step": len(self.actions)}

    def act(self, values, *, source="policy", chunk=None):
        assert not self.finished
        if len(self.actions) == self.fail_at:
            raise RuntimeError("the simulation failed")
        time.sleep(self.step_wall)
        self.actions.append(values[0])
        self.steps.append(W if source == "wait" else tuple(chunk))

    def record_inference(self, row):
        self.inferences.append(dict(row))


class Timer:
    """Wall time that passes only inside the policy's calls."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class Session:
    """A policy that takes ``latency`` per request and ``obs_latency`` per observation."""

    def __init__(self, timer, *, chunk=4, latency=0.0, obs_latency=0.0):
        self.timer, self.chunk = timer, chunk
        self.latency, self.obs_latency = latency, obs_latency
        self.calls, self.requests = [], 0

    def send_obs(self, message):
        self.calls.append(("obs", message["step"]))
        self.timer.now += self.obs_latency

    def request_chunk(self):
        self.calls.append(("request", None))
        self.timer.now += self.latency
        n, self.requests = self.requests, self.requests + 1
        return [100 * n + index for index in range(self.chunk)]


class SlowSession(Session):
    """A policy computing elsewhere: a request takes ``wall`` seconds of real time.

    The timer moves on in slices while the request runs and stops exactly
    ``latency`` after it started, so a request measures the same ``L``
    whether the simulation runs on meanwhile or not. The first request takes
    ``first_wall``. Request ``fail_at`` raises ``raises``; ``retries[n]`` is
    what request ``n`` says it retried. Two threads using it at once fail.
    """

    SLICES = 8

    def __init__(
        self,
        timer,
        *,
        wall,
        first_wall=None,
        fail_at=None,
        raises=None,
        retries=None,
        **options,
    ):
        super().__init__(timer, **options)
        self.wall = wall
        self.first_wall = wall if first_wall is None else first_wall
        self.fail_at, self.raises, self.answers = fail_at, raises, retries or {}
        self.retries = None
        self.lock, self.users, self.threads = threading.Lock(), 0, set()
        self.collecting = set()

    @contextlib.contextmanager
    def _used(self):
        with self.lock:
            self.users += 1
            busy = self.users > 1
        try:
            assert not busy, "two threads use the session at once"
            yield
        finally:
            with self.lock:
                self.users -= 1

    def send_obs(self, message):
        with self._used():
            self.collecting.add(gc.isenabled())
            super().send_obs(message)

    def request_chunk(self):
        with self._used():
            self.threads.add(threading.current_thread().name)
            self.collecting.add(gc.isenabled())
            self.calls.append(("request", None))
            n, self.requests = self.requests, self.requests + 1
            wall = self.first_wall if n == 0 else self.wall
            start = self.timer.now
            for index in range(1, self.SLICES + 1):
                time.sleep(wall / self.SLICES)
                self.timer.now = start + self.latency * index / self.SLICES
            self.timer.now = start + self.latency
            self.retries = self.answers.get(n)
            if n == self.fail_at:
                raise self.raises
            return [100 * n + index for index in range(self.chunk)]


def scheduler_for(episode, session, clock):
    return Scheduler(
        episode,
        clock,
        message=lambda observation: observation,
        command=lambda action: np.full(14, float(action)),
        timer=session.timer,
    )


def scheduled(episode, session, clock):
    scheduler = scheduler_for(episode, session, clock)
    scheduler.run(session)
    return scheduler.close()


def requests_in_flight():
    return [t for t in threading.enumerate() if t.name == "policy-request"]


def test_a_request_takes_its_wall_time_in_simulated_time():
    # Asked at 0.4 s, the policy answers 0.4 s later: the robot, out of
    # actions, waits until 0.8 s, and the new chunk starts there.
    episode = Episode(12)
    session = Session(Timer(), latency=0.4)
    summary = scheduled(episode, session, Clock("wall"))
    assert episode.steps == [
        *((0, index) for index in range(4)),
        W,
        W,
        W,
        W,
        *((1, index) for index in range(4)),
    ]
    # A wait repeats the last command.
    assert episode.actions[4:8] == [3.0] * 4
    # An observation before every request and after every chosen action;
    # none while the policy computes.
    assert session.calls == [
        ("obs", 0),
        ("request", None),
        *(("obs", step) for step in (1, 2, 3, 4)),
        ("request", None),
        *(("obs", step) for step in (9, 10, 11)),
    ]
    first, second = episode.inferences
    # The first request is free: it loads and compiles.
    assert first["charged_s"] == 0 and first["latency_s"] == pytest.approx(0.4)
    assert (first["ready_step"], first["executed"], first["unexecuted"]) == (0, 4, 0)
    assert second["step"] == 4 and second["t"] == pytest.approx(0.4)
    assert second["start_s"] == pytest.approx(0.4)
    assert second["ready_s"] == pytest.approx(0.8)
    assert (second["ready_step"], second["delivered_step"]) == (8, 8)
    assert (second["executed"], second["skipped"], second["unexecuted"]) == (4, 0, 0)
    assert summary["inferences"] == 2 and summary["first_latency_s"] == 0.4
    assert summary["latency_s"]["median"] == pytest.approx(0.4)
    assert summary["charged_s"] == pytest.approx(0.4)
    assert summary["wait_steps"] == 4 and summary["wait_s"] == pytest.approx(0.4)
    assert summary["busy_boundaries"] == 3
    assert summary["unexecuted_actions"] == 0
    assert (summary["latency"], summary["replan_after"], summary["align"]) == (
        "wall",
        None,
        "start",
    )


@pytest.mark.parametrize(
    ("align", "expected"),
    [
        # The robot kept moving while chunk 1 was computed from step 2's
        # observation: it delivers at step 5, where its action 3 is due.
        (None, [(0, 0), (0, 1), (0, 2), (0, 3), W, (1, 3), W, W, W, (2, 3)]),
        (
            "start",
            [(0, 0), (0, 1), (0, 2), (0, 3), W, (1, 0), (1, 1), (1, 2), (1, 3), W],
        ),
    ],
    ids=["time", "start"],
)
def test_a_policy_that_replans_early_computes_while_the_robot_moves(align, expected):
    episode = Episode(10)
    session = Session(Timer(), latency=0.25)
    summary = scheduled(episode, session, Clock("wall", replan_after=2, align=align))
    assert episode.steps == expected
    # Asked at step 2 (0.2 s), ready at 0.45 s: the first boundary after is 5.
    assert episode.inferences[1]["ready_step"] == 5
    assert summary["align"] == ("time" if align is None else "start")
    if align is None:
        assert [row["skipped"] for row in episode.inferences] == [0, 3, 3]
        # Chunk 2 is still current when the episode ends; nothing is lost.
        assert summary["unexecuted_actions"] == 0


def test_a_policy_busy_with_an_observation_misses_the_next_ones():
    # Sending an observation takes 0.15 s, longer than a 0.1 s step.
    episode = Episode(8)
    session = Session(Timer(), obs_latency=0.15)
    summary = scheduled(episode, session, Clock("wall"))
    assert session.calls == [
        ("obs", 0),
        ("request", None),
        ("obs", 1),
        # Busy at step 2 (free at 0.25 s), free again at step 3.
        ("obs", 3),
        # Busy at step 4; at step 5 it is sent the observation it asks with.
        ("obs", 5),
        ("request", None),
    ]
    assert episode.steps == [(0, 0), (0, 1), (0, 2), (0, 3), W, W, W, (1, 0)]
    assert summary["obs_latency_s"]["median"] == pytest.approx(0.15)
    assert summary["charged_s"] == pytest.approx(0.45)


def test_a_fixed_latency_ignores_the_hardware():
    episode = Episode(9)
    session = Session(Timer(), latency=0.05, obs_latency=0.02)
    summary = scheduled(episode, session, Clock("fixed", 0.3))
    # Every request but the first costs 0.3 s; observations are free.
    assert episode.steps == [*((0, i) for i in range(4)), W, W, W, (1, 0), (1, 1)]
    assert episode.inferences[1]["latency_s"] == pytest.approx(0.05)
    assert episode.inferences[1]["charged_s"] == 0.3
    assert summary["latency"] == "fixed" and summary["fixed_latency_s"] == 0.3
    assert summary["charged_s"] == pytest.approx(0.3)


class Reporting(SlowSession):
    """A session that reports one model call and 10 output tokens per request."""

    def request_chunk(self):
        actions = super().request_chunk()
        self.usage = {"model_calls": 1, "output_tokens": 10}
        return actions


TOKENS = Clock("tokens", token_rate=50.0, call_overhead_s=0.1)


@pytest.mark.parametrize("inference", INFERENCES)
def test_a_token_clock_charges_what_the_model_generated(inference):
    # 0.1 s per call plus 10 tokens at 50 per second: 0.3 s per request,
    # whatever the request took (5 s of measured time here), so the episode
    # is the fixed-latency one; remote inference cannot overlap it.
    clock = dataclasses.replace(TOKENS, inference=inference)
    episode = Episode(9)
    session = Reporting(Timer(), latency=5.0, obs_latency=0.02, wall=0)
    summary = scheduled(episode, session, clock)
    assert episode.steps == [*((0, i) for i in range(4)), W, W, W, (1, 0), (1, 1)]
    row = episode.inferences[1]
    assert row["charged_s"] == pytest.approx(0.3) and row["latency_s"] == 5.0
    assert (row["model_calls"], row["output_tokens"]) == (1, 10)
    assert summary["token_rate"] == 50 and summary["call_overhead_s"] == 0.1
    assert summary["charged_s"] == pytest.approx(0.3)
    assert summary["overlapped_steps"] == 0
    # A session that does not report its usage cannot run on it.
    with pytest.raises(ValueError, match="usage"):
        scheduled(Episode(9), Session(Timer()), clock)


def test_zero_latency_is_the_paused_clock():
    episode = Episode(9)
    session = Session(Timer(), latency=5.0, obs_latency=1.0)
    summary = scheduled(episode, session, Clock("zero"))
    assert episode.steps == [
        *((0, i) for i in range(4)),
        *((1, i) for i in range(4)),
        (2, 0),
    ]
    assert summary["wait_steps"] == 0 and summary["charged_s"] == 0
    assert summary["latency_s"]["median"] == pytest.approx(5.0)


def test_an_episode_that_ends_while_the_robot_waits_keeps_the_request():
    episode = Episode(6)
    summary = scheduled(episode, Session(Timer(), latency=0.4), Clock("wall"))
    assert episode.steps == [*((0, i) for i in range(4)), W, W]
    pending = episode.inferences[-1]
    assert pending["delivered_step"] is None and pending["executed"] == 0
    assert pending["unexecuted"] == 4 and summary["unexecuted_actions"] == 4


def test_clock_settings_are_checked():
    assert Clock.parse_latency("wall") == ("wall", None)
    assert Clock.parse_latency("zero") == ("zero", None)
    assert Clock.parse_latency("0.25") == ("fixed", 0.25)
    assert Clock.parse_latency("tokens:50,2") == ("tokens", None)
    assert Clock.parse_tokens("tokens:50,2") == (50.0, 2.0)
    assert Clock.parse_tokens("wall") == (None, None)
    for text in ["fast", "-1", "nan", "inf", "tokens:50", "tokens:a,b"]:
        with pytest.raises(ValueError):
            Clock.parse_latency(text)
    for options in [
        {"inference": "cloud"},
        {"latency": "paused"},
        {"latency": "fixed"},
        {"latency": "wall", "fixed_latency_s": 0.1},
        {"replan_after": 0},
        {"replan_after": True},
        {"align": "end"},
        {"latency": "tokens"},
        {"latency": "tokens", "token_rate": 0, "call_overhead_s": 2},
        {"latency": "tokens", "token_rate": 50, "call_overhead_s": -1},
        {"latency": "wall", "token_rate": 50},
    ]:
        with pytest.raises(ValueError):
            Clock(**options)
    assert Clock().alignment == "start" and Clock(replan_after=3).alignment == "time"
    assert Clock(replan_after=3, align="start").alignment == "start"
    # Only a policy computing elsewhere is answered while the simulation runs.
    assert not Clock().overlap and Clock(inference="remote").overlap
    assert Clock(inference="remote").describe()["inference"] == "remote"


def run_both(clock, make_episode, make_session):
    """The same calls with the policy computed next to the simulation and elsewhere."""
    runs = {}
    for inference in INFERENCES:
        episode, session = make_episode(), make_session()
        started = time.perf_counter()
        summary = scheduled(
            episode, session, dataclasses.replace(clock, inference=inference)
        )
        wall = time.perf_counter() - started
        assert not requests_in_flight()
        runs[inference] = episode, session, summary, wall
    return runs["local"], runs["remote"]


@pytest.mark.parametrize(
    "clock",
    [Clock("wall"), Clock("wall", replan_after=2), Clock("fixed", 0.25)],
    ids=["wall", "replan", "fixed"],
)
@pytest.mark.parametrize(
    "step_wall", [0.0, 0.03], ids=["fast-simulation", "slow-simulation"]
)
def test_remote_inference_changes_nothing_but_the_wall_time(clock, step_wall):
    # A request answers 0.25 s of simulated time after it was made, in 0.06 s
    # of real time; a step takes no time (the simulation catches up with the
    # call and waits for it) or 0.03 s (it falls behind).
    local, remote = run_both(
        clock,
        lambda: Episode(14, step_wall=step_wall),
        lambda: SlowSession(Timer(), latency=0.25, obs_latency=0.01, wall=0.06),
    )
    (episode, session, summary, _), (twin, twin_session, twin_summary, _) = (
        local,
        remote,
    )
    # Every action, its source and chunk, every observation and every call
    # are those of the paused simulation, and so is every row.
    assert twin.steps == episode.steps and twin.actions == episode.actions
    assert twin.observed == episode.observed
    assert twin_session.calls == session.calls
    assert twin.inferences == episode.inferences
    assert W in episode.steps
    # The requests ran in their own thread, while steps were executed.
    assert session.threads == {"MainThread"}
    assert twin_session.threads == {"policy-request"}
    assert summary["overlapped_steps"] == 0 and twin_summary["overlapped_steps"] > 0
    # No garbage collection is charged to the policy, and it resumes after.
    assert session.collecting == twin_session.collecting == {False}
    assert gc.isenabled()
    assert (summary["inference"], twin_summary["inference"]) == ("local", "remote")
    same = {"inference", "overlapped_steps"}
    assert {k: v for k, v in twin_summary.items() if k not in same} == {
        k: v for k, v in summary.items() if k not in same
    }


def test_remote_inference_simulates_while_the_policy_computes():
    # The policy takes 0.4 s of real time for 0.4 s of simulated time and the
    # simulation steps in real time: the robot's four wait steps per request
    # run while the request is answered.
    local, remote = run_both(
        Clock("wall"),
        lambda: Episode(14, step_wall=0.1),
        lambda: SlowSession(Timer(), chunk=2, latency=0.4, wall=0.4, first_wall=0),
    )
    assert local[0].steps == remote[0].steps
    assert local[0].steps.count(W) == 8 and remote[2]["overlapped_steps"] >= 4
    # About 2.2 s without overlap, 1.4 s with it.
    assert remote[3] < 0.8 * local[3]


def test_a_request_that_fails_in_its_thread_is_the_episodes_error():
    class ProviderDown(BaseException):
        pass

    for step_wall in (0.0, 0.05):
        episode = Episode(20, step_wall=step_wall)
        session = SlowSession(
            Timer(), latency=0.4, wall=0.1, fail_at=1, raises=ProviderDown("down")
        )
        scheduler = scheduler_for(episode, session, Clock(inference="remote"))
        with pytest.raises(ProviderDown, match="down"):
            scheduler.run(session)
        assert not requests_in_flight() and not scheduler.calling
        # The robot ran on while the request was made, nothing further.
        assert episode.steps[:4] == [(0, index) for index in range(4)]
        assert set(episode.steps[4:]) <= {W} and len(episode.steps) <= 8
        assert [row["inference"] for row in episode.inferences] == []
        scheduler.close()
        assert [row["inference"] for row in episode.inferences] == [0]


def test_an_episode_that_fails_while_a_request_is_answered_keeps_the_answer():
    # The simulation fails at step 5, while the request made at step 4 is
    # answered: the error is the simulation's, and the answer is recorded as
    # it is when the request is made with the simulation paused.
    local, remote = (
        (Episode(12, fail_at=5), SlowSession(Timer(), latency=0.4, wall=0.1))
        for _ in INFERENCES
    )
    for (episode, session), inference in zip((local, remote), INFERENCES):
        scheduler = scheduler_for(episode, session, Clock(inference=inference))
        with pytest.raises(RuntimeError, match="simulation failed"):
            scheduler.run(session)
        assert not requests_in_flight()
        scheduler.close()
    assert remote[0].steps == local[0].steps == [*((0, i) for i in range(4)), W]
    assert remote[0].inferences == local[0].inferences
    assert local[0].inferences[1]["delivered_step"] is None


def test_a_session_may_say_how_often_a_request_was_retried():
    session = SlowSession(Timer(), latency=0.4, wall=0.02, retries={1: 2, 2: 0})
    episode = Episode(16)
    scheduled(episode, session, Clock(inference="remote"))
    assert [row["retries"] for row in episode.inferences] == [None, 2, 0]
    # A count that is no count is an error, as a malformed chunk is.
    session = SlowSession(Timer(), wall=0, retries={0: -1})
    with pytest.raises(ValueError, match="retries"):
        scheduled(Episode(4), session, Clock(inference="remote"))
    plain = Episode(8)
    scheduled(plain, Session(Timer()), Clock())
    assert {row["retries"] for row in plain.inferences} == {None}


def test_the_scheduler_needs_absolute_targets_to_wait_on():
    episode = Episode(3)
    episode.action_mode = "delta_tcp"
    with pytest.raises(ValueError, match="absolute"):
        Scheduler(episode, Clock(), message=dict, command=float)


# XPolicyLab's reference loops (xpolicylab/XPolicyLab/policy/demo_policy/deploy.py,
# upstream f6e309e), which StandardSession replaces; comments removed.
def eval_one_episode(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    while not TASK_ENV.is_episode_end():
        obs = TASK_ENV.get_obs()
        model_client.call(func_name="update_obs", obs=obs)
        actions = model_client.call(func_name="get_action")
        for action_idx, action in enumerate(actions):
            TASK_ENV.take_action(action)
            if TASK_ENV.is_episode_end() or action_idx + 1 == len(actions):
                break
            obs = TASK_ENV.get_obs()
            model_client.call(func_name="update_obs", obs=obs)


def eval_one_episode_batch(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    while not TASK_ENV.is_episode_end():
        env_idx_list = TASK_ENV.get_running_env_idx_list()
        obs_list = TASK_ENV.get_obs_batch(env_idx_list)
        model_client.call(func_name="update_obs_batch", obs=obs_list)
        actions = model_client.call(func_name="get_action_batch", obs=env_idx_list)
        chunk_size = len(actions[0])
        for action_idx in range(chunk_size):
            current_action_list = [env_actions[action_idx] for env_actions in actions]
            TASK_ENV.take_action_batch(current_action_list, env_idx_list)
            if TASK_ENV.is_episode_end() or action_idx + 1 == chunk_size:
                break
            running = set(TASK_ENV.get_running_env_idx_list())
            active_batch_idx = [
                i for i, env_idx in enumerate(env_idx_list) if env_idx in running
            ]
            actions = [actions[i] for i in active_batch_idx]
            env_idx_list = [env_idx_list[i] for i in active_batch_idx]
            model_client.call(
                func_name="update_obs_batch", obs=TASK_ENV.get_obs_batch(env_idx_list)
            )


class ModelClient:
    """A server stand-in answering chunks of three numbered actions."""

    def __init__(self):
        self.calls, self.requests = [], 0

    def call(self, func_name, obs=None):
        self.calls.append((func_name, obs))
        if func_name.startswith("get_action"):
            chunk = [10 * self.requests + index for index in range(3)]
            self.requests += 1
            return [chunk] if func_name.endswith("batch") else chunk
        return None


class LoopEnvironment:
    """The ``TASK_ENV`` surface the reference loops use."""

    def __init__(self, episode):
        self.episode = episode

    def get_obs(self):
        return self.episode.observe()

    def get_obs_batch(self, env_idx_list):
        return [self.get_obs() for _ in env_idx_list]

    def take_action(self, action):
        self.episode.act(np.full(14, float(action)), chunk=(0, 0))

    def take_action_batch(self, actions, env_idx_list):
        self.take_action(actions[0])

    def is_episode_end(self):
        return self.episode.finished

    def get_running_env_idx_list(self):
        return [] if self.episode.finished else [0]


@pytest.mark.parametrize("batch", [False, True], ids=["single", "batch"])
def test_zero_latency_makes_the_reference_loops_calls(batch):
    loop = eval_one_episode_batch if batch else eval_one_episode
    reference, client = Episode(8), ModelClient()
    loop(LoopEnvironment(reference), client)

    episode, session_client = Episode(8), ModelClient()
    session = StandardSession(session_client, batch=batch)
    session.begin()
    scheduler = Scheduler(
        episode,
        Clock("zero"),
        message=lambda observation: observation,
        command=lambda action: np.full(14, float(action)),
    )
    scheduler.run(session)
    assert session_client.calls == client.calls
    assert episode.actions == reference.actions
    assert episode.observed == reference.observed
