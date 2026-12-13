"""Run the episodes of a batch evaluation on one GPU.

    python3 -m scripts.eval.worker EVAL [--slots 2] [--url ws://HOST:PORT ...]
        [--max-episodes N] [--stagger 10] [--exclusive TASK,...]

EVAL is an evaluation directory made by ``scripts.eval.plan``. A worker runs
on the host's ``python3`` (standard library only, Python 3.9 or newer) from
the root of a checkout, normally inside a one-GPU Slurm job submitted by
``scripts.eval.submit``; any number of workers on any nodes share one EVAL.

A worker has ``--slots`` slots, each running one episode at a time on the
job's GPU. A slot

1. starts its own policy server when the plan has ``policy.server`` (one per
   slot: a served policy keeps the state of one episode), on a port that no
   other worker on the node uses, and waits until that port accepts a
   connection while the server process is alive. The server command has to
   stay in the foreground: the worker watches the process it started, takes
   the port as served only by a process of that command, and ends everything
   the command started. A plan without a server command needs one ``--url``
   per slot instead, each naming a server started elsewhere;
2. claims the next claimable episode (``state.claim_next``; the claim is an
   atomic ``mkdir``), unless the job's remaining time cannot hold that
   episode's wall limit;
3. runs the episode command for the plan's policy kind with the plan's
   ``runtime.python``, as the leader of its own session, with stdout and
   stderr in ``logs/<episode>.a<k>.log``;
4. ends it when it exceeds the wall limit (``wall_limit``), when its policy
   server died and it did not end by itself (``server_died``), or when the
   worker is told to stop (``interrupted``), and writes ``result.json`` for
   every claim it took, whatever happened;
5. restarts a dead server before the next claim, replaces a server whose
   episode had to be ended at its wall limit (whatever hung may be the
   server), and stops when nothing is claimable.

A plan whose server has a GPU of its own (``policy.server.gpu`` ``own``)
runs in a two-GPU job: the episodes get ``CUDA_VISIBLE_DEVICES`` set to the
first of the job's GPUs and the policy servers to the second, so the model
never shares memory with the simulation and the renderer. A worker that sees
fewer than two GPUs refuses such a plan.

``--exclusive`` names tasks whose episodes run alone on the GPU: while one of
them runs, the worker's other slots claim nothing, and a slot takes one of
them only when no other slot is busy. Slow episodes (tasks with long time
limits, or heavy scenes) then do not share the GPU and the CPUs with a second
episode.

Episode command, run with ``bash -c`` in ``runtime.code``::

    env -u SIM_EXAM_ASSETS SIM_EXAM_REPO=<code> [SIM_EXAM_SIF=...]
        [SIM_EXAM_RENDERER=...] [CUDA_VISIBLE_DEVICES=<first GPU> (server gpu own)]
        [SIM_EXAM_XPOLICYLAB=...] SIM_EXAM_DATA=<worker's temporary directory>
        WARP_CACHE_PATH=<this process's copy of ~/.cache/warp>
        [PYTHONPATH=<client_pythonpath>] <python> -m sim_exam <command> TASK
        --level L --seed S --variant V --split SPLIT --device cuda:0
        --output EVAL/episodes/<id>/a<k> <options of the kind>

    xpolicylab   xpolicylab ... --policy-name NAME --url ws://127.0.0.1:PORT
                 --action-type T --frequency F [--camera-size WxH]
                 --latency wall|zero|SECONDS|tokens:RATE,OVERHEAD
                 [--replan-after K] --align A
                 --inference local|remote --preview-period P
    policy       run ... --policy MODULE [--camera-size WxH]
    hold         hold ... --frequency F

The plan decides what an episode runs with: a ``runtime`` entry that is null
is removed from the environment (``env -u``) rather than inherited from the
job, and ``PYTHONPATH`` is the plan's ``client_pythonpath`` for an XPolicyLab
client or a policy module and unset for the hold baseline. The policy
server's command inherits the job's environment except ``SIM_EXAM_SIF``,
which is the plan's image (removed when null) as for the episodes, so a
server that enters a container image runs the same image, and
``CUDA_VISIBLE_DEVICES``, which is the job's second GPU when the server has
its own. Each episode process compiles Warp
kernels into its own copy of the kernel cache, because parallel compilation
into one cache on NFS corrupts it; the copies and the worker's cache
directory live in the node's temporary directory and are removed.

The worker rewrites ``workers/<id>/heartbeat.json`` every few seconds from
its main thread, which does nothing else, so a slot busy with an hour-long
episode cannot delay it. It logs to ``workers/<id>/worker.log`` and stdout.

SIGTERM, SIGINT and SIGHUP end the running episodes and servers (SIGTERM to
the process group, SIGKILL after a few seconds, then a sweep of whatever is
left in the session), record ``interrupted``, write a last heartbeat with
state ``done`` and exit with 128 + the signal number.

Exit status: 0 when the worker ran out of work (failed episodes are results,
not failures of the worker); 1 when the worker itself could not work: a
policy server could not be started or kept alive, a given ``--url`` did not
accept connections, the evaluation directory kept failing, or several
attempts in a row ended without a ``summary.json``; 2 for a bad command line
or an unreadable plan.

That last rule stops a node that cannot run episodes at all (they cannot
start, or crash) before it uses up the attempts of the plan. Attempts ended
at their wall limit or because the worker was told to stop say nothing about
the node and are left out of the row: they neither count nor break it. A
policy that always runs past its wall limit is therefore not stopped by the
worker; the plan's ``max_attempts`` bounds it, each episode running that many
times for its full wall limit and then ending as ``error`` with reason
``wall_limit``.
"""

import argparse
import os
import random
import select
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from urllib.parse import urlsplit

from . import state

HEARTBEAT_S = 5.0
"""The heartbeat is rewritten this often (the contract allows 15 s)."""
POLL_S = 0.2
"""How often a slot looks at its episode process."""
READY_POLL_S = 0.5
"""How often a slot tries the port of a server that is starting."""
IDLE_POLL_S = 5.0
"""How often a slot that waits for a retry to open up asks again."""
KILL_GRACE_S = 5.0
"""Between SIGTERM and SIGKILL when a child is stopped."""
SWEEP_PATIENCE_S = 2.0
"""What is left in a child's session gets this long before each signal."""
SERVER_GONE_GRACE_S = 30.0
"""An episode whose policy server died may still end by itself for this long."""
TIME_MARGIN_S = 120.0
"""Job time kept free behind an episode's wall limit (stopping, result, cleanup)."""
SQUEUE_PERIOD_S = 30.0
"""The job's remaining time is asked from Slurm at most this often."""
STOP_TIMEOUT_S = 25.0
"""After a signal the slots get this long; Slurm kills the job 30 s after SIGTERM."""
SERVER_START_TRIES = 3
"""A slot gives up after its policy server died this often in a row."""
FRUITLESS_LIMIT = 3
"""The worker stops after this many attempts in a row without a summary.json
(those ended at their wall limit or by a stop left out; see ``attempt_ended``)."""
URL_WAIT_S = 15.0
"""A server given with --url may take this long to accept a connection."""
WORK_CHECK_S = 30.0
"""How often a slot whose server is still starting asks whether work is left."""
CLAIM_TRIES = 5
"""A slot gives up after the evaluation directory failed this often in a row."""
PORT_FIRST, PORT_END = 20000, 32768
"""Policy servers get even ports from this range; see ``reserve_port``."""

COMMANDS = {"xpolicylab": "xpolicylab", "policy": "run", "hold": "hold"}
SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)


# -- command lines -------------------------------------------------------------------


def episode_command(spec, row, output, *, data, warp_cache, url=None, gpu=None):
    """The shell line that runs one planned episode into ``output``.

    ``data`` becomes ``SIM_EXAM_DATA`` (caches only: the episode itself goes
    to ``output``), ``warp_cache`` the process's own Warp kernel cache,
    ``url`` the policy server of an XPolicyLab episode, and ``gpu`` (when
    given) the episode's ``CUDA_VISIBLE_DEVICES``.
    """
    policy, runtime = spec["policy"], spec["runtime"]
    kind = policy["kind"]
    unset, assign = ["SIM_EXAM_ASSETS"], [("SIM_EXAM_REPO", runtime["code"])]
    for name, key in (
        ("SIM_EXAM_SIF", "sif"),
        ("SIM_EXAM_RENDERER", "renderer"),
        ("SIM_EXAM_XPOLICYLAB", "xpolicylab"),
    ):
        if runtime.get(key):
            assign.append((name, runtime[key]))
        else:
            unset.append(name)
    if gpu is not None:
        assign.append(("CUDA_VISIBLE_DEVICES", gpu))
    assign += [("SIM_EXAM_DATA", data), ("WARP_CACHE_PATH", warp_cache)]
    client = runtime.get("client_pythonpath") if kind != "hold" else None
    if client:
        assign.append(("PYTHONPATH", client))
    else:
        unset.append("PYTHONPATH")
    words = ["env"]
    for name in unset:
        words += ["-u", name]
    words += ["{}={}".format(name, value) for name, value in assign]
    words += [runtime["python"], "-m", "sim_exam", COMMANDS[kind], row["task"]]
    if not row.get("single_setting", False):
        words += ["--level", row["level"]]
    words += ["--seed", row["seed"]]
    words += ["--variant", row["variant"], "--split", spec["split"]]
    words += ["--device", "cuda:0", "--output", output]
    if kind == "xpolicylab":
        if not url:
            raise ValueError("an XPolicyLab episode needs its policy server's URL")
        words += ["--policy-name", policy["name"], "--url", url]
        words += ["--action-type", policy["action_type"]]
        words += ["--frequency", policy["frequency"]]
        if policy.get("camera_size"):
            words += ["--camera-size", policy["camera_size"]]
        clock = policy["clock"]
        latency = clock["latency"]
        if latency == "fixed":
            latency = clock["fixed_latency_s"]
        elif latency == "tokens":
            latency = "tokens:{:g},{:g}".format(
                clock["token_rate"], clock["call_overhead_s"]
            )
        words += ["--latency", latency]
        if clock["replan_after"] is not None:
            words += ["--replan-after", clock["replan_after"]]
        words += ["--align", clock["align"], "--inference", clock["inference"]]
        words += ["--preview-period", policy["preview_period_s"]]
        if policy["depth_calibration"]:
            words.append("--depth-calibration")
        if policy["timeout_scale"] != 1:
            words += ["--timeout-scale", policy["timeout_scale"]]
        if policy["start_pose"] != "scene":
            words += ["--start-pose", policy["start_pose"]]
    elif kind == "policy":
        words += ["--policy", policy["name"]]
        if policy.get("camera_size"):
            words += ["--camera-size", policy["camera_size"]]
    elif kind == "hold":
        words += ["--frequency", policy["frequency"]]
    return " ".join(shlex.quote(str(word)) for word in words)


def server_command(spec, directory, *, port, slot):
    """The plan's policy server line for one slot, placeholders filled in.

    ``{port} {slot} {code} {xpolicylab} {eval}`` are replaced as they stand:
    the line is the plan author's shell, quoting included. Any other braces
    are left alone.
    """
    runtime = spec["runtime"]
    values = {
        "port": port,
        "slot": slot,
        "code": runtime["code"],
        "xpolicylab": runtime.get("xpolicylab"),
        "eval": directory,
    }
    line = spec["policy"]["server"]["command"]
    for name, value in values.items():
        placeholder = "{" + name + "}"
        if placeholder not in line:
            continue
        if value is None:
            raise ValueError(
                "policy.server.command uses {} but runtime.{} is null".format(
                    placeholder, name
                )
            )
        line = line.replace(placeholder, str(value))
    return line


def server_environment(spec, gpu=None):
    """The job's environment with the plan's image: ``runtime.sif``, unset when null.

    ``gpu`` (when given) becomes the server's ``CUDA_VISIBLE_DEVICES``.
    """
    env = dict(os.environ)
    if spec["runtime"].get("sif"):
        env["SIM_EXAM_SIF"] = spec["runtime"]["sif"]
    else:
        env.pop("SIM_EXAM_SIF", None)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    return env


def placement(spec, visible):
    """``(episode GPU, server GPU)`` for the job's ``CUDA_VISIBLE_DEVICES`` text.

    ``(None, None)``, the job's environment unchanged, unless the plan gives
    the policy server a GPU of its own; then the first and the second visible
    GPU. ValueError when that plan sees fewer than two.
    """
    if state.job_gpus(spec) == 1:
        return None, None
    gpus = [gpu.strip() for gpu in (visible or "").split(",") if gpu.strip()]
    if len(gpus) < 2:
        raise ValueError(
            "this plan gives the policy server a GPU of its own "
            "(policy.server.gpu own) and needs two GPUs, but CUDA_VISIBLE_DEVICES "
            "is {!r}: submit it with scripts.eval.submit, which asks for "
            "two".format(visible or "")
        )
    return gpus[0], gpus[1]


def parse_time_left(text):
    """Seconds in Slurm's ``%L`` ("1-02:03:04", "59:58"); ``inf`` for UNLIMITED.

    None when the text is no time at all (INVALID, NOT_SET, an error message).
    """
    text = text.strip()
    if text.upper() == "UNLIMITED":
        return float("inf")
    days, _, clock = text.rpartition("-")
    try:
        numbers = [int(part) for part in clock.split(":")]
        days = int(days) if days else 0
    except ValueError:
        return None
    if not 1 <= len(numbers) <= 3 or days < 0 or min(numbers) < 0:
        return None
    numbers = [0] * (3 - len(numbers)) + numbers
    return float(((days * 24 + numbers[0]) * 60 + numbers[1]) * 60 + numbers[2])


def plan_problem(directory, error):
    """What to tell someone whose evaluation directory could not be read."""
    text = str(error)
    if not os.path.isfile(os.path.join(str(directory), "eval.json")):
        text += (
            "; a plan written on another node moments ago can take up to a "
            "minute to show up here (NFS)"
        )
    return text


def parse_url(url):
    """``(host, port)`` of a ``ws://`` or ``wss://`` policy server URL, else ValueError."""
    parts = urlsplit(url)
    if parts.scheme not in ("ws", "wss") or not parts.hostname:
        raise ValueError("{!r} is not a ws://HOST:PORT URL".format(url))
    return parts.hostname, parts.port or (443 if parts.scheme == "wss" else 80)


# -- child processes -----------------------------------------------------------------


def spawn(line, cwd, log, env=None):
    """Start ``bash -c line`` as the leader of a new session, output appended to ``log``.

    ``env`` replaces the inherited environment when given.

    The log starts with the line itself, the record of what the attempt ran.
    It is not a command to repeat verbatim: it runs in ``cwd`` and points at
    an output directory that now exists and at temporary directories the
    worker deletes (docs/batch-evaluation.md says what to change).
    """
    with open(str(log), "ab") as stream:
        stream.write(("$ " + line + "\n").encode("utf-8"))
        stream.flush()
        return subprocess.Popen(
            ["bash", "-c", line],
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
        )


def session_pids(leader):
    """Pids of the running processes whose session was started by ``leader``.

    Read from ``/proc``; empty where that does not exist. Zombies are left
    out: they hold no resources and their parent reaps them.
    """
    pids = []
    try:
        names = os.listdir("/proc")
    except OSError:
        return pids
    for name in names:
        if not name.isdigit():
            continue
        try:
            with open("/proc/{}/stat".format(name), "rb") as stream:
                # "pid (command) state ppid pgrp session ..."; the command may
                # hold spaces and brackets, so count from its last bracket.
                fields = stream.read().rsplit(b")", 1)[-1].split()
            if int(fields[3]) == leader and fields[0] != b"Z":
                pids.append(int(name))
        except (OSError, IndexError, ValueError):
            continue
    return pids


def _signal(send, target, signum):
    try:
        send(target, signum)
    except (ProcessLookupError, PermissionError):
        pass


def _session_empty(leader, timeout):
    deadline = time.monotonic() + timeout
    while session_pids(leader):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)
    return True


def end_process(process, grace=KILL_GRACE_S):
    """Stop a child made by ``spawn`` with everything it started; returns its exit code.

    The process group gets SIGTERM first, so that the image's runtime can
    unmount and clean up, and SIGKILL after ``grace``. Then the session is
    swept: the image's runtime keeps a helper (the FUSE mount of the image) in
    a process group of its own, which a killed group leaves behind. A child
    that already exited is only swept.
    """
    pid = process.pid
    if process.poll() is None:
        _signal(os.killpg, pid, signal.SIGTERM)
        try:
            process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            _signal(os.killpg, pid, signal.SIGKILL)
            try:
                process.wait(timeout=KILL_GRACE_S)
            except subprocess.TimeoutExpired:
                pass  # stuck in the kernel (NFS); nothing more can be done
    if not _session_empty(pid, SWEEP_PATIENCE_S):
        for signum in (signal.SIGTERM, signal.SIGKILL):
            for member in session_pids(pid):
                _signal(os.kill, member, signum)
            if _session_empty(pid, SWEEP_PATIENCE_S):
                break
    return process.poll()


def accepts(host, port, timeout=1.0):
    """Whether a TCP connection to ``host:port`` is accepted right now."""
    try:
        socket.create_connection((host, port), timeout=timeout).close()
    except OSError:
        return False
    return True


def listener_in_session(leader, port):
    """Whether a socket listening on TCP ``port`` belongs to ``leader``'s session.

    True when a process of the session holds such a socket, False when every
    process of the session could be looked at and none does, None when
    ``/proc`` does not tell (no listener listed for this network namespace,
    or a process that may not be inspected). The kernel lists the inode of
    every listening socket; the processes' descriptors name the same inodes.
    """
    sockets = set()
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(table) as stream:
                for line in stream:
                    # sl local remote state queues timer retransmit uid timeout inode
                    fields = line.split()
                    if len(fields) < 10 or fields[3] != "0A":
                        continue
                    if int(fields[1].rsplit(":", 1)[-1], 16) == port:
                        sockets.add("socket:[{}]".format(fields[9]))
        except (OSError, ValueError):
            continue
    if not sockets:
        return None
    hidden = False
    for pid in session_pids(leader):
        folder = "/proc/{}/fd".format(pid)
        try:
            names = os.listdir(folder)
        except FileNotFoundError:
            continue  # gone since it was listed
        except OSError:
            hidden = True
            continue
        for name in names:
            try:
                if os.readlink(os.path.join(folder, name)) in sockets:
                    return True
            except OSError:
                continue
    return None if hidden else False


def _port_range():
    """Even ports below the range the kernel hands out to outgoing connections."""
    end = PORT_END
    try:
        with open("/proc/sys/net/ipv4/ip_local_port_range") as stream:
            end = min(end, int(stream.read().split()[0]))
    except (OSError, ValueError, IndexError):
        pass
    return (PORT_FIRST, end) if end - PORT_FIRST >= 1000 else (PORT_FIRST, PORT_END)


def reserve_port():
    """``(port, guard)``: a free port for a policy server and what reserves it.

    The server binds the port itself, minutes after it was chosen (it loads
    its model first), so the port cannot be held for it. Workers on a node
    therefore agree through the kernel: a server may use the even port P only
    while its worker holds a socket bound to P + 1. Whoever fails to bind
    P + 1 picks another pair, so two workers never pick the same port, however
    close together they start. Keep ``guard`` open as long as the server
    lives. A program outside this agreement can still take P before the
    server binds it; then the server fails to bind, or the port answers
    without the server (``listener_in_session``), and the server is started
    again on another port.
    """
    first, end = _port_range()
    for _ in range(200):
        port = random.randrange(first, end - 1, 2)
        guard = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            guard.bind(("127.0.0.1", port + 1))
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as free:
                free.bind(("0.0.0.0", port))
        except OSError:
            guard.close()
            continue
        return port, guard
    raise OSError("no free port pair between {} and {}".format(first, end))


def tail(path, lines=6, limit=4000):
    """The last lines of a log file, indented for the worker's log."""
    try:
        with open(str(path), "rb") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - limit))
            text = stream.read().decode("utf-8", "replace")
    except OSError:
        return ""
    return "".join("\n    | " + line for line in text.splitlines()[-lines:])


# -- the job's remaining time --------------------------------------------------------


class JobClock:
    """Seconds until Slurm ends this job; no limit outside Slurm.

    ``squeue -h -j JOB -o %L`` is asked at most every ``SQUEUE_PERIOD_S``; in
    between, and when Slurm does not answer, the last answer counts down. A
    job that never got an answer uses ``SLURM_JOB_END_TIME``.
    """

    def __init__(self, job, log):
        self.job = job
        self._log = log
        self._lock = threading.Lock()
        self._deadline = None
        self._asked = None
        self._known = job is None
        if job is not None:
            try:
                end = float(os.environ.get("SLURM_JOB_END_TIME", ""))
                self._deadline = time.monotonic() + (end - time.time())
            except ValueError:
                pass

    def refresh(self):
        if self.job is None:
            return
        with self._lock:
            now = time.monotonic()
            if self._asked is not None and now - self._asked < SQUEUE_PERIOD_S:
                return
            self._asked = now
            try:
                answer = subprocess.run(
                    ["squeue", "-h", "-j", self.job, "-o", "%L"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    universal_newlines=True,
                    timeout=15,
                )
                left = (
                    parse_time_left(answer.stdout) if answer.returncode == 0 else None
                )
                problem = answer.stdout.strip()[:200] or "no output"
            except (OSError, subprocess.SubprocessError) as error:
                left, problem = None, "{}: {}".format(type(error).__name__, error)
            if left is not None:
                self._deadline = None if left == float("inf") else now + left
                self._known = True
            elif not self._known:
                self._known = True  # say it once
                self._log(
                    "cannot read the job's remaining time from squeue ({}); {}".format(
                        problem,
                        "using SLURM_JOB_END_TIME"
                        if self._deadline is not None
                        else "episodes may be cut off by the job's time limit",
                    )
                )

    def left_s(self):
        """Seconds left, or None when there is no limit."""
        deadline = self._deadline
        return None if deadline is None else max(0.0, deadline - time.monotonic())


# -- slots ---------------------------------------------------------------------------


class Slot:
    """One episode at a time, with its own policy server when the plan starts one."""

    def __init__(self, worker, index, url=None):
        self.worker = worker
        self.index = index
        self.url = url
        self.managed = url is None and worker.spec["policy"]["server"] is not None
        self.port = parse_url(url)[1] if url else None
        self.server = None
        self.server_state = "none"
        self.episode = None
        self.attempt = None
        self.task = None
        self.done = 0
        self.phase = "starting"
        self.failure = None
        self._guard = None
        self._deaths = 0
        self.thread = threading.Thread(
            target=self._main, name="slot-{}".format(index), daemon=True
        )

    def row(self):
        """This slot in the heartbeat."""
        server = self.server
        return {
            "slot": self.index,
            "port": self.port,
            "server": self.server_state,
            "server_pid": None if server is None else server.pid,
            "episode": self.episode,
            "attempt": self.attempt,
            "episodes_done": self.done,
        }

    def log(self, *parts):
        self.worker.log("slot {}:".format(self.index), *parts)

    def _fail(self, reason):
        self.failure = reason
        self.log("giving up:", reason)

    def _main(self):
        worker = self.worker
        try:
            if not worker.stop.wait(self.index * worker.stagger):
                self._loop()
        except Exception:
            self.failure = "internal error"
            self.log("internal error\n" + traceback.format_exc().rstrip())
        finally:
            try:
                # "dead" stays on show for a server this slot lost or gave up;
                # one that ended because the worker was told to stop did not die.
                dead = self.server_state == "dead" and not worker.stop.is_set()
                self._drop_server("dead" if dead else "none")
            finally:
                self.phase = "stopped"
                worker.wake()

    def _loop(self):
        worker = self.worker
        trouble = 0
        while not worker.stop.is_set():
            started = None
            try:
                if not self._server_ready():
                    return
                self.phase = "running"
                with worker.launching:
                    verdict, value = worker.next_claim(self)
                    if verdict == "claim":
                        started = self._launch(value)
            except (OSError, state.EvalError) as error:
                trouble += 1
                self.log(
                    "the evaluation directory failed ({}: {})".format(
                        type(error).__name__, error
                    )
                )
                if trouble >= CLAIM_TRIES:
                    self._fail("the evaluation directory keeps failing")
                    return
                worker.stop.wait(IDLE_POLL_S)
                continue
            trouble = 0
            if verdict == "stop":
                self.log("stops:", value)
                return
            if verdict == "wait":
                worker.stop.wait(min(value, IDLE_POLL_S))
            elif started is not None:
                self._finish(value, *started)

    # the policy server

    def _server_alive(self):
        return self.server is not None and self.server.poll() is None

    def _drop_server(self, final):
        """Stop the server process if there is one and release its port."""
        server, self.server = self.server, None
        if server is not None:
            end_process(server)
            self.worker.forget(server)
        if self._guard is not None:
            self._guard.close()
            self._guard = None
        if self.managed:
            self.port = None
        self.server_state = final if self.managed else "none"
        self.worker.wake()

    def _server_ready(self):
        """Have a policy server to talk to; False when this slot has to stop."""
        worker = self.worker
        if self.url is not None:
            return self._external_ready()
        if not self.managed:
            return True
        while not worker.stop.is_set():
            if self._server_alive():
                return True
            if worker.stop.is_set():
                break  # ended together with the worker, not by itself
            if self.server is not None:
                self._deaths += 1
                self.log(
                    "the policy server (pid {}) died with exit code {}{}".format(
                        self.server.pid,
                        self.server.returncode,
                        tail(worker.server_log(self.index)),
                    )
                )
                self._drop_server("dead")
            if self._deaths >= SERVER_START_TRIES:
                self._fail(
                    "the policy server died {} times in a row; see {}".format(
                        self._deaths, worker.server_log(self.index)
                    )
                )
                return False
            reason = worker.no_work()
            if reason is not None:
                self.log("starts no policy server:", reason)
                return False
            outcome = self._start_server()
            if outcome == "ready":
                return True
            if outcome == "died":
                self._deaths += 1
            elif outcome != "stopped":
                self._fail(outcome)
                return False
        return False

    def _start_server(self):
        """One try: ``ready``, ``died``, ``stopped``, or why it cannot be started."""
        worker = self.worker
        log = worker.server_log(self.index)
        try:
            self.port, self._guard = reserve_port()
            port = self.port
            line = server_command(
                worker.spec, worker.directory, port=port, slot=self.index
            )
            self.server = spawn(
                line,
                worker.spec["runtime"]["code"],
                log,
                env=server_environment(worker.spec, worker.server_gpu),
            )
        except (OSError, ValueError) as error:
            self._drop_server("dead")
            return "cannot start the policy server: {}".format(error)
        worker.register(self.server)
        self.server_state = "starting"
        worker.wake()
        timeout = worker.spec["policy"]["server"]["ready_timeout_s"]
        self.log(
            "policy server pid {} starting on port {} (up to {:g} s): {}".format(
                self.server.pid, port, timeout, line
            )
        )
        started = asked = time.monotonic()
        while True:
            if worker.stop.is_set():
                self._drop_server("none")
                return "stopped"
            if self.server.poll() is not None:
                self.log(
                    "the policy server exited with code {} before it was "
                    "ready{}".format(self.server.returncode, tail(log))
                )
                self._drop_server("dead")
                return "died"
            # The listener counts only while our server lives: a port that
            # answers after the server died belongs to somebody else.
            if accepts("127.0.0.1", port) and self.server.poll() is None:
                if listener_in_session(self.server.pid, port) is False:
                    # Taken between choosing it and the server binding it:
                    # episodes sent there would be run by somebody else's
                    # program and scored as this policy's.
                    self.log(
                        "port {} is answered by another program, not by the "
                        "policy server (pid {}); starting the server again on "
                        "another port".format(port, self.server.pid)
                    )
                    self._drop_server("dead")
                    return "died"
                self.server_state = "ready"
                worker.wake()
                self.log(
                    "policy server ready on port {} after {:.0f} s".format(
                        port, time.monotonic() - started
                    )
                )
                return "ready"
            now = time.monotonic()
            if now - started > timeout:
                self._drop_server("dead")
                return (
                    "the policy server did not accept a connection on port {} "
                    "within {:g} s; see {}{}".format(port, timeout, log, tail(log))
                )
            if now - asked > WORK_CHECK_S:
                # A model can take minutes to load; other workers may have
                # finished the plan meanwhile.
                asked = now
                try:
                    reason = worker.no_work()
                except (OSError, state.EvalError):
                    reason = None  # asked again in a while
                if reason is not None:
                    self.log("stops the starting policy server:", reason)
                    self._drop_server("none")
                    return "stopped"
            worker.stop.wait(READY_POLL_S)

    def _external_ready(self):
        """A server given with --url has to accept a connection before every claim."""
        worker = self.worker
        host, port = parse_url(self.url)
        deadline = time.monotonic() + URL_WAIT_S
        while not worker.stop.is_set():
            if accepts(host, port):
                return True
            if time.monotonic() >= deadline:
                self._fail(
                    "{} did not accept a connection within {:g} s".format(
                        self.url, URL_WAIT_S
                    )
                )
                return False
            worker.stop.wait(1.0)
        return False

    # one attempt

    def _launch(self, claim):
        """Start the claimed attempt's process; None when it could not be started."""
        worker = self.worker
        row, attempt = claim["row"], claim["attempt"]
        self.episode, self.attempt, self.task = row["id"], attempt, row["task"]
        worker.wake()
        warp_cache = worker.warp_cache()
        url = self.url
        if self.managed:
            url = "ws://127.0.0.1:{}".format(self.port)
        if worker.stop.is_set():
            # Told to stop while the claim was prepared: nothing is started.
            self._record(claim, None, 0.0, "interrupted", warp_cache)
            return None
        try:
            line = episode_command(
                worker.spec,
                row,
                claim["output"],
                data=worker.data,
                warp_cache=warp_cache,
                url=url,
                gpu=worker.episode_gpu,
            )
            process = spawn(line, worker.spec["runtime"]["code"], claim["log"])
        except Exception as error:  # the claim is taken: it must get its result
            self.log(
                "cannot start {} a{}: {}: {}".format(
                    row["id"], attempt, type(error).__name__, error
                )
            )
            self._record(claim, None, 0.0, "launch_failed", warp_cache)
            return None
        worker.launched(process)
        self.log(
            "start {} a{} (pid {}, wall limit {:.0f} s)".format(
                row["id"], attempt, process.pid, state.wall_limit_s(worker.spec, row)
            )
        )
        return process, warp_cache, time.monotonic()

    def _finish(self, claim, process, warp_cache, started):
        """Watch the attempt's process to its end and record how it ended."""
        code, reason = None, "interrupted"
        try:
            code, reason = self._watch(claim, process, started)
        finally:
            if process.poll() is None:
                code = end_process(process)
            self.worker.forget(process)
            self._record(claim, code, time.monotonic() - started, reason, warp_cache)

    def _watch(self, claim, process, started):
        """``(exit code, reason)`` once the process is gone; ends it when it has to."""
        worker = self.worker
        limit = state.wall_limit_s(worker.spec, claim["row"])
        name = "{} a{}".format(claim["row"]["id"], claim["attempt"])
        reason, server_gone = None, None
        while process.poll() is None:
            now = time.monotonic()
            if worker.stop.is_set():
                reason = "interrupted"
            elif now - started > limit:
                reason = "wall_limit"
                self.log("{} exceeded its wall limit of {:.0f} s".format(name, limit))
            elif self.managed and not self._server_alive():
                if server_gone is None:
                    server_gone = now
                    self.log(
                        "the policy server died while serving {}; the episode "
                        "gets {:g} s to end by itself".format(name, SERVER_GONE_GRACE_S)
                    )
                elif now - server_gone > SERVER_GONE_GRACE_S:
                    reason = "server_died"
            if reason is not None:
                return end_process(process), reason
            time.sleep(POLL_S)
        code = end_process(process)
        if code != 0:
            # A signal to the whole job reaches the episode before this thread
            # hears of it: give the main thread a moment to say so.
            if worker.stop.wait(0.3):
                reason = "interrupted"
            elif code in (126, 127):
                reason = "launch_failed"
            elif server_gone is not None or (self.managed and not self._server_alive()):
                reason = "server_died"
        return code, reason

    def _record(self, claim, code, wall_time_s, reason, warp_cache):
        """Write the attempt's result.json and tidy up after its process."""
        worker = self.worker
        row, attempt = claim["row"], claim["attempt"]
        shutil.rmtree(str(warp_cache), ignore_errors=True)
        summary = os.path.isfile(os.path.join(claim["output"], "summary.json"))
        for remaining in (2, 1, 0):
            try:
                state.write_result(
                    worker.directory,
                    row["id"],
                    attempt,
                    exit_code=code,
                    wall_time_s=round(wall_time_s, 3),
                    reason=reason,
                )
                break
            except FileExistsError:
                break
            except OSError as error:
                self.log(
                    "cannot write the result of {} a{}: {}".format(
                        row["id"], attempt, error
                    )
                )
                if remaining:
                    time.sleep(2.0)
        restart = reason == "wall_limit" and self.managed and self._server_alive()
        if self.managed and self._server_alive() and reason is None:
            self._deaths = 0
        self.log(
            "done {} a{}: exit {} after {:.1f} s{}{}".format(
                row["id"],
                attempt,
                code,
                wall_time_s,
                ", " + reason if reason else "",
                worker.outcome(row["id"], attempt),
            )
        )
        self.done += 1
        self.episode = self.attempt = self.task = None
        worker.attempt_ended(summary=summary, reason=reason)
        if restart:
            # Whatever made the episode hang may be the server: with the same
            # server the retry and every later episode could hang the same way.
            self.log(
                "replacing the policy server (pid {}) after an episode that "
                "had to be ended at its wall limit".format(self.server.pid)
            )
            self._drop_server("none")
        worker.wake()


# -- the worker ----------------------------------------------------------------------


class Worker:
    """The slots of one GPU, their heartbeat and their orderly end."""

    def __init__(
        self, directory, spec, *, slots, urls, max_episodes, stagger, exclusive=()
    ):
        self.directory = Path(directory)
        self.spec = spec
        self.exclusive = frozenset(exclusive)
        self.max_episodes = max_episodes
        self.stagger = stagger
        self.job = os.environ.get("SLURM_JOB_ID") or None
        self.host = state.short_hostname()
        self.id = state.worker_id(self.job, self.host)
        self.gpu = (
            os.environ.get("SLURM_JOB_GPUS")
            or os.environ.get("SLURM_STEP_GPUS")
            or os.environ.get("CUDA_VISIBLE_DEVICES")
            or None
        )
        # main() has checked that a plan whose server has its own GPU sees two.
        self.episode_gpu, self.server_gpu = placement(
            spec, os.environ.get("CUDA_VISIBLE_DEVICES")
        )
        self.partition = os.environ.get("SLURM_JOB_PARTITION") or None
        self.started_utc = state.utc_now()
        self.stop = threading.Event()
        self.launching = threading.Lock()
        # What wakes the main thread: a byte from a slot (wake) or from the
        # interpreter when a signal arrives (signal.set_wakeup_fd).
        self._wake_read, self._wake_write = os.pipe()
        os.set_blocking(self._wake_read, False)
        os.set_blocking(self._wake_write, False)
        self._lock = threading.Lock()
        self._signal = None
        self._children = set()
        self._claimed = 0
        self._last_launch = None
        self._fruitless = 0
        self._broken = False
        self._warp_caches = 0
        self._heartbeat_problem = None
        state.worker_dir(self.directory, self.id).mkdir(parents=True, exist_ok=True)
        self._log_stream = open(
            str(state.worker_log_path(self.directory, self.id)), "a", encoding="utf-8"
        )
        self._log_lock = threading.Lock()
        self.clock = JobClock(self.job, self.log)
        self.temporary = Path(
            tempfile.mkdtemp(prefix="sim-exam-eval-{}-".format(self.id))
        )
        self.data = self.temporary / "data"
        self.data.mkdir()
        self.slots = [
            Slot(self, index, urls[index] if urls else None) for index in range(slots)
        ]

    # shared by the slots

    def log(self, *parts):
        line = "{} {}\n".format(
            time.strftime("%Y-%m-%d %H:%M:%S"), " ".join(str(part) for part in parts)
        )
        with self._log_lock:
            for stream in (self._log_stream, sys.stdout):
                try:
                    stream.write(line)
                    stream.flush()
                except (OSError, ValueError):
                    pass

    def wake(self):
        """Something the heartbeat shows has changed."""
        try:
            os.write(self._wake_write, b"\0")
        except OSError:
            pass  # full: the main thread has plenty to wake up for

    def server_log(self, slot):
        return state.server_log_path(self.directory, self.id, slot)

    def register(self, process):
        with self._lock:
            self._children.add(process)

    def launched(self, process):
        self.register(process)
        self._last_launch = time.monotonic()

    def forget(self, process):
        with self._lock:
            self._children.discard(process)

    def warp_cache(self):
        """A fresh copy of the user's Warp kernel cache for one episode process."""
        with self._lock:
            self._warp_caches += 1
            target = self.temporary / "warp-{}".format(self._warp_caches)
        source = os.path.join(os.path.expanduser("~"), ".cache", "warp")
        try:
            shutil.copytree(source, str(target))
        except (OSError, shutil.Error) as error:
            # Whatever is missing from the copy is compiled again by the episode.
            try:
                os.makedirs(str(target), exist_ok=True)
            except OSError:
                pass
            if os.path.isdir(source):
                self.log("the copy of {} is incomplete: {}".format(source, error))
        return target

    def _accept(self):
        """What ``claim_next`` may hand out: episodes whose wall limit still fits."""
        left = self.clock.left_s()
        if left is None:
            return None
        budget, spec = left - TIME_MARGIN_S, self.spec
        return lambda row: state.wall_limit_s(spec, row) <= budget

    def _halted(self):
        """Why this worker claims nothing more, or None."""
        if self.stop.is_set():
            return "the worker was told to stop"
        if self._broken:
            return "{} attempts in a row ended without a summary.json".format(
                FRUITLESS_LIMIT
            )
        if self.max_episodes is not None and self._claimed >= self.max_episodes:
            return "--max-episodes {} is reached".format(self.max_episodes)
        return None

    def no_work(self):
        """Why there is nothing for this worker to run, or None when there is."""
        reason = self._halted()
        if reason is not None:
            return reason
        self.clock.refresh()
        accept = self._accept()
        rows = state.eval_status(self.directory)["episodes"]
        open_rows = [row for row in rows if row["status"] in state.CLAIMABLE]
        if any(accept is None or accept(row) for row in open_rows):
            return None
        if open_rows:
            return (
                "the job's remaining {:.0f} s cannot hold the wall limit of any of "
                "the {} claimable episodes (shortest: {:.0f} s plus {:.0f} s "
                "margin)".format(
                    self.clock.left_s() or 0.0,
                    len(open_rows),
                    min(state.wall_limit_s(self.spec, row) for row in open_rows),
                    TIME_MARGIN_S,
                )
            )
        running = sum(row["status"] == "running" for row in rows)
        return "nothing is claimable ({} of {} episodes running, {} final)".format(
            running, len(rows), len(rows) - running
        )

    def next_claim(self, slot):
        """``("claim", claim)``, ``("wait", seconds)`` or ``("stop", why)``.

        Called with ``launching`` held: one slot at a time, and no two episode
        processes of a worker start within ``stagger`` seconds, because they
        share the worker's cache directory.
        """
        reason = self._halted()
        if reason is not None:
            return "stop", reason
        if self._last_launch is not None:
            wait = self._last_launch + self.stagger - time.monotonic()
            if wait > 0 and self.stop.wait(wait):
                return "stop", self._halted()
        busy = [other.task for other in self.slots if other is not slot and other.task]
        if self.exclusive.intersection(busy):
            return "wait", IDLE_POLL_S  # an exclusive episode has the GPU
        self.clock.refresh()
        accept = fits = self._accept()
        if busy and self.exclusive:
            exclusive = self.exclusive

            def accept(row):
                return row["task"] not in exclusive and (fits is None or fits(row))

        claim = state.claim_next(
            self.directory,
            self.id,
            slot=slot.index,
            gpu=self.gpu,
            port=slot.port,
            job=self.job,
            host=self.host,
            accept=accept,
        )
        if claim is not None:
            self._claimed += 1
            return "claim", claim
        wait = state.retry_wait_s(self.directory, accept=accept)
        if wait is not None:
            return "wait", wait
        if accept is not fits and self.no_work() is None:
            return "wait", IDLE_POLL_S  # only exclusive episodes are left
        return "stop", self.no_work() or "another worker took the last episode"

    def outcome(self, episode, attempt):
        """How the evaluation counts an attempt that just ended, for the log."""
        try:
            row = state.episode_status(self.directory, episode)
        except Exception as error:
            return "; status unknown ({})".format(error)
        if row["attempt"] != attempt:
            return ""
        text = "; {}".format(row["attempt_status"])
        if row["Score"] is not None:
            text += " (Score {:.1f}, P {:.2f}, SR {})".format(
                row["Score"], row["P"], row["SR"]
            )
        if row["error"]:
            text += ": {}".format(row["error"])
        return text

    def attempt_ended(self, *, summary, reason):
        """Count the attempts in a row that ended without a summary.json.

        ``FRUITLESS_LIMIT`` of them stop the worker: the node or setup cannot
        run episodes. An attempt ended at its wall limit or by a stop
        (``wall_limit``, ``interrupted``) is left out, because the killed
        episode writes no summary whatever the node and a policy that is slow
        or stuck says nothing about it: it neither counts nor breaks the row.
        """
        if reason in ("wall_limit", "interrupted"):
            return
        with self._lock:
            self._fruitless = 0 if summary else self._fruitless + 1
            tripped = self._fruitless >= FRUITLESS_LIMIT and not self._broken
            if tripped:
                self._broken = True
        if tripped:
            self.log(
                "{} attempts in a row ended without a summary.json (not "
                "counting those ended at their wall limit): this node or setup "
                "cannot run episodes; the worker claims nothing "
                "more".format(FRUITLESS_LIMIT)
            )

    # the main thread

    def _state(self, final):
        if final:
            return "done"
        if self._halted() is not None:
            return "draining"
        if any(slot.phase == "running" for slot in self.slots):
            return "running"
        return "starting"

    def _beat(self, final=False):
        left = self.clock.left_s()
        heartbeat = {
            "worker": self.id,
            "job": self.job or "local",
            "host": self.host,
            "pid": os.getpid(),
            "gpu": self.gpu,
            "partition": self.partition,
            "started_utc": self.started_utc,
            "state": self._state(final),
            "left_s": None if left is None else int(left),
            "slots": [slot.row() for slot in self.slots],
        }
        try:
            state.write_heartbeat(self.directory, heartbeat)
            problem = None
        except OSError as error:
            problem = "{}: {}".format(type(error).__name__, error)
        if problem != self._heartbeat_problem:
            self._heartbeat_problem = problem
            self.log(
                "heartbeat written again"
                if problem is None
                else "cannot write the heartbeat: " + problem
            )

    def _on_signal(self, signum, frame):
        # Nothing but this assignment: the handler runs in the middle of
        # whatever the main thread is doing and would wait forever for a lock
        # that thread holds (the log's, an Event's). The main thread is woken
        # through the wakeup descriptor and tells the slots.
        if self._signal is None:
            self._signal = signum

    def _pause(self, seconds):
        """Wait until something changed (``wake``, a signal) or ``seconds`` passed."""
        try:
            select.select([self._wake_read], [], [], seconds)
            while os.read(self._wake_read, 4096):
                pass
        except OSError:
            pass  # drained (BlockingIOError)

    def _stopping(self):
        """Pass a received signal on to the slots; whether one was received."""
        if self._signal is None:
            return False
        if not self.stop.is_set():
            self.stop.set()
            self.log(
                "received {}: ending the running episodes and servers".format(
                    signal.Signals(self._signal).name
                )
            )
            # Every child is asked to end at once; its slot then waits for it,
            # ends what does not go and records how the attempt ended.
            with self._lock:
                children = list(self._children)
            for process in children:
                if process.poll() is None:
                    _signal(os.killpg, process.pid, signal.SIGTERM)
        return True

    def run(self):
        """Work until there is nothing left to do; returns the exit status."""
        signal.set_wakeup_fd(self._wake_write, warn_on_full_buffer=False)
        for signum in SIGNALS:
            # A signal the caller had ignored (nohup) stays ignored.
            if signal.getsignal(signum) is not signal.SIG_IGN:
                signal.signal(signum, self._on_signal)
        policy = self.spec["policy"]
        self.clock.refresh()
        left = self.clock.left_s()
        self.log(
            "worker {} on {} (gpu {}, {}): {} slot(s) for {} [{} {}], {}".format(
                self.id,
                self.host,
                self.gpu,
                "job {} in {}".format(self.job, self.partition)
                if self.job
                else "no Slurm job",
                len(self.slots),
                self.directory,
                policy["kind"],
                policy["id"],
                "no time limit" if left is None else "{:.0f} s left".format(left),
            )
        )
        if self.server_gpu is not None:
            self.log(
                "episodes see GPU {} and the policy servers GPU {} "
                "(policy.server.gpu own)".format(self.episode_gpu, self.server_gpu)
            )
        self._beat()
        self._stopping()
        for slot in self.slots:
            slot.thread.start()
        deadline = None
        try:
            while any(slot.thread.is_alive() for slot in self.slots):
                self._pause(HEARTBEAT_S)
                if self._stopping() and deadline is None:
                    deadline = time.monotonic() + STOP_TIMEOUT_S
                self._beat()
                if deadline is not None and time.monotonic() > deadline:
                    self.log("the slots did not stop in time")
                    break
        finally:
            with self._lock:
                children = list(self._children)
            for process in children:
                end_process(process)
            shutil.rmtree(str(self.temporary), ignore_errors=True)
            self._beat(final=True)
        failures = [
            "slot {}: {}".format(slot.index, slot.failure)
            for slot in self.slots
            if slot.failure
        ]
        if self._broken:
            failures.append("attempts kept ending without a summary.json")
        done = sum(slot.done for slot in self.slots)
        if self._signal is not None:
            status = 128 + self._signal
        else:
            status = 1 if failures else 0
        self.log(
            "worker ends with status {} after {} attempt(s){}{}".format(
                status,
                done,
                "; " + "; ".join(failures) if failures else "",
                self._counts(),
            )
        )
        self._log_stream.close()
        return status

    def _counts(self):
        try:
            counts = state.eval_status(self.directory, episodes=False)["counts"]
        except Exception:
            return ""
        return "; evaluation: " + ", ".join(
            "{} {}".format(counts[key], key)
            for key in ("planned", "valid", "error", "running", "retry", "pending")
        )


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python3 -m scripts.eval.worker",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("eval", type=Path, help="evaluation directory")
    parser.add_argument(
        "--slots",
        type=int,
        help="episodes run at the same time on the GPU (default 2, 1 for a plan "
        "charging the measured wall time of a policy computing next to the "
        "simulation, or one per --url)",
    )
    parser.add_argument(
        "--url",
        action="append",
        default=[],
        metavar="ws://HOST:PORT",
        help="a policy server started elsewhere, one per slot; for plans "
        "without a server command",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        metavar="N",
        help="claim at most N attempts, then stop",
    )
    parser.add_argument(
        "--stagger",
        type=float,
        default=10.0,
        metavar="SECONDS",
        help="pause between the starts of two slots and of two episode "
        "processes (default 10)",
    )
    parser.add_argument(
        "--exclusive",
        default="",
        metavar="TASK,...",
        help="tasks whose episodes run alone on the GPU (comma separated)",
    )
    args = parser.parse_args(argv)
    directory = Path(os.path.abspath(str(args.eval)))
    try:
        spec = state.load_spec(directory)
    except state.EvalError as error:
        parser.error(plan_problem(directory, error))
    policy, runtime = spec["policy"], spec["runtime"]
    urls = args.url
    if urls:
        if policy["kind"] != "xpolicylab":
            parser.error(
                "--url is for XPolicyLab policies; this plan evaluates {}".format(
                    policy["kind"]
                )
            )
        if policy["server"] is not None:
            parser.error(
                "this plan starts its own policy servers (policy.server.command); "
                "--url is for plans without one"
            )
        try:
            for url in urls:
                parse_url(url)
        except ValueError as error:
            parser.error("--url: {}".format(error))
        if len(set(urls)) != len(urls):
            parser.error("every slot needs a policy server of its own: --url repeats")
        if args.slots is not None and args.slots != len(urls):
            parser.error(
                "--slots {} needs {} --url, got {}".format(
                    args.slots, args.slots, len(urls)
                )
            )
    elif policy["kind"] == "xpolicylab" and policy["server"] is None:
        parser.error(
            "this plan starts no policy server (policy.server is null): give one "
            "--url per slot"
        )
    limit = state.slot_limit(spec)
    default = 2 if limit is None else limit
    slots = len(urls) if urls else (default if args.slots is None else args.slots)
    if slots < 1:
        parser.error("--slots must be at least 1")
    if limit is not None and slots > limit:
        parser.error(
            "this plan charges the measured wall time of a policy computing "
            "next to the simulation (inference local), so its episodes run one "
            "per GPU (--slots 1): a second one would slow the policy down. A "
            "policy that computes elsewhere is planned with --inference remote"
        )
    if args.max_episodes is not None and args.max_episodes < 1:
        parser.error("--max-episodes must be at least 1")
    if not args.stagger >= 0:
        parser.error("--stagger must not be negative")
    exclusive = [task for task in args.exclusive.split(",") if task]
    unknown = sorted(set(exclusive) - {row["task"] for row in spec["episodes"]})
    if unknown:
        parser.error(
            "--exclusive names tasks this plan does not run: {}".format(
                ", ".join(unknown)
            )
        )
    if not (
        os.path.isfile(runtime["python"]) and os.access(runtime["python"], os.X_OK)
    ):
        parser.error(
            "runtime.python {} is not an executable file on {}".format(
                runtime["python"], state.short_hostname()
            )
        )
    if not os.path.isdir(runtime["code"]):
        parser.error(
            "runtime.code {} is not a directory on {}".format(
                runtime["code"], state.short_hostname()
            )
        )
    if runtime["sif"] is not None and not os.path.isfile(runtime["sif"]):
        parser.error(
            "runtime.sif {} is not a file on {}".format(
                runtime["sif"], state.short_hostname()
            )
        )
    if policy["server"] is not None:
        try:
            server_command(spec, directory, port=0, slot=0)
            placement(spec, os.environ.get("CUDA_VISIBLE_DEVICES"))
        except ValueError as error:
            parser.error(str(error))
    worker = Worker(
        directory,
        spec,
        slots=slots,
        urls=urls,
        max_episodes=args.max_episodes,
        exclusive=exclusive,
        stagger=args.stagger,
    )
    return worker.run()


if __name__ == "__main__":
    sys.exit(main())
