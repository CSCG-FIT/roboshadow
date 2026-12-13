"""Batch evaluation worker and Slurm submission, against stand-ins for the simulator and the policy server.

Nothing here simulates: ``runtime.python`` is a script that records how it was
called and then plays an episode's end (a ``summary.json``, a crash, a hang),
and the plan's server command is a script that listens on its port. The worker
itself runs as it does in a job, as ``python -m scripts.eval.worker``.
"""

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from scripts.eval import state, worker
from tests.eval_fixtures import EvalFixture, make_spec

REPO = Path(__file__).resolve().parents[2]
CLAIM_KEYS = {
    "episode",
    "attempt",
    "worker",
    "job",
    "host",
    "slot",
    "gpu",
    "port",
    "claimed_utc",
}
RESULT_KEYS = {"exit_code", "wall_time_s", "finished_utc", "reason"}
HEARTBEAT_KEYS = {
    "worker",
    "job",
    "host",
    "pid",
    "gpu",
    "partition",
    "started_utc",
    "updated_utc",
    "state",
    "left_s",
    "slots",
}
SLOT_KEYS = {
    "slot",
    "port",
    "server",
    "server_pid",
    "episode",
    "attempt",
    "episodes_done",
}
TRACKED = (
    "SIM_EXAM_REPO",
    "SIM_EXAM_ASSETS",
    "SIM_EXAM_SIF",
    "SIM_EXAM_RENDERER",
    "SIM_EXAM_XPOLICYLAB",
    "SIM_EXAM_DATA",
    "WARP_CACHE_PATH",
    "PYTHONPATH",
    "CUDA_VISIBLE_DEVICES",
)

# What ``<python> -m sim_exam <command> TASK ... --output DIR ...`` does is
# decided by script.json: {"<episode id>" or "*": [act of attempt 1, 2, ...]}.
FAKE_PYTHON = r"""#!@PYTHON@
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

lab = Path(__file__).resolve().parent.parent
argv = sys.argv[1:]
output = Path(argv[argv.index("--output") + 1])
episode, attempt = output.parent.name, int(output.name[1:])
script = json.loads((lab / "script.json").read_text())
acts = script.get(episode) or script["*"]
act = acts[min(attempt, len(acts)) - 1]
warp = os.environ.get("WARP_CACHE_PATH", "")
children = []
if act == "hang":
    children.append(subprocess.Popen(["sleep", "600"]).pid)
if act == "stubborn":
    # Deaf to SIGTERM, with a helper in a process group of its own: what a
    # container runtime leaves behind when only its group is killed.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    children.append(subprocess.Popen(["sleep", "600"], preexec_fn=os.setpgrp).pid)
call = {
    "episode": episode,
    "attempt": attempt,
    "act": act,
    "argv": argv,
    "cwd": os.getcwd(),
    "pid": os.getpid(),
    "children": children,
    "time": time.time(),
    "env": {name: os.environ.get(name) for name in @TRACKED@},
    "warp_cache": sorted(os.listdir(warp)) if os.path.isdir(warp) else None,
    "data_is_dir": os.path.isdir(os.environ.get("SIM_EXAM_DATA", "")),
}
with open(lab / "calls.jsonl", "a") as rows:
    rows.write(json.dumps(call) + "\n")
if act == "meet":  # only together with another running episode
    deadline = time.time() + 30
    while len((lab / "calls.jsonl").read_text().splitlines()) < 2:
        if time.time() > deadline:
            sys.exit("nobody came")
        time.sleep(0.05)
    act = "success"
if act == "nap":
    time.sleep(0.3)
    act = "success"
if act == "linger":  # long enough to overlap, and says when it ended
    time.sleep(1.0)
    with open(lab / "ends.jsonl", "a") as rows:
        rows.write(json.dumps({"episode": episode, "time": time.time()}) + "\n")
    act = "success"
if act.startswith("kill-server"):
    port = int(argv[argv.index("--url") + 1].rsplit(":", 1)[1])
    socket.create_connection(("127.0.0.1", port)).sendall(b"die")
    if act == "kill-server-exit":
        time.sleep(0.5)
        sys.exit("ConnectionClosedError: the policy server went away")
    act = "hang"
if act in ("hang", "stubborn"):
    time.sleep(600)
if act == "crash":
    sys.exit("RuntimeError: Warp CUDA error 2: out of memory")
output.mkdir(parents=True)
shutil_source = lab / "summaries" / "{}.{}.json".format(episode, act)
(output / "summary.json").write_bytes(shutil_source.read_bytes())
sys.exit(0 if act == "success" else 1)
"""

# ``server.py MODE PORT SLOT ...``: serve (listen until a client says "die"),
# silent (never listen), exits (fail at once), taken (fail the first time),
# loading (the first one started never gets as far as listening).
FAKE_SERVER = r"""#!@PYTHON@
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

lab = Path(__file__).resolve().parent.parent
mode, port = sys.argv[1], int(sys.argv[2])
log = lab / "servers.jsonl"
earlier = len(log.read_text().splitlines()) if log.exists() else 0
helper = None
if mode == "silent":
    helper = subprocess.Popen(["sleep", "600"], preexec_fn=os.setpgrp).pid
call = {
    "argv": sys.argv[1:],
    "cwd": os.getcwd(),
    "pid": os.getpid(),
    "helper": helper,
    "port": port,
    "env": {name: os.environ.get(name) for name in @TRACKED@},
}
with open(log, "a") as rows:
    rows.write(json.dumps(call) + "\n")
print("fake policy server", mode, "on port", port, flush=True)
if mode == "silent" or (mode == "loading" and earlier == 0):
    time.sleep(600)
if mode == "exits" or (mode == "taken" and earlier == 0):
    sys.exit("OSError: [Errno 98] Address already in use")
listener = socket.socket()
listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
listener.bind(("127.0.0.1", port))
listener.listen(16)
while True:
    connection, _ = listener.accept()
    connection.settimeout(2)
    try:
        word = connection.recv(16)
    except OSError:
        word = b""
    connection.close()
    if word.startswith(b"die"):
        os._exit(7)
"""


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_lines(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def wait_for(condition, what, timeout=30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = condition()
        if value:
            return value
        time.sleep(0.05)
    pytest.fail("timed out waiting for " + what)


def running(pid):
    """Whether ``pid`` is a live process; a zombie waiting for its parent is not."""
    try:
        stat = Path("/proc/{}/stat".format(pid)).read_bytes()
    except OSError:
        return False
    return stat.rsplit(b")", 1)[-1].split()[0] != b"Z"


def age(path, seconds):
    """Make a file look written ``seconds`` ago."""
    then = time.time() - seconds
    os.utime(str(path), (then, then))


class Lab:
    """Everything a worker touches, in one scratch directory.

    ``plan`` makes an evaluation directory whose ``runtime.python`` is the
    fake interpreter; ``script`` decides how its episodes end; ``start`` and
    ``run`` launch a worker the way a job does. ``calls`` and ``servers`` are
    what the fake wrapper and the fake policy server recorded.
    """

    def __init__(self, root):
        self.root = root
        self.code = root / "code"
        self.home = root / "home"
        self.tmp = root / "tmp"
        self.bin = root / "bin"
        for folder in (self.code, self.tmp, self.bin, root / "summaries"):
            folder.mkdir()
        cache = self.home / ".cache" / "warp" / "1.16.0"
        cache.mkdir(parents=True)
        (cache / "kernel.bin").write_text("compiled")
        self.python = self.tool("fake-python", FAKE_PYTHON)
        self.sif = root / "runtime.sif"
        self.sif.write_text("fixture image")
        self.server = self.tool("server.py", FAKE_SERVER)
        self.script({})
        self.workers = []

    def tool(self, name, text):
        path = self.bin / name
        text = text.replace("@PYTHON@", sys.executable)
        path.write_text(text.replace("@TRACKED@", repr(TRACKED)))
        path.chmod(0o755)
        return path

    def script(self, acts, default="success"):
        text = json.dumps(dict(acts, **{"*": [default]}))
        (self.root / "script.json").write_text(text)

    def plan(
        self,
        name,
        kind="hold",
        *,
        server="serve",
        ready_timeout=20,
        server_gpu="shared",
        wall_limit=None,
        max_attempts=2,
        latency="zero",
        inference="local",
        clock=None,
        start_pose="scene",
        **grid,
    ):
        """An evaluation directory for ``kind``; ``server`` None means --url.

        A served policy's time is not charged (``latency``), so its plan may
        put two episodes on a GPU.
        """
        grid.setdefault("tasks", ("P3",))
        grid.setdefault("levels", (1,))
        spec = make_spec(name, kind, max_attempts=max_attempts, **grid)
        # The baseline runs without an image and without cameras, as a plan
        # made with a local interpreter records it.
        spec["runtime"].update(
            python=str(self.python),
            sif=None if kind == "hold" else str(self.sif),
            code=str(self.code),
            renderer=None if kind == "hold" else str(self.code / "renderer"),
            client_pythonpath=str(self.code / "site"),
        )
        if kind == "policy":
            spec["policy"]["camera_size"] = "320x180"
        if kind == "xpolicylab":
            spec["runtime"]["xpolicylab"] = str(self.code / "xpolicylab" / "XPolicyLab")
            spec["policy"]["server"] = server and {
                "command": "{} {} {} {{port}} {{slot}} {{code}} {{xpolicylab}} "
                "{{eval}}".format(sys.executable, self.server, server),
                "ready_timeout_s": ready_timeout,
                "gpu": server_gpu,
            }
            spec["policy"]["clock"].update(
                latency=latency, inference=inference, **(clock or {})
            )
            spec["policy"]["start_pose"] = start_pose
        if wall_limit is not None:
            spec["wall_limit"] = wall_limit
        # How each planned episode's summary.json looks when it succeeds,
        # fails or ends with an error: taken from a fabricated twin.
        twin = EvalFixture(self.root / "twins" / name, spec=spec)
        for row in spec["episodes"]:
            for attempt, act in enumerate(("success", "failed", "error"), 1):
                getattr(twin, act)(row["id"], attempt, previews=False)
                shutil.copy(
                    str(twin.episode_dir(row["id"], attempt) / "summary.json"),
                    str(self.root / "summaries" / "{}.{}.json".format(row["id"], act)),
                )
        return EvalFixture(self.root / "evals" / name, spec=spec)

    def environment(self, extra=None):
        """A job's environment without the Slurm job the tests themselves run in."""
        environment = {
            name: value
            for name, value in os.environ.items()
            if not name.startswith("SLURM") and name not in TRACKED
        }
        environment.update(
            HOME=str(self.home), TMPDIR=str(self.tmp), CUDA_VISIBLE_DEVICES="3"
        )
        environment["PATH"] = str(self.bin) + os.pathsep + os.environ["PATH"]
        environment.update(extra or {})
        return environment

    def start(self, fixture, *arguments, env=None, stagger=0):
        command = [sys.executable, "-m", "scripts.eval.worker", str(fixture.directory)]
        command += ["--stagger", str(stagger)] + [str(item) for item in arguments]
        process = subprocess.Popen(
            command,
            cwd=str(REPO),
            env=self.environment(env),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.workers.append(process)
        return process

    def finish(self, process, timeout=120):
        """``(exit status, output)`` of a started worker."""
        try:
            output, _ = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            output, _ = process.communicate()
            pytest.fail("the worker did not end:\n" + output)
        return process.returncode, output

    def run(self, fixture, *arguments, timeout=120, **options):
        return self.finish(self.start(fixture, *arguments, **options), timeout)

    def submit(self, fixture, *arguments):
        command = [sys.executable, "-m", "scripts.eval.submit", str(fixture.directory)]
        return subprocess.run(
            command + [str(item) for item in arguments],
            cwd=str(REPO),
            env=self.environment(),
            capture_output=True,
            text=True,
            timeout=120,
        )

    def calls(self):
        return read_lines(self.root / "calls.jsonl")

    def servers(self):
        return read_lines(self.root / "servers.jsonl")

    def pids(self):
        """Every process the fakes reported: episodes, servers and their helpers."""
        pids = []
        for call in self.calls():
            pids += [call["pid"]] + call["children"]
        for call in self.servers():
            pids += [call["pid"]] + ([call["helper"]] if call["helper"] else [])
        return pids

    def assert_no_processes(self):
        left = wait_for(
            lambda: not [pid for pid in self.pids() if running(pid)] or None,
            "the fake episodes and servers to be gone",
            timeout=10,
        )
        assert left

    def assert_tidy(self):
        """The worker's cache directory and kernel-cache copies are removed."""
        assert list(self.tmp.iterdir()) == []

    def heartbeats(self, fixture):
        paths = sorted((fixture.directory / "workers").glob("*/heartbeat.json"))
        return [read_json(path) for path in paths]

    def close(self):
        for process in self.workers:
            if process.poll() is None:
                process.kill()
        for pid in self.pids():
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass


@pytest.fixture
def lab(tmp_path):
    lab = Lab(tmp_path)
    yield lab
    lab.close()


def rows_by_id(fixture):
    return {row["id"]: row for row in state.eval_status(fixture.directory)["episodes"]}


def claim_of(fixture, episode, attempt=1):
    return read_json(fixture.claim_dir(episode, attempt) / "claim.json")


def result_of(fixture, episode, attempt=1):
    return read_json(fixture.claim_dir(episode, attempt) / "result.json")


# -- draining a plan -----------------------------------------------------------------


def test_two_slots_drain_a_plan_and_record_every_attempt(lab):
    fixture = lab.plan("drain", "hold", tasks=("P1", "P3"), seeds=3)
    ids = fixture.ids()
    # Claims go round the task-levels, so the first two are ids[0] and ids[3]:
    # each of them ends only once both are running.
    lab.script(
        {
            ids[0]: ["meet"],
            ids[3]: ["meet"],
            ids[1]: ["failed"],
            ids[4]: ["error", "success"],
        }
    )
    code, output = lab.run(fixture, "--slots", 2)
    assert code == 0, output

    status = state.eval_status(fixture.directory)
    assert status["finished"] and status["complete"]
    counts = status["counts"]
    assert (counts["success"], counts["failed"], counts["attempts"]) == (5, 1, 7)
    rows = {row["id"]: row for row in status["episodes"]}
    assert rows[ids[1]]["status"] == "failed"
    assert rows[ids[4]]["attempt_count"] == 2
    assert rows[ids[4]]["history"][0]["status"] == "error"

    (heartbeat,) = lab.heartbeats(fixture)
    host = state.short_hostname()
    assert set(heartbeat) == HEARTBEAT_KEYS
    assert heartbeat["worker"] == "local-{}-{}".format(host, heartbeat["pid"])
    assert (heartbeat["job"], heartbeat["host"]) == ("local", host)
    assert (heartbeat["gpu"], heartbeat["partition"]) == ("3", None)
    assert (heartbeat["state"], heartbeat["left_s"]) == ("done", None)
    assert [slot["slot"] for slot in heartbeat["slots"]] == [0, 1]
    for slot in heartbeat["slots"]:
        assert set(slot) == SLOT_KEYS
        assert (slot["server"], slot["server_pid"], slot["port"]) == (
            "none",
            None,
            None,
        )
        assert (slot["episode"], slot["attempt"]) == (None, None)
    assert sum(slot["episodes_done"] for slot in heartbeat["slots"]) == 7

    slots = {}
    for episode, attempts in [(name, 1) for name in ids] + [(ids[4], 2)]:
        claim = claim_of(fixture, episode, attempts)
        assert set(claim) == CLAIM_KEYS
        assert (claim["episode"], claim["attempt"]) == (episode, attempts)
        assert (claim["worker"], claim["job"]) == (heartbeat["worker"], "local")
        assert (claim["host"], claim["gpu"], claim["port"]) == (host, "3", None)
        slots[(episode, attempts)] = claim["slot"]
        result = result_of(fixture, episode, attempts)
        assert set(result) == RESULT_KEYS
        ended_well = rows[episode]["status"] == "success" and (
            episode != ids[4] or attempts == 2
        )
        assert result["exit_code"] == (0 if ended_well else 1)
        assert result["reason"] is None
        assert 0 <= result["wall_time_s"] < 60
        log = fixture.log_path(episode, attempts).read_text()
        assert log.startswith("$ env -u SIM_EXAM_ASSETS ")
    assert {slots[(ids[0], 1)], slots[(ids[3], 1)]} == {0, 1}

    calls = lab.calls()
    assert len(calls) == 7
    # One cache directory for the worker, one kernel cache for every process.
    assert len({call["env"]["SIM_EXAM_DATA"] for call in calls}) == 1
    assert len({call["env"]["WARP_CACHE_PATH"] for call in calls}) == 7
    journal = fixture.directory / "workers" / heartbeat["worker"] / "worker.log"
    for episode in ids:
        assert "start {} a1".format(episode) in journal.read_text()
        assert "start {} a1".format(episode) in output
    lab.assert_no_processes()
    lab.assert_tidy()


@pytest.mark.parametrize("kind", ["xpolicylab", "policy", "hold"])
def test_episode_command_and_environment_follow_the_plan(lab, kind):
    fixture = lab.plan("command", kind, levels=(2,), seeds=1)
    spec = fixture.spec
    runtime, policy, row = spec["runtime"], spec["policy"], spec["episodes"][0]
    job = {
        "SIM_EXAM_ASSETS": "/job/assets",
        "SIM_EXAM_SIF": "/job/different-image.sif",
        "SIM_EXAM_RENDERER": "/job/renderer",
        "SIM_EXAM_XPOLICYLAB": "/job/xpolicylab",
        "SIM_EXAM_DATA": "/job/data",
        "WARP_CACHE_PATH": "/job/warp",
        "PYTHONPATH": "/job/site",
    }
    code, output = lab.run(fixture, "--slots", 1, env=job)
    assert code == 0, output
    (call,) = lab.calls()
    claim = claim_of(fixture, row["id"])

    command = {"xpolicylab": "xpolicylab", "policy": "run", "hold": "hold"}[kind]
    expected = ["-m", "sim_exam", command, "P3", "--level", "2"]
    expected += ["--seed", str(row["seed"]), "--variant", str(row["variant"])]
    expected += ["--split", "test", "--device", "cuda:0"]
    expected += ["--output", str(fixture.episode_dir(row["id"], 1))]
    if kind == "xpolicylab":
        (server,) = lab.servers()
        port = server["port"]
        assert port % 2 == 0 and worker.PORT_FIRST <= port < worker.PORT_END
        expected += ["--policy-name", "ACT", "--url", "ws://127.0.0.1:{}".format(port)]
        expected += ["--action-type", "joint", "--frequency", "25"]
        expected += ["--camera-size", "640x360"]
        expected += ["--latency", "zero", "--align", "start", "--inference", "local"]
        expected += ["--preview-period", "2.0"]
        assert claim["port"] == port
        # Placeholders of the server command, its directory, and an
        # environment the worker did not touch but for the plan's image.
        assert server["argv"] == [
            "serve",
            str(port),
            "0",
            runtime["code"],
            runtime["xpolicylab"],
            str(fixture.directory),
        ]
        assert server["cwd"] == runtime["code"]
        assert server["env"]["SIM_EXAM_DATA"] == "/job/data"
        assert server["env"]["SIM_EXAM_ASSETS"] == "/job/assets"
        assert server["env"]["SIM_EXAM_SIF"] == runtime["sif"]
        log = fixture.directory / "workers" / claim["worker"] / "server-0.log"
        assert "fake policy server serve on port {}".format(port) in log.read_text()
    elif kind == "policy":
        expected += ["--policy", "examples.hold_policy", "--camera-size", "320x180"]
        assert claim["port"] is None
    elif kind == "hold":
        expected += ["--frequency", "10"]
        assert claim["port"] is None
    assert call["argv"] == expected
    assert call["cwd"] == runtime["code"]

    env = call["env"]
    assert env["SIM_EXAM_REPO"] == runtime["code"]
    assert env["SIM_EXAM_ASSETS"] is None
    assert env["SIM_EXAM_SIF"] == runtime["sif"]
    # The plan decides; what it leaves null is not inherited from the job.
    assert env["SIM_EXAM_RENDERER"] == runtime["renderer"]
    assert env["SIM_EXAM_XPOLICYLAB"] == runtime["xpolicylab"]
    assert (runtime["renderer"] is None) == (kind == "hold")
    assert (runtime["xpolicylab"] is None) == (kind != "xpolicylab")
    # The XPolicyLab client and a policy module are found on the plan's path.
    assert env["PYTHONPATH"] == (
        None if kind == "hold" else runtime["client_pythonpath"]
    )
    assert policy["kind"] == kind
    # Caches go to the node's temporary directory and are removed afterwards.
    assert Path(env["SIM_EXAM_DATA"]).parent.parent == lab.tmp
    assert call["data_is_dir"]
    assert Path(env["WARP_CACHE_PATH"]).parent.parent == lab.tmp
    assert call["warp_cache"] == ["1.16.0"]
    assert rows_by_id(fixture)[row["id"]]["status"] == "success"
    # A server on the worker's GPU leaves the job's GPUs to both processes.
    assert env["CUDA_VISIBLE_DEVICES"] == "3"
    if kind == "xpolicylab":
        assert server["env"]["CUDA_VISIBLE_DEVICES"] == "3"


def test_a_server_with_a_gpu_of_its_own_gets_the_jobs_second_gpu(lab, sbatch):
    fixture = lab.plan("own", "xpolicylab", server_gpu="own", seeds=1)
    assert state.job_gpus(fixture.spec) == 2
    done = lab.submit(fixture, "--workers", 1, "--time", "04:00:00")
    assert done.returncode == 0, done.stderr
    (command,) = sbatch()
    assert "--gpus=2" in command

    code, output = lab.run(fixture, "--slots", 1)
    assert code == 2 and "needs two GPUs" in output
    assert lab.calls() == [] and lab.servers() == []

    code, output = lab.run(fixture, "--slots", 1, env={"CUDA_VISIBLE_DEVICES": "3,5"})
    assert code == 0, output
    (call,), (server,) = lab.calls(), lab.servers()
    assert call["env"]["CUDA_VISIBLE_DEVICES"] == "3"
    assert server["env"]["CUDA_VISIBLE_DEVICES"] == "5"
    assert call["argv"][call["argv"].index("--device") + 1] == "cuda:0"
    lab.assert_no_processes()
    lab.assert_no_processes()
    lab.assert_tidy()


def test_two_workers_share_a_plan_without_running_an_attempt_twice(lab):
    fixture = lab.plan("shared", "hold", tasks=("P1", "P3"), seeds=4)
    lab.script({}, default="nap")
    workers = [lab.start(fixture, "--slots", 2) for _ in range(2)]
    assert [lab.finish(process)[0] for process in workers] == [0, 0]
    ran = sorted((call["episode"], call["attempt"]) for call in lab.calls())
    assert ran == sorted((episode, 1) for episode in fixture.ids())
    assert state.eval_status(fixture.directory)["complete"]
    assert [beat["state"] for beat in lab.heartbeats(fixture)] == ["done", "done"]
    lab.assert_tidy()


def test_max_episodes_limits_the_attempts_a_worker_claims(lab):
    fixture = lab.plan("limited", "hold", seeds=3)
    code, output = lab.run(fixture, "--slots", 2, "--max-episodes", 1)
    assert code == 0, output
    assert len(lab.calls()) == 1
    counts = state.eval_status(fixture.directory)["counts"]
    assert (counts["success"], counts["pending"]) == (1, 2)


def test_exclusive_tasks_run_alone_on_the_gpu(lab):
    fixture = lab.plan("exclusive", "hold", tasks=("P1", "P3"), seeds=3)
    lab.script({}, default="linger")
    code, output = lab.run(fixture, "--slots", 2, "--exclusive", "P3")
    assert code == 0, output
    counts = state.eval_status(fixture.directory)["counts"]
    assert counts["success"] == 6
    start = {call["episode"]: call["time"] for call in lab.calls()}
    end = {row["episode"]: row["time"] for row in read_lines(lab.root / "ends.jsonl")}
    spans = {episode: (start[episode], end[episode]) for episode in start}

    def overlap(a, b):
        return spans[a][0] < spans[b][1] and spans[b][0] < spans[a][1]

    alone = fixture.ids("P3", 1)
    shared = fixture.ids("P1", 1)
    for episode in alone:
        assert not any(overlap(episode, other) for other in spans if other != episode)
    # The other tasks still share the GPU two at a time.
    assert any(overlap(a, b) for a in shared for b in shared if a < b)


def test_episode_processes_of_a_worker_start_staggered(lab):
    fixture = lab.plan("staggered", "hold", seeds=2)
    lab.script({}, default="nap")
    code, output = lab.run(fixture, "--slots", 2, stagger=1)
    assert code == 0, output
    first, second = sorted(call["time"] for call in lab.calls())
    assert second - first >= 0.9


# -- episodes that do not end by themselves ------------------------------------------


def test_a_hanging_episode_is_ended_at_its_wall_limit_and_retried(lab):
    wall_limit = {"base_s": 1, "per_sim_s": 0}
    fixture = lab.plan("hang", "hold", seeds=1, wall_limit=wall_limit)
    (episode,) = fixture.ids()
    lab.script({episode: ["hang", "stubborn"]})
    process = lab.start(fixture, "--slots", 1)
    first = fixture.claim_dir(episode, 1) / "result.json"
    wait_for(first.exists, "the first attempt's result")
    # A retry of an attempt without a summary opens up SETTLE_S after its result.
    age(first, state.SETTLE_S + 5)
    code, output = lab.finish(process)
    # A policy that hangs is the evaluation's finding, not the worker's failure.
    assert code == 0, output

    row = rows_by_id(fixture)[episode]
    assert (row["status"], row["attempt_count"]) == ("error", 2)
    assert row["error"] == "wall_limit"
    for attempt in (1, 2):
        result = result_of(fixture, episode, attempt)
        assert result["reason"] == "wall_limit"
        assert result["exit_code"] not in (0, None)
        assert 1.0 <= result["wall_time_s"] < 30
    assert [call["act"] for call in lab.calls()] == ["hang", "stubborn"]
    assert not fixture.claim_dir(episode, 3).exists()
    lab.assert_no_processes()
    lab.assert_tidy()


def test_attempts_that_keep_ending_without_a_summary_stop_the_worker(lab):
    fixture = lab.plan("broken", "hold", tasks=("P1", "P3"), seeds=4)
    lab.script({}, default="crash")
    code, output = lab.run(fixture, "--slots", 1)
    assert code == 1
    assert "without a summary.json" in output
    # One broken node must not use up the attempts of a whole plan.
    assert len(lab.calls()) == worker.FRUITLESS_LIMIT
    counts = state.eval_status(fixture.directory)["counts"]
    assert (counts["retry"], counts["pending"]) == (worker.FRUITLESS_LIMIT, 5)
    assert lab.heartbeats(fixture)[0]["state"] == "done"


def test_episodes_ended_at_their_wall_limit_do_not_stop_the_worker(lab):
    wall_limit = {"base_s": 1, "per_sim_s": 0}
    planned = worker.FRUITLESS_LIMIT + 1
    fixture = lab.plan(
        "slow", "hold", seeds=planned, max_attempts=1, wall_limit=wall_limit
    )
    lab.script({}, default="hang")
    code, output = lab.run(fixture, "--slots", 1)
    # A slow or stuck policy says nothing about the node: the plan's
    # max_attempts bounds it, not the worker.
    assert code == 0, output
    assert "without a summary.json" not in output
    assert sorted(call["episode"] for call in lab.calls()) == sorted(fixture.ids())
    for episode in fixture.ids():
        assert result_of(fixture, episode)["reason"] == "wall_limit"
    counts = state.eval_status(fixture.directory)["counts"]
    assert (counts["error"], counts["attempts"]) == (planned, planned)
    lab.assert_no_processes()
    lab.assert_tidy()


def test_a_wall_limit_between_crashes_does_not_hide_a_broken_node(lab):
    wall_limit = {"base_s": 3, "per_sim_s": 0}
    fixture = lab.plan("mixed", "hold", seeds=5, wall_limit=wall_limit)
    ids = fixture.ids()
    acts = ["crash", "hang", "crash", "crash"]
    lab.script({episode: [act] for episode, act in zip(ids, acts)})
    code, output = lab.run(fixture, "--slots", 1)
    # The attempt ended at its wall limit neither counts nor breaks the row.
    assert code == 1
    assert "without a summary.json" in output
    calls = lab.calls()
    assert [(call["episode"], call["act"]) for call in calls] == list(zip(ids, acts))
    assert rows_by_id(fixture)[ids[4]]["status"] == "pending"
    lab.assert_no_processes()


def test_a_failing_evaluation_directory_leaves_no_claim_without_its_result(lab):
    fixture = lab.plan("unwritable", "hold", seeds=2)
    # Stand-in for a directory that cannot be made (an NFS error, a quota).
    logs = fixture.directory / "logs"
    logs.write_text("not a directory")
    code, output = lab.run(fixture, "--slots", 1)
    assert code == 1
    assert "the evaluation directory keeps failing" in output
    # The log names the error itself, not something that followed from it.
    assert "FileExistsError" in output and str(logs) in output
    assert lab.calls() == []
    # Whatever was claimed has its result: nothing looks running, and every
    # claimed episode is retried.
    for attempt in (fixture.directory / "claims").glob("*/a*"):
        assert read_json(attempt / "result.json")["reason"] == "launch_failed"
    counts = state.eval_status(fixture.directory)["counts"]
    assert counts["running"] == 0
    assert counts["pending"] + counts["retry"] == counts["planned"]


@pytest.mark.parametrize(
    "left, claimed", [("10:30", 0), ("1-00:00:00", 2)], ids=["short", "long"]
)
def test_a_job_claims_only_episodes_its_remaining_time_can_hold(lab, left, claimed):
    wall_limit = {"base_s": 600, "per_sim_s": 0}
    fixture = lab.plan("clock", "hold", seeds=2, wall_limit=wall_limit)
    lab.tool(
        "squeue",
        '#!/bin/sh\necho "$*" >> "$(dirname "$0")/squeue.args"\necho {}\n'.format(left),
    )
    job = {"SLURM_JOB_ID": "4242", "SLURM_JOB_PARTITION": "gpu"}
    code, output = lab.run(fixture, "--slots", 2, env=job)
    assert code == 0, output
    assert len(lab.calls()) == claimed
    assert "-h -j 4242 -o %L" in (lab.bin / "squeue.args").read_text().splitlines()
    (heartbeat,) = lab.heartbeats(fixture)
    assert heartbeat["worker"].startswith("4242-")
    assert (heartbeat["job"], heartbeat["partition"]) == ("4242", "gpu")
    seconds = {"10:30": 630, "1-00:00:00": 86400}[left]
    assert seconds - 120 <= heartbeat["left_s"] <= seconds
    counts = state.eval_status(fixture.directory)["counts"]
    assert (counts["success"], counts["pending"]) == (claimed, 2 - claimed)
    if claimed:
        assert claim_of(fixture, fixture.ids()[0])["job"] == "4242"
    else:
        assert "remaining" in output


# -- policy servers ------------------------------------------------------------------


@pytest.mark.parametrize("mode, starts", [("silent", 1), ("exits", 3)])
def test_a_policy_server_that_does_not_come_up_fails_the_worker(lab, mode, starts):
    fixture = lab.plan("down", "xpolicylab", server=mode, ready_timeout=2, seeds=2)
    code, output = lab.run(fixture, "--slots", 1)
    assert code == 1
    assert "policy server" in output
    # No episode is claimed for a server that is not there.
    assert not (fixture.directory / "claims").exists()
    assert lab.calls() == []
    assert len(lab.servers()) == starts
    (heartbeat,) = lab.heartbeats(fixture)
    (slot,) = heartbeat["slots"]
    assert heartbeat["state"] == "done"
    assert (slot["server"], slot["server_pid"], slot["port"]) == ("dead", None, None)
    assert state.eval_status(fixture.directory)["counts"]["pending"] == 2
    lab.assert_no_processes()
    lab.assert_tidy()


def test_a_server_that_fails_to_bind_is_started_again_on_another_port(lab):
    fixture = lab.plan("taken", "xpolicylab", server="taken", seeds=1)
    code, output = lab.run(fixture, "--slots", 1)
    assert code == 0, output
    first, second = lab.servers()
    (call,) = lab.calls()
    assert "ws://127.0.0.1:{}".format(second["port"]) in call["argv"]
    assert state.eval_status(fixture.directory)["complete"]
    lab.assert_no_processes()


def test_a_port_answered_by_another_program_is_not_taken_for_the_server(lab):
    fixture = lab.plan("squatted", "xpolicylab", server="loading", seeds=1)
    process = lab.start(fixture, "--slots", 1)
    (loading,) = wait_for(lab.servers, "the first policy server")
    # Somebody else's program takes the port while the server loads its model.
    with socket.socket() as squatter:
        squatter.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        squatter.bind(("127.0.0.1", loading["port"]))
        squatter.listen(16)
        code, output = lab.finish(process)
    assert code == 0, output
    assert "another program" in output
    first, second = lab.servers()
    assert first == loading and second["port"] != first["port"]
    assert not running(first["pid"])
    # The episode went to the policy server, not to whoever answered first.
    (call,) = lab.calls()
    assert "ws://127.0.0.1:{}".format(second["port"]) in call["argv"]
    assert claim_of(fixture, fixture.ids()[0])["port"] == second["port"]
    assert state.eval_status(fixture.directory)["complete"]
    lab.assert_no_processes()


def test_reserved_ports_are_never_shared_while_their_guards_are_held():
    reserved = [worker.reserve_port() for _ in range(400)]
    try:
        ports = [port for port, _ in reserved]
        assert len(set(ports)) == len(ports)
        assert all(port % 2 == 0 for port in ports)
        port = ports[0]
        with socket.socket() as server:
            server.bind(("127.0.0.1", port))  # left free for the server
        with socket.socket() as other, pytest.raises(OSError):
            other.bind(("127.0.0.1", port + 1))  # what reserves it
    finally:
        for _, guard in reserved:
            guard.close()


@pytest.mark.parametrize("act", ["kill-server-exit", "kill-server-hang"])
def test_a_policy_server_that_dies_is_restarted_and_its_episode_retried(lab, act):
    fixture = lab.plan("restart", "xpolicylab", seeds=2)
    victim, other = fixture.ids()
    lab.script({victim: [act, "success"]})
    process = lab.start(fixture, "--slots", 1)
    first = fixture.claim_dir(victim, 1) / "result.json"
    wait_for(first.exists, "the result", timeout=worker.SERVER_GONE_GRACE_S + 30)
    age(first, state.SETTLE_S + 5)
    code, output = lab.finish(process)
    assert code == 0, output

    assert result_of(fixture, victim)["reason"] == "server_died"
    old, new = lab.servers()
    urls = {
        (call["episode"], call["attempt"]): call["argv"][
            call["argv"].index("--url") + 1
        ]
        for call in lab.calls()
    }
    assert urls == {
        (victim, 1): "ws://127.0.0.1:{}".format(old["port"]),
        (other, 1): "ws://127.0.0.1:{}".format(new["port"]),
        (victim, 2): "ws://127.0.0.1:{}".format(new["port"]),
    }
    rows = rows_by_id(fixture)
    assert [rows[name]["status"] for name in (victim, other)] == ["success"] * 2
    assert rows[victim]["history"][0]["result_reason"] == "server_died"
    lab.assert_no_processes()
    lab.assert_tidy()


def test_a_policy_server_is_replaced_after_an_episode_hit_its_wall_limit(lab):
    wall_limit = {"base_s": 3, "per_sim_s": 0}
    fixture = lab.plan("stuck", "xpolicylab", seeds=1, wall_limit=wall_limit)
    (episode,) = fixture.ids()
    lab.script({episode: ["hang", "success"]})
    process = lab.start(fixture, "--slots", 1)
    first = fixture.claim_dir(episode, 1) / "result.json"
    wait_for(first.exists, "the first attempt's result")
    age(first, state.SETTLE_S + 5)
    code, output = lab.finish(process)
    assert code == 0, output

    assert result_of(fixture, episode)["reason"] == "wall_limit"
    # Whatever hung may have been the server: the retry gets a new one.
    old, new = lab.servers()
    assert not running(old["pid"])
    urls = [call["argv"][call["argv"].index("--url") + 1] for call in lab.calls()]
    assert urls == ["ws://127.0.0.1:{}".format(server["port"]) for server in (old, new)]
    row = rows_by_id(fixture)[episode]
    assert (row["status"], row["attempt_count"]) == ("success", 2)
    lab.assert_no_processes()
    lab.assert_tidy()


def test_a_plan_without_a_server_command_runs_against_the_given_url(lab):
    fixture = lab.plan("external", "xpolicylab", server=None, seeds=2)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(16)
        url = "ws://127.0.0.1:{}".format(listener.getsockname()[1])
        code, output = lab.run(fixture, "--url", url)
        assert code == 0, output
        assert lab.servers() == []
        calls = lab.calls()
        assert len(calls) == 2
        for call in calls:
            assert call["argv"][call["argv"].index("--url") + 1] == url
        (heartbeat,) = lab.heartbeats(fixture)
        (slot,) = heartbeat["slots"]
        assert (slot["server"], slot["port"]) == ("none", listener.getsockname()[1])
        assert claim_of(fixture, fixture.ids()[0])["port"] == slot["port"]
    assert state.eval_status(fixture.directory)["complete"]


def test_a_url_that_accepts_no_connection_fails_the_worker(lab):
    fixture = lab.plan("unreachable", "xpolicylab", server=None, seeds=1)
    with socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))  # bound, not listening: refuses
        url = "ws://127.0.0.1:{}".format(closed.getsockname()[1])
        code, output = lab.run(fixture, "--url", url)
    assert code == 1
    assert url in output
    assert lab.calls() == []
    assert not (fixture.directory / "claims").exists()


# -- signals -------------------------------------------------------------------------


def test_sigterm_ends_every_child_and_marks_the_running_attempts_interrupted(lab):
    fixture = lab.plan("stop", "xpolicylab", seeds=4)
    lab.script({}, default="hang")
    process = lab.start(fixture, "--slots", 2)
    wait_for(lambda: len(lab.calls()) == 2, "two running episodes")

    def both_shown():
        beats = lab.heartbeats(fixture)
        return beats and all(slot["episode"] for slot in beats[0]["slots"]) and beats[0]

    heartbeat = wait_for(both_shown, "a heartbeat showing both episodes")
    assert heartbeat["state"] == "running"
    servers = {server["port"]: server["pid"] for server in lab.servers()}
    for slot in heartbeat["slots"]:
        assert (slot["server"], slot["attempt"]) == ("ready", 1)
        assert servers[slot["port"]] == slot["server_pid"]
    # The heartbeat keeps being rewritten while the episodes run.
    path = state.heartbeat_path(fixture.directory, heartbeat["worker"])
    seen = path.stat().st_mtime_ns
    wait_for(
        lambda: path.stat().st_mtime_ns != seen,
        "the next heartbeat",
        timeout=state.HEARTBEAT_PERIOD_S,
    )

    process.send_signal(signal.SIGTERM)
    code, output = lab.finish(process, timeout=40)
    assert code == 128 + signal.SIGTERM, output
    rows = rows_by_id(fixture)
    interrupted = sorted(call["episode"] for call in lab.calls())
    assert len(interrupted) == 2
    for episode in interrupted:
        assert result_of(fixture, episode)["reason"] == "interrupted"
        assert (rows[episode]["status"], rows[episode]["attempt_count"]) == ("retry", 1)
    assert (
        sorted(row["status"] for row in rows.values())
        == ["pending"] * 2 + ["retry"] * 2
    )
    (heartbeat,) = lab.heartbeats(fixture)
    assert heartbeat["state"] == "done"
    for slot in heartbeat["slots"]:
        assert (slot["server"], slot["server_pid"], slot["episode"]) == (
            "none",
            None,
            None,
        )
    lab.assert_no_processes()
    lab.assert_tidy()


def test_a_signal_while_the_policy_servers_are_starting_stops_them(lab):
    fixture = lab.plan("early", "xpolicylab", server="silent", ready_timeout=600)
    process = lab.start(fixture, "--slots", 2)
    wait_for(lambda: len(lab.servers()) == 2, "two starting servers")
    process.send_signal(signal.SIGINT)
    code, output = lab.finish(process, timeout=40)
    assert code == 128 + signal.SIGINT, output
    assert not (fixture.directory / "claims").exists()
    (heartbeat,) = lab.heartbeats(fixture)
    assert heartbeat["state"] == "done"
    assert [slot["server"] for slot in heartbeat["slots"]] == ["none", "none"]
    lab.assert_no_processes()
    lab.assert_tidy()


# -- what a worker refuses -----------------------------------------------------------


def test_a_worker_refuses_what_it_cannot_run(lab, tmp_path):
    def refused(fixture, *arguments):
        code, output = lab.run(fixture, *arguments)
        assert code == 2
        assert not (fixture.directory / "workers").exists()
        return output

    missing = EvalFixture(tmp_path / "evals" / "missing", kind="hold", seeds=1)
    (missing.directory / "eval.json").unlink()
    assert "no eval.json" in refused(missing)

    hold = lab.plan("hold-url", "hold", seeds=1)
    assert "--url" in refused(hold, "--url", "ws://127.0.0.1:9")
    served = lab.plan("served-url", "xpolicylab", seeds=1)
    assert "policy.server.command" in refused(served, "--url", "ws://127.0.0.1:9")
    external = lab.plan("no-url", "xpolicylab", server=None, seeds=1)
    assert "--url" in refused(external)
    assert "ws://HOST:PORT" in refused(external, "--url", "127.0.0.1:9")

    assert "Z9" in refused(hold, "--exclusive", "P1,Z9")

    module = lab.plan("module-image", "policy", seeds=1)
    lab.sif.unlink()
    assert "runtime.sif" in refused(module)
    lab.sif.write_text("fixture image")

    lab.python.chmod(0o644)
    assert "runtime.python" in refused(hold)
    assert lab.calls() == [] and lab.servers() == []


# -- submission ----------------------------------------------------------------------


@pytest.fixture
def sbatch(lab):
    """A fake ``sbatch`` on the lab's PATH; returns the calls it has received."""
    lab.tool(
        "sbatch",
        "#!@PYTHON@\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        "log = Path(__file__).with_name('sbatch.jsonl')\n"
        "earlier = len(log.read_text().splitlines()) if log.exists() else 0\n"
        "with open(log, 'a') as rows:\n"
        "    rows.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "print('{};cluster'.format(7000 + earlier))\n",
    )
    return lambda: read_lines(lab.bin / "sbatch.jsonl")


def test_submit_runs_the_documented_sbatch_command_and_records_the_jobs(lab, sbatch):
    fixture = lab.plan("to slurm", "hold", seeds=2)
    options = ["--partition", "gpu", "--time", "1:00:00", "--slots", 3, "--cpus", 8]
    options += ["--mem", "100G", "--exclude", "node09,node10", "--nice", 5]
    options += ["--exclusive", "P1"]
    done = lab.submit(fixture, "--workers", 2, *options)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["7000", "7001"]
    output = fixture.directory / "slurm" / "eval-to_slurm-%j.out"
    expected = ["--parsable", "-p", "gpu", "--time=01:00:00", "--gpus=1"]
    expected += ["--cpus-per-task=8", "--mem=100G", "--nice=5", "-J", "eval-to_slurm"]
    expected += ["--exclude=node09,node10", "-o", str(output)]
    expected += ["--chdir={}".format(REPO)]
    expected += [str(REPO / "scripts" / "eval" / "worker.sbatch")]
    expected += [str(fixture.directory), "--slots", "3", "--exclusive", "P1"]
    assert sbatch() == [expected, expected]
    assert output.parent.is_dir()
    jobs = state.eval_status(fixture.directory)["jobs"]
    assert [(job["job"], job["partition"]) for job in jobs] == [
        ("7000", "gpu"),
        ("7001", "gpu"),
    ]
    assert all(job["submitted_utc"] for job in jobs)

    # Without --partition, Slurm's default partition takes the job.
    done = lab.submit(fixture, "--workers", 1, "--time", "2-00:00:00", "--name", "x")
    assert done.returncode == 0, done.stderr
    defaults = ["--parsable", "--time=2-00:00:00", "--gpus=1"]
    defaults += ["--cpus-per-task=16", "--mem=120G", "--nice=0", "-J", "x"]
    defaults += ["-o", str(output.with_name("x-%j.out"))]
    assert sbatch()[2] == defaults + expected[-7:-3] + ["2"]
    assert state.read_jobs(fixture.directory)[2]["partition"] is None


@pytest.mark.parametrize(
    "options, problem",
    [
        ([], "--time"),
        (["--time", "soon"], "not a Slurm time"),
        (["--time", "0"], "--time must be positive"),
        (["--time", "1:00:00", "--cpus", 0], "--cpus must be at least 1"),
        (["--time", "1:00:00", "--mem", "lots"], "not a memory size"),
    ],
)
def test_submit_refuses_a_malformed_request(lab, sbatch, options, problem):
    fixture = lab.plan("rules", "hold", seeds=1)
    done = lab.submit(fixture, "--workers", 1, *options)
    assert done.returncode == 2
    assert problem in done.stderr
    assert sbatch() == []
    assert not (fixture.directory / "slurm").exists()


def test_submit_knows_what_a_job_of_that_length_can_run(lab, sbatch):
    # Wall limits with the fixtures' 900 s + 40 s per simulated second:
    # P3 L1 (60 s) 55 min, P1 L1 (120 s) 95 min; the jobs here last an hour.
    hour = ["--workers", 1, "--time", "1:00:00"]
    long = lab.plan("long", "hold", tasks=("P1",), seeds=1)
    done = lab.submit(long, *hour)
    assert done.returncode == 2
    assert "does not fit" in done.stderr and sbatch() == []

    mixed = lab.plan("mixed", "hold", tasks=("P1", "P3"), seeds=1)
    done = lab.submit(mixed, *hour)
    assert done.returncode == 0, done.stderr
    assert "1 of the 2 claimable episodes" in done.stderr
    assert len(sbatch()) == 1

    for episode in mixed.ids():
        mixed.success(episode)
    done = lab.submit(mixed, *hour)
    assert done.returncode == 1
    assert "nothing is claimable" in done.stderr
    assert len(sbatch()) == 1

    external = lab.plan("external", "xpolicylab", server=None, seeds=1)
    done = lab.submit(external, *hour)
    assert done.returncode == 2
    assert "--url" in done.stderr and len(sbatch()) == 1


def test_a_plan_charging_wall_time_runs_one_episode_per_gpu(lab, sbatch):
    fixture = lab.plan("wall", "xpolicylab", latency="wall", seeds=1)
    code, output = lab.run(fixture, "--slots", 2)
    assert code == 2 and "--slots 1" in output
    assert not (fixture.directory / "workers").exists()
    day = ["--workers", 1, "--time", "1-00:00:00"]
    done = lab.submit(fixture, *day, "--slots", 2)
    assert done.returncode == 2 and "--slots 1" in done.stderr and sbatch() == []
    # Without --slots, the worker and the jobs take one slot.
    done = lab.submit(fixture, *day)
    assert done.returncode == 0, done.stderr
    (call,) = sbatch()
    assert call[call.index("--slots") + 1] == "1"
    code, output = lab.run(fixture)
    assert code == 0, output
    (heartbeat,) = lab.heartbeats(fixture)
    assert len(heartbeat["slots"]) == 1
    (episode,) = lab.calls()
    argv = episode["argv"]
    assert argv[argv.index("--latency") + 1] == "wall"
    assert argv[argv.index("--inference") + 1] == "local"


def test_a_policy_computing_elsewhere_may_share_the_gpu(lab, sbatch):
    fixture = lab.plan(
        "remote", "xpolicylab", latency="wall", inference="remote", seeds=2
    )
    done = lab.submit(fixture, "--workers", 1, "--time", "1-00:00:00", "--slots", 3)
    assert done.returncode == 0, done.stderr
    (call,) = sbatch()
    assert call[call.index("--slots") + 1] == "3"
    # Without --slots, two episodes run at a time, as for any other plan.
    code, output = lab.run(fixture)
    assert code == 0, output
    (heartbeat,) = lab.heartbeats(fixture)
    assert len(heartbeat["slots"]) == 2
    for episode in lab.calls():
        argv = episode["argv"]
        assert argv[argv.index("--latency") + 1] == "wall"
        assert argv[argv.index("--inference") + 1] == "remote"


def test_a_token_clock_reaches_the_episode_command(lab):
    fixture = lab.plan(
        "tokens",
        "xpolicylab",
        latency="tokens",
        inference="remote",
        clock={"token_rate": 50, "call_overhead_s": 2},
    )
    code, output = lab.run(fixture, "--slots", 1)
    assert code == 0, output
    for episode in lab.calls():
        argv = episode["argv"]
        assert argv[argv.index("--latency") + 1] == "tokens:50,2"
        assert "--timeout-scale" not in argv  # only a scale other than 1 is passed
        assert "--start-pose" not in argv  # only a ready start is passed


def test_a_ready_start_reaches_the_episode_command(lab):
    fixture = lab.plan("ready", "xpolicylab", start_pose="ready")
    code, output = lab.run(fixture, "--slots", 1)
    assert code == 0, output
    for episode in lab.calls():
        argv = episode["argv"]
        assert argv[argv.index("--start-pose") + 1] == "ready"


def test_the_batch_script_runs_the_worker_with_the_hosts_python(lab, tmp_path):
    lab.tool(
        "python3",
        "#!/bin/sh\n"
        'printf "%s\\n" "$(pwd -P)" "$@" > "$(dirname "$0")/python3.args"\n'
        "exit 7\n",
    )
    script = REPO / "scripts" / "eval" / "worker.sbatch"
    arguments = ["/evals/demo", "--slots", "3"]
    done = subprocess.run(
        ["bash", str(script)] + arguments, cwd=str(REPO), env=lab.environment()
    )
    assert done.returncode == 7
    recorded = (lab.bin / "python3.args").read_text().splitlines()
    assert recorded == [str(REPO), "-m", "scripts.eval.worker"] + arguments

    (lab.bin / "python3.args").unlink()
    done = subprocess.run(
        ["bash", str(script)] + arguments,
        cwd=str(tmp_path),
        env=lab.environment(),
        capture_output=True,
        text=True,
    )
    assert done.returncode == 2 and "--chdir" in done.stderr
    assert not (lab.bin / "python3.args").exists()


def test_a_plan_with_depth_and_calibration_asks_the_episode_for_them():
    spec = make_spec("depth", levels=(1,), seeds=1)
    row = spec["episodes"][0]
    plain = worker.episode_command(
        spec, row, "/out", data="/d", warp_cache="/w", url="ws://h:1"
    )
    assert "--depth-calibration" not in plain.split()
    spec["policy"]["depth_calibration"] = True
    words = worker.episode_command(
        spec, row, "/out", data="/d", warp_cache="/w", url="ws://h:1"
    ).split()
    assert words[-1] == "--depth-calibration"
