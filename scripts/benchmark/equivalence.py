"""Fixed-action application comparison. Run capture in EACH frozen checkout.

Use the same absolute driver file for both processes; PYTHONPATH must select the
respective application and its pinned solver. `capture --recorded-task R4` uses
the real recorded object layout and the calibrated open-loop commands.
Alternatively supply an episode directory (scene.json, verified
trace.jsonl/actions.npz). First N actions are executed from the start, never by
injecting measured poses. --stride controls observation, not stepping. Short
windows are diagnostic only: select an interaction with observed nonzero contact.
`compare` requires matching inputs/schema/clocks and event records; continuous
max errors default to strict zero unless --limits supplies a JSON mapping of
metric names to nonnegative tolerances. Exit 1 means a measured difference,
exit 2 an invalid comparison. No timing interpolation or threshold fitting.
"""

import argparse
import hashlib
import json
import math
from contextlib import nullcontext
from pathlib import Path

import numpy as np

METRICS = (
    "position_m",
    "rotation_rad",
    "arm_q_rad",
    "arm_qd_rad_s",
    "finger_q_m",
    "finger_qd_m_s",
    "pair_force_N",
    "pair_torque_Nm",
    "pair_load_N",
    "peak_force_N",
)


def encoded(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def scene_identity(scene):
    serialized = scene.to_dict()
    return {
        "scene_sha256": sha(encoded(serialized).encode()),
        **{key: serialized[key] for key in ("scene_hash", "config_hash", "goal_hash")},
    }


def sample(env, state, coords, dofs):
    # Sum signed wrenches per canonical body pair; also sum magnitudes to
    # expose opposing contact forces that cancel in the resultant.
    pairs = {}
    for c in state["contacts"]:
        a, b = c["a"], c["b"]
        key = tuple(sorted((a, b)))
        w = np.asarray(c["force"], dtype=float)
        acc = pairs.setdefault(key, np.zeros(7))
        acc[:6] += w if a <= b else -w
        acc[6] += np.linalg.norm(w[:3])
    return {
        "time": state["time"],
        "frame": state["physics_frame"],
        "bodies": {
            k: v["position"] + v["quaternion"] for k, v in state["bodies"].items()
        },
        "q": env.runtime.state.joint_q.numpy()[coords].tolist(),
        "qd": env.runtime.state.joint_qd.numpy()[dofs].tolist(),
        "contacts": [[*k, *v.tolist()] for k, v in sorted(pairs.items())],
        "peak": state["peak_contact_force"],
        "events": [
            state[k].get("events", []) for k in ("contact_incidents", "drop_events")
        ],
    }


class ContactWindow:
    """Read-only observer of the most recent solved rigid contact buffer."""

    def __init__(self, stream, first, last):
        self.stream, self.first, self.last = stream, first, last
        self.next = first
        self.running_peak = 0.0

    def __call__(self, env, time):
        tick = round(time / env.dt)
        if tick > self.last:
            return
        if tick != self.next or not math.isclose(
            time, tick * env.dt, rel_tol=0, abs_tol=1e-9
        ):
            raise ValueError(f"Expected solved substep {self.next}, got {time}")
        batch = env.runtime.get_contacts()
        if batch.force is None:
            raise ValueError("Substep diagnostic requires measured contact forces")
        contacts = []
        peak = 0.0
        for i in range(batch.count):
            shapes = [int(batch.shape0[i]), int(batch.shape1[i])]
            ids = [int(env.shape_bodies[s]) if s >= 0 else -1 for s in shapes]
            w = batch.force[i]
            peak = max(peak, float(np.linalg.norm(w[:3])))
            contacts.append(
                {
                    "shape_ids": shapes,
                    "shapes": [
                        env.model.shape_label[s] if s >= 0 else "world" for s in shapes
                    ],
                    "bodies": [env.body_labels[b] if b >= 0 else "world" for b in ids],
                    "point0_local_m": batch.point0[i].tolist(),
                    "point1_local_m": batch.point1[i].tolist(),
                    "normal_world": batch.normal[i].tolist(),
                    "wrench_world_N_Nm": w.tolist(),
                }
            )
        if tick == self.first:
            self.running_peak = env.peak_force
        self.running_peak = max(self.running_peak, peak)
        self.stream.write(
            encoded(
                {
                    "substep": tick,
                    "time_s": time,
                    "rigid_peak_N": peak,
                    "boundary_anchored_rigid_peak_N": self.running_peak,
                    "env_peak_visible_at_callback_N": env.peak_force,
                    "contacts": contacts,
                }
            )
            + "\n"
        )
        self.next += 1

    def finish(self):
        if self.next != self.last + 1:
            raise ValueError("Missing measured contact substeps")


def capture(args):
    import solver
    from sim_exam.core.physics import PhysicsEnvironment, station_label
    from sim_exam.core.scene import Scene
    from sim_exam.episodes import provenance
    from sim_exam.episodes.policy_episode import frequency_problem
    from sim_exam.paths import REPO_ROOT

    gates = {}
    if args.source is not None:
        from sim_exam.episodes.replay import read_actions

        src = args.source
        scene = Scene.from_dict(json.loads((src / "scene.json").read_text()))
        actions, _ = read_actions(src)
        with np.load(src / "actions.npz", allow_pickle=False) as packed:
            mode = (
                str(packed["action_mode"]) if "action_mode" in packed else "delta_tcp"
            )
            hz = float(packed["policy_hz"])
            for key in ("arm_gate_clearance_m", "table_gate_clearance_m"):
                if key in packed:
                    gates[key] = float(packed[key])
    else:
        from sim_exam.tasks.common.real_replay import recorded_scene, teleop

        scene = recorded_scene(args.recorded_task, args.seed)
        rec = teleop(args.recorded_task)
        actions = np.asarray(rec["commands"], dtype=float)
        mode, hz = str(rec["action_mode"]), float(rec["command_hz"])
        if mode != "joint_sample" or not scene.config.get("recorded_layout"):
            raise ValueError("Expected calibrated recorded-layout servo replay")
    if not 0 < args.steps <= len(actions) or args.stride <= 0:
        raise ValueError("Invalid prefix length or stride")
    actions = np.ascontiguousarray(actions[: args.steps], dtype="<f8")
    if actions.shape != (args.steps, 14) or not np.isfinite(actions).all():
        raise ValueError("Invalid 14-D actions")
    problem = frequency_problem(scene, hz, mode)
    if problem:
        raise ValueError(problem)
    prov = provenance.collect(
        task=scene.task,
        level=scene.level,
        seed=scene.seed,
        variant=scene.selected_goal,
        split=scene.split,
        policy="fixed-action",
        device=args.device,
        solver=None,
        command="equivalence",
    )
    actual = Path(solver.__file__).resolve().parents[1]
    if actual != (REPO_ROOT / "third_party/solver").resolve():
        raise ValueError(f"Expected pinned solver; imported {actual}")
    if not prov["assets"]["release"] or any(
        not prov[k]["commit"] or prov[k]["dirty"] is not False
        for k in ("code", "solver")
    ):
        raise ValueError("Requires clean frozen code, solver and released assets")
    args.output.mkdir(parents=True, exist_ok=False)
    names = [f"{arm}/joint{i}" for arm in ("left", "right") for i in range(1, 9)]
    identity = {
        "driver_sha256": sha(Path(__file__).read_bytes()),
        **scene_identity(scene),
        "task": scene.task,
        "seed": scene.seed,
        "mode": mode,
        "hz": hz,
        "stride": args.stride,
        "steps": args.steps,
        "actions_sha256": sha(actions.tobytes()),
        "gates": gates,
        "joints": names,
        "release": prov["assets"]["release"],
        "versions": prov["versions"],
        "image": prov["image"],
    }
    window = args.contact_window
    if window and (args.source is None or not 0 <= window[0] < window[1] <= args.steps):
        raise ValueError(
            "Contact window requires an episode and valid completed-action boundaries"
        )
    if window:
        identity["contact_window"] = window
    diagnostic = None
    with (
        PhysicsEnvironment(scene, device=args.device) as env,
        (args.output / "frames.jsonl").open("x") as out,
        (
            (args.output / "contact-substeps.jsonl").open("x")
            if window
            else nullcontext()
        ) as detail,
    ):
        if gates:
            env.enable_arm_gate(
                gates.get("arm_gate_clearance_m"), gates.get("table_gate_clearance_m")
            )
        labels = {station_label(s): i for i, s in enumerate(env.model.joint_label)}
        joint_ids = [labels[n] for n in names]
        coords = env.model.joint_q_start.numpy()[joint_ids]
        dofs = env.model.joint_qd_start.numpy()[joint_ids]

        def append(step, state):
            out.write(
                encoded(dict(step=step, **sample(env, state, coords, dofs))) + "\n"
            )

        append(0, env.snapshot())
        for step, action in enumerate(actions, 1):
            if window and step == window[0] + 1:
                ticks = round(1 / (hz * env.dt))
                observer = ContactWindow(detail, window[0] * ticks, window[1] * ticks)
                env.add_sampler(env.dt, observer)
            state = env.step(1 / hz, action=action, action_mode=mode, post_episode=True)
            if window and step == window[1]:
                observer.finish()
                end_peak = state["peak_contact_force"]
                diagnostic = {
                    "dt_s": env.dt,
                    "completed_action_boundaries": window,
                    "first_tick": observer.first,
                    "last_tick": observer.last,
                    "samples": observer.next - observer.first,
                    "end_env_peak_N": end_peak,
                    "boundary_anchored_rigid_peak_N": observer.running_peak,
                    "end_peak_difference_N": observer.running_peak - end_peak,
                    "end_peak_exact_match": observer.running_peak == end_peak,
                    "timing": "Boundary row is sampled immediately at registration. Interior rows are last solved contacts before next control and safety observation; final row is after end-of-step observation and mechanism updates. env_peak_visible_at_callback_N can lag the interior sample. Rigid reconstruction excludes soft coupling.",
                    "units": "point0/1 are endpoint body-local metres (world metres for world-attached shapes); normal is world-frame. Wrench is solver-reported force N then torque Nm, not impulse. No multiplication by dt.",
                    "perturbation": "Per-substep device reads synchronize GPU and affect scheduling; do not benchmark timings or infer the peaks of an uninstrumented run.",
                }
            if step % args.stride == 0 or step == len(actions):
                append(step, state)
        prov["backend"] = env.metadata
    manifest = dict(
        schema=1,
        identity=identity,
        provenance=prov,
        frames_sha256=sha((args.output / "frames.jsonl").read_bytes()),
    )
    if diagnostic is not None:
        diagnostic["sha256"] = sha(
            (args.output / "contact-substeps.jsonl").read_bytes()
        )
        manifest["substep_contacts"] = diagnostic
    (args.output / "manifest.json").write_text(encoded(manifest) + "\n")


def load(path):
    manifest = json.loads((path / "manifest.json").read_text())
    data = (path / "frames.jsonl").read_bytes()
    if manifest["schema"] != 1 or sha(data) != manifest["frames_sha256"]:
        raise ValueError("Invalid capture schema/checksum")
    frames = [json.loads(line) for line in data.splitlines()]
    ident = manifest["identity"]
    wanted = sorted({*range(0, ident["steps"] + 1, ident["stride"]), ident["steps"]})
    if [f["step"] for f in frames] != wanted:
        raise ValueError("Incomplete capture")
    return manifest, frames


def quat_angle(a, b):
    # Chord distance on S3, sign-invariant and accurate near zero.
    norms = [np.linalg.norm(q, axis=-1, keepdims=True) for q in (a, b)]
    if any(not np.allclose(n, 1, rtol=0, atol=1e-4) for n in norms):
        raise ValueError("Invalid body quaternion")
    a, b = a / norms[0], b / norms[1]
    return 4 * np.arcsin(
        np.clip(
            np.minimum(np.linalg.norm(a - b, axis=-1), np.linalg.norm(a + b, axis=-1))
            / 2,
            0,
            1,
        )
    )


def compare(base, candidate, limits):
    left, first = base
    right, second = candidate
    if left["identity"] != right["identity"]:
        raise ValueError(
            "Incomparable inputs: "
            + ", ".join(
                sorted(
                    k
                    for k in left["identity"].keys() | right["identity"].keys()
                    if left["identity"].get(k) != right["identity"].get(k)
                )
            )
        )
    if set(limits) - set(METRICS) or any(
        not math.isfinite(x) or x < 0 for x in limits.values()
    ):
        raise ValueError(f"Limits must be finite and nonnegative for metrics {METRICS}")
    maxima = {k: {"max": 0.0, "step": 0} for k in METRICS}
    clock = events = pairs_changed = 0

    def add(k, value, step):
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite {k} at step {step}")
        if value > maxima[k]["max"]:
            maxima[k] = {"max": float(value), "step": step}

    for a, b in zip(first, second, strict=True):
        step = a["step"]
        if step != b["step"] or a["bodies"].keys() != b["bodies"].keys():
            raise ValueError("Incompatible sample or body labels")
        clock += (a["time"], a["frame"]) != (b["time"], b["frame"])
        events += a["events"] != b["events"]
        bodies = sorted(a["bodies"])
        x, y = (np.asarray([f["bodies"][n] for n in bodies]) for f in (a, b))
        add("position_m", np.linalg.norm(x[:, :3] - y[:, :3], axis=1).max(), step)
        add("rotation_rad", quat_angle(x[:, 3:], y[:, 3:]).max(), step)
        for field, unit in [("q", ""), ("qd", "_s")]:
            diff = abs(
                np.asarray(a[field]).reshape(2, 8) - np.asarray(b[field]).reshape(2, 8)
            )
            add("arm_" + field + "_rad" + unit, diff[:, :6].max(), step)
            add("finger_" + field + "_m" + unit, diff[:, 6:].max(), step)
        p, q = (
            {tuple(c[:2]): np.asarray(c[2:]) for c in f["contacts"]} for f in (a, b)
        )
        pairs_changed += p.keys() != q.keys()
        for key in p.keys() | q.keys():
            delta = p.get(key, np.zeros(7)) - q.get(key, np.zeros(7))
            add("pair_force_N", np.linalg.norm(delta[:3]), step)
            add("pair_torque_Nm", np.linalg.norm(delta[3:6]), step)
            add("pair_load_N", abs(delta[6]), step)
        add("peak_force_N", abs(a["peak"] - b["peak"]), step)
    tolerances = {k: limits.get(k, 0.0) for k in METRICS}
    return {
        "passed": not (clock or events or pairs_changed)
        and all(v["max"] <= tolerances[k] for k, v in maxima.items()),
        "max_errors": maxima,
        "limits": tolerances,
        "frame_time_or_index_mismatches": clock,
        "contact_pair_set_mismatches": pairs_changed,
        "safety_event_record_mismatches": events,
        "samples": len(first),
        "identity": left["identity"],
        "baseline": left["provenance"],
        "candidate": right["provenance"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cap = commands.add_parser("capture")
    choice = cap.add_mutually_exclusive_group(required=True)
    choice.add_argument("source", type=Path, nargs="?")
    choice.add_argument("--recorded-task")
    cap.add_argument("--seed", type=int, default=0)
    cap.add_argument("--steps", type=int, required=True)
    cap.add_argument("--stride", type=int, default=1)
    cap.add_argument(
        "--contact-window",
        type=int,
        nargs=2,
        metavar=("START", "END"),
        help="Record solved rigid contacts at each substep from completed-action START to END inclusive (episode source only)",
    )
    cap.add_argument("--device", default="cuda:0")
    cmp = commands.add_parser("compare")
    cmp.add_argument("baseline", type=Path)
    cmp.add_argument("candidate", type=Path)
    cmp.add_argument(
        "--limits",
        type=Path,
        help="Optional JSON metric tolerances, omitted metrics require exact equality",
    )
    for p in (cap, cmp):
        p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "capture":
            capture(args)
            return 0
        limits = json.loads(args.limits.read_text()) if args.limits else {}
        report = compare(load(args.baseline), load(args.candidate), limits)
        with args.output.open("x") as out:
            print(json.dumps(report, indent=2, allow_nan=False), file=out)
        return int(not report["passed"])
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
