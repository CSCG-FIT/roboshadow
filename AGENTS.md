# RoboShadow development guide

This file is the single rule book for people and coding agents working in this repository. Read [README.md](README.md) first; topic details are linked from the table in section 3.

## 1. Scope

- RoboShadow is a simulation manipulation benchmark for a dual-Piper workstation: 18 tasks × L1–L3, plus the R1–R9 real-to-sim tasks and offline rendering for review. It has a command line and static review output only; no web UI, no real hardware.
- **Only the current version is supported.** A design change replaces the old implementation; no legacy branches, files, switches or compatibility layers.
- **The code is the source of truth.** When a document and the code disagree, first decide whether the code is right, then fix the document (or fix the code and update the document). Never keep two versions of a statement.
- **Progress is measured by multi-seed success rates** from batch-evaluation reports ([docs/batch-evaluation.md](docs/batch-evaluation.md)); failures and interruptions count in the denominator. No progress logs or hand-made result tables.

## 2. Module ownership

| Path | Owns | Must not |
|---|---|---|
| `sim_exam/paths.py`, `io.py` | Every file location (assets, data, caches, sources, renderer) and atomic writes | Let other modules hard-code absolute paths or depend on the working directory |
| `sim_exam/core/` | Scene model and its three hashes, workstation, physics backends, controller, contact/drop/protective stops, cameras and observations, scoring, asset digests, physics profiles | Recognise task IDs; import `tasks` at module top level (task mechanisms, predicates and metrics are looked up lazily through `sim_exam.tasks` query functions) |
| `sim_exam/tasks/<id>/` | `task.yaml`, scene generation, task mechanisms, predicates and quality metrics; generated `scenes/` snapshots; `README.md` | Rewrite object poses instead of robot actions; scatter layout numbers in code instead of `task.yaml` |
| `sim_exam/episodes/` | `run` (user policy modules), `xpolicylab`, `hold` (zero-action baseline), `teleop` (R1–R9 real-rig recordings), `policy_episode` (the shared episode recorder with progress and preview files), `replay`, `provenance` | Overwrite an existing episode directory; give a policy anything but its observation; let progress or preview I/O affect episode results |
| `sim_exam/review/` | Offline rendering, video/WebP, task review plugins | Render planned values or interpolated frames; only measured poses are rendered |
| `scripts/assets/` | Asset generators, writing to the asset development tree | Write into a published asset release |
| `scripts/eval/` | Batch evaluation: `plan` (seed table and `eval.json`), `state` (directory layout, claims and status rules), `worker`, `submit`, `report` | Re-implement the layout or status rules outside `state.py`; import `sim_exam` or third-party packages anywhere but `plan` (the others run on a host Python 3.9); rewrite an existing `eval.json` or attempt directory; average episodes that did not finish |
| `scripts/benchmark/` | Simulation throughput, action replay and online-camera performance tests | Treat throughput as success; relax step size, contacts or checks |
| `third_party/simphysica` | The SimPhysica physics engine (Python package `simphysica`) and the `SimOptica` renderer (submodule) | Be modified from this repository |
| `xpolicylab/` | XPolicyLab benchmark root: `env_cfg/`, `envs/` (policy-server requirements), `scripts/`; `XPolicyLab/` and `PyRUA-Lean/` are trimmed copies of upstream (server, transports, `demo_policy`, ACT, PyRUA_Lean), each with a `README.md` naming its upstream commit and changes | Change them without updating that `README.md`; add files RoboShadow does not use; hold weights or results |

Dependency direction: `paths`/`io` → `core` → `tasks` → `episodes` → `review` and the CLI ([docs/architecture.md](docs/architecture.md)). Tests live in `tests/`, with subdirectories matching the layers (`core`, `tasks`, `episodes`, `review`) plus `assets`, `batch` (`scripts/eval`), `architecture` and `docs`.

## 3. Read before changing

| Change | Read first |
|---|---|
| Task parameters, layout, difficulty | [docs/task-config.md](docs/task-config.md), the task README |
| Task logic, checkpoints, scoring | The task README, [docs/evaluation.md](docs/evaluation.md), [docs/architecture.md](docs/architecture.md) |
| Your own policy | [docs/writing-policies.md](docs/writing-policies.md) |
| VLA/WAM evaluation, the XPolicyLab client, policy servers | [docs/xpolicylab.md](docs/xpolicylab.md), [docs/evaluation.md](docs/evaluation.md) |
| Batch evaluation, the zero-action baseline | [docs/batch-evaluation.md](docs/batch-evaluation.md), [docs/evaluation.md](docs/evaluation.md) |
| Assets | [docs/assets.md](docs/assets.md) |
| R1–R9 and their import scripts | [docs/real-replay.md](docs/real-replay.md) |
| Physics, control, contacts, the arms | [docs/architecture.md](docs/architecture.md), [docs/robot.md](docs/robot.md) |
| Rendering, videos, review | [docs/rendering.md](docs/rendering.md) |
| Installation, environment variables, clusters | [docs/environment.md](docs/environment.md) |

## 4. Hard rules

1. **Grasping and placing happen only through physical contact.** No attaching, welding or rewriting object poses. The one exception is the P3 snap-fit: `simphysica.runtime.snap_fit` creates a constraint only after the measured press force and alignment conditions are met, and breaks it when the load exceeds the clip's capacity; grasping, carrying and aligning still happen through contact.
2. **Task mechanisms never act for the robot.** They simulate the task's own physics (conveyors, door hinges, fluids, snap-fits) and never move the target objects on the robot's behalf.
3. **Policies advance the simulation only through `env.step`** (14-D actions) and see only their observation.
4. **Never relax a check instead of fixing the cause.** Checkpoints, predicates, tolerances and test thresholds change only with a design change, explained in the same pull request; a flaky test needs its cause found, not a looser threshold.
5. **Rendering reads measured data only.** The frame rate is limited by the trajectory's sampling rate (a 10 Hz trajectory is 10 fps); no interpolation or duplicated frames. **Replays re-execute actions from the recorded initial state**; they never set poses.
6. **Previews are not results.** Success is decided by `summary.json`, the trajectory and tests.
7. **Claims come with provenance**: the run path and `scene_hash` (format in section 7).
8. **Published asset releases are read-only.** Change assets in a development tree and publish a new release ([docs/assets.md](docs/assets.md)).
9. **Design changes replace the old design** (section 1).
10. **The robot and workstation do not change casually.** Every task uses the real-rig configuration: V100 grippers, the recorded bases, cameras and table (`sim_exam/core/real-rig.json`, generated by `scripts/assets/export-real-rig.py`). Changing any of them changes the physics and the `scene_hash` of every existing run ([docs/robot.md](docs/robot.md)).
11. **When an environment is missing (GPU, renderer, asset store), say what was skipped**; never report "not run" as "passed".
12. **Actions stay within the Piper's hardware limits.** Joint speed ≤ 3 rad/s (URDF; checked by the controller), joint acceleration ≤ 5 rad/s² (the firmware `max_joint_acc` limit; absolute joint and end-effector actions are limited by the controller, delta end-effector and `joint_sample` actions are not), and jerk no higher than real recordings. Checked on the 25 Hz measured trajectory; method and reference values in [docs/robot.md](docs/robot.md#hardware-limits).

## 5. Common commands

Run from the repository root (with `uv run` or an activated `.venv`). The three batch-evaluation commands written with `python3` use only the standard library and run on the host Python.

```bash
python -m sim_exam tasks                                    # tasks and levels
python -m sim_exam scene show P3 --level 2 --variant 1      # one initial scene
python -m sim_exam scene export [TASK ...]                  # rewrite scene snapshots
python -m sim_exam run P3 --policy examples.hold_policy --device cuda:0 --output data/runs/p3-hold   # your policy
python -m sim_exam xpolicylab P3 --policy-name ACT --port 19000 --output data/runs/p3-act   # a policy served by XPolicyLab
python -m sim_exam hold P3 --level 1 --device cuda:0 --output data/runs/p3-hold   # zero-action baseline
python -m sim_exam teleop R3 --device cuda:0 --output data/runs/r3-teleop   # replay a real-rig recording
python -m sim_exam render data/runs/p3-hold --video         # preview video and WebP
python -m sim_exam replay data/runs/p3-hold --output data/runs/p3-hold-replay --device cuda:0
python -m sim_exam docs                                     # refresh generated doc blocks
python -m sim_exam assets download | link | verify | dev | status | publish | pack | pull
python -m scripts.eval.plan EVAL --policy-kind hold --policy-id hold --tasks all --seeds 5   # batch evaluation: seed table
python3 -m scripts.eval.worker EVAL --slots 2               # claim and run episodes on one GPU
python3 -m scripts.eval.submit EVAL --workers 4             # submit workers as Slurm jobs
python3 -m scripts.eval.report EVAL --markdown              # per task-level report
```

## 6. Changing a task

1. Edit `task.yaml` or the code (numbers and layouts go in `task.yaml`, algorithms stay in Python).
2. Run `python -m sim_exam scene export <ID>` and review the `scenes/*.yaml` diff.
3. Run `python -m sim_exam docs` to refresh the README's level and goal blocks; update the hand-written parts too.
4. If assets must change, change them in a development tree, publish a new release and update `assets.lock.json` in the same pull request.
5. Run the task's tests (section 8).
6. When the physical scene changes (`scene_hash` changes), existing runs can no longer be replayed; re-run baselines on the affected levels with several seeds and compare.

## 7. Reporting

- Reportable runs: clean code (no uncommitted changes, ideally from a frozen code directory), a published asset release, no solver override; all of this is recorded in the episode's `provenance.json`.
- Report a single result on one line: `task Llevel seed/variant · SR P Q · sim time · run path · scene_hash[:12]`, e.g. `P3 L2 s29/v1 · SR=1 P=1.00 Q=1.00 · 66.3 s · runs/p3-l2/P3-L2-s29-test-v1 · e40bc76f975d`.
- One success does not solve a task: state the number of seeds and successes. Success rates come from batch reports; results from different commits are not pooled.

## 8. Validation

| Change | Run at least |
|---|---|
| Any code | `scripts/check.sh`: ruff, formatting, the release hygiene check (`scripts/check_release_hygiene.py`), tests that need no GPU (including the layering check in `tests/architecture`), `git diff --check` |
| Task definitions, `task.yaml` | The task's tests, `tests/tasks/test_task_config.py`, `tests/architecture` (including snapshot freshness), `scene export --check`, `docs --check` |
| core, physics, control | `scripts/check.sh --gpu` |
| Batch evaluation, the episode recorder | `tests/batch/`, `tests/episodes/`; after changing the worker or recorder, run a small `hold` evaluation through to the report |
| Assets | `assets verify`, `tests/assets/test_asset_release.py`, the affected tasks' tests |
| Rendering | `scripts/check.sh --render` (needs the built renderer), and compare the same frame before and after |
| Docs | `docs --check`, `tests/docs` |

Tests that need a GPU, the renderer or generator inputs carry the `gpu` (`gpu(count=2)` for two), `render` or `sources` markers and are skipped with a reason otherwise; mark new tests the same way instead of skipping inside the test. `scripts/check.sh --all` runs everything (select GPUs with `CUDA_VISIBLE_DEVICES`). GPU physics is not bitwise reproducible across processes: a test near a threshold can flip; check whether a failure sits at the threshold before looking for the cause (rule 4).

**Tests run in parallel** (pytest-xdist, `--dist worksteal`): one process per CPU for CPU tests (`CHECK_JOBS` overrides), one per visible GPU for GPU and renderer tests (each process sees only its GPU), and the `gpu(count=2)` tests last in one process. New tests must run alongside others:

- Write files only under `tmp_path`; no fixed paths or ports. Shared caches are written to a temporary file and renamed (`sim_exam.io.atomic_bytes`).
- `gpu` tests use only `cuda:0`; `gpu(count=2)` tests use `cuda:0` and `cuda:1`.
- A test looping over all tasks that takes more than a minute in one process is parametrised per task.

**Add tests only when needed.** Tests guard invariants and public interfaces: the hard rules, scoring and predicates, scene snapshots and hashes, assets, the command line. A new test must guard one of these and not duplicate an existing test; prefer adding an assertion to an existing test. Delete a test whose code or design was removed instead of keeping old code alive for it.

## 9. Git and pull requests

- Use one branch per task, prefixed `feat/`, `fix/`, `docs/` or `refactor/`. Check `git status` first and keep other people's uncommitted changes.
- Long jobs (batch evaluations, multi-seed validation) run from frozen code, not from a development checkout: commit, then `scripts/freeze-code.sh <commit> <output>/code` and run from there ([docs/environment.md](docs/environment.md)).
- Push a SimPhysica or SimOptica commit to its own repository before moving its pointer here.
- Keep the asset release (`assets.lock.json`) and the code that uses it in the same pull request.
- Check the staged files before committing: no run data, renders, caches, weights or credentials.
- A pull request states the final behaviour, module boundaries, migration impact and the validation actually run, separating CPU, GPU and what could not be run.

## 10. Docs

- One topic, one document, updated in place; no v2/v3 documents or dated logs.
- Generated blocks (`<!-- generated:NAME begin/end -->`) are refreshed only by `python -m sim_exam docs`, never by hand.
- Write lessons as "symptom → cause → fix (source task)" in the matching topic document or task README.
- Keep this file under 250 lines; put new rules in topic documents and link them here.
