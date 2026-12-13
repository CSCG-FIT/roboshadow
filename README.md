# RoboShadow

RoboShadow is a simulation benchmark for tabletop manipulation with two AgileX Piper arms. It has 18 tasks, each at three difficulty levels (L1–L3), plus nine tasks (R1–R9) rebuilt from real-robot teleoperation recordings. Every result is decided by a program from the measured simulation state.

- **Tasks.** Each task is a package: `task.yaml` holds levels, physics and layout parameters; Python builds the scene, simulates task mechanisms and scores the episode. Snapshots of the generated initial scenes are committed, so any change to a scene shows up in a diff.
- **Physics.** Provided by the SimPhysica physics engine (the `third_party/simphysica` submodule, Python package `simphysica`), which implements a GPU rigid-body constraint solver, the collision pipeline, SPH water, XPBD soft bodies and cables, and the P3 snap-fit constraint on Warp; Newton serves only as the scene-modelling and state I/O layer. Grasping and placing happen only through physical contact.
- **Policies.** A policy observes the work cameras, proprioception and the task instruction, and acts through one 14-D command per control step. Write your own as a Python module (`run --policy`), or serve a VLA / world-action model with [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) and let RoboShadow act as the environment client.
- **Success rates.** How well a policy does on a level is its success rate over many seeds. Failures and interrupted episodes count in the denominator; every episode records its code commit, asset release and `scene_hash`.
- **Review.** The offline path tracer SimOptica (the `third_party/simoptica` submodule) renders review videos from measured poses only.

RoboShadow has a command line and static review output; there is no web UI and no connection to real hardware.

## Tasks

| Task | Name | What the robot does |
|---|---|---|
| [P1](sim_exam/tasks/p1/README.md) | Block Building | Looks at a picture of a model and builds it (a house, giraffe, castle, ...) from a pile of wooden blocks of the right shape, size and colour |
| [S1](sim_exam/tasks/s1/README.md) | Chinese Chess | Makes a commanded move, sets up an endgame from a diagram, finds and plays a checkmate in one |
| [P2](sim_exam/tasks/p2/README.md) | Shape Sorter | Drops five wooden shapes through matching holes of a sorter box; clearance shrinks from 6 mm to 1.5 mm |
| [B2](sim_exam/tasks/b2/README.md) | Threaded Furniture | Screws a small chair together by hand: four stool legs, then a backrest, then armrests |
| [P3](sim_exam/tasks/p3/README.md) | Snap-Fit Assembly | Presses DUPLO or LEGO bricks onto a baseplate one by one, following a reference card on the table |
| [P4](sim_exam/tasks/p4/README.md) | Interlocking Puzzles | Finds the one part that can move and takes apart a pegged block, a puzzle lock and a six-piece burr |
| [S2](sim_exam/tasks/s2/README.md) | Brush Calligraphy | Picks up a brush and writes characters in the grid on rice paper; at L3, copies from a model sheet without tracing and returns the brush to its holder |
| [D1](sim_exam/tasks/d1/README.md) | Water Pouring | Pours water from a flask into a beaker or a narrow-neck flask (to a marked volume at L2/L3) and puts the flask back |
| [T1](sim_exam/tasks/t1/README.md) | Table Sweeping | Holds a dustpan in one hand and a brush in the other, sweeps snack crumbs into the pan and empties it into a basket or a lidded bin |
| [S3](sim_exam/tasks/s3/README.md) | Shelf Sorting | Infers the sorting rule from example items and stores objects in the matching cabinet cells; opens and closes doors at L2/L3 |
| [S4](sim_exam/tasks/s4/README.md) | Order Picking | Picks the products on an order list from a shelf into a tray; at L3 the order is a picture menu that must be inspected up close |
| [M1](sim_exam/tasks/m1/README.md) | Defect Inspection | Inspects cups and bowls, puts defective ones in the red tray and good ones in the green tray; at L3 they arrive on a conveyor |
| [D2](sim_exam/tasks/d2/README.md) | Moving-Cart Pickup | Takes a wine glass off a moving tray cart and stands it upright on a coaster |
| [D3](sim_exam/tasks/d3/README.md) | Tilting Maze | Lifts a maze tray with both hands and tilts it so a steel ball rolls along the only path to the exit |
| [D4](sim_exam/tasks/d4/README.md) | Rotating Buffet | Takes the ordered snacks, bowl and all, off a rotating table and onto a tray |
| [M2](sim_exam/tasks/m2/README.md) | Shell Game | Watches the cups being shuffled, lifts the one hiding the ball on the first try, and puts the ball in a bowl |
| [T2](sim_exam/tasks/t2/README.md) | Tea Making | Puts a soft tea bag into a cup and carries it to a saucer; L2 takes the cup from a cabinet, L3 also pours water from a kettle |
| [T3](sim_exam/tasks/t3/README.md) | Bimanual Coordination | Two-hand skills: hand a bottle over in mid-air, plug a network cable into a coupler in mid-air, throw and catch a ball |

Outside the benchmark, `example` is a block pick-and-place template task, and [R1–R9](docs/real-replay.md) are real-to-sim tasks rebuilt from teleoperation recordings on the real workstation, each with one randomised tabletop setting.

- Each level up requires a new ability: L1 is basic manipulation, L2 tests visual and spatial understanding, L3 tests reasoning, long horizons or higher precision. The benchmark stresses millimetre precision and dynamic closed-loop control. Ability dimensions, the observation and action interfaces and the scoring formula are in [docs/evaluation.md](docs/evaluation.md).
- The design, levels and scoring of each task are in its README (linked above); the task index is [docs/tasks.md](docs/tasks.md).

## Quick start

Requirements: Linux, an NVIDIA GPU with a recent CUDA driver, Python 3.12 and [uv](https://docs.astral.sh/uv/). Full setup, including the asset store and the renderer build, is in [docs/environment.md](docs/environment.md).

```bash
git clone --recurse-submodules https://github.com/CSCG-FIT/roboshadow.git
cd roboshadow
uv sync
uv run python -m sim_exam assets download
```

`assets download` fetches the asset release locked in `assets.lock.json` (about 6 GB) from the Hugging Face dataset [CSCG-FIT/roboshadow-assets](https://huggingface.co/datasets/CSCG-FIT/roboshadow-assets) into `~/.local/share/roboshadow` (set `SIM_EXAM_STORE` to use another directory), checks every file's SHA-256 against the release manifest and points `assets/` at the read-only release. After switching to a commit with another lock, run it again. All commands below run from the repository root (prefix them with `uv run`, or activate `.venv`).

Inspect tasks and scenes (no GPU needed):

```bash
python -m sim_exam tasks                          # tasks and their levels
python -m sim_exam scene show P3 --level 2        # print an initial scene as YAML
```

Build the renderer once. A policy observes through the rendered work cameras, so this comes before the first run; it needs the NVIDIA DLSS SDK and a few other build dependencies ([docs/environment.md](docs/environment.md#offline-renderer)):

```bash
export DLSS_SDK_DIR=/path/to/DLSS                 # https://github.com/NVIDIA/DLSS
scripts/build-renderer.sh
```

Run a policy on the GPU — here the bundled example that holds the arms still:

```bash
python -m sim_exam run P3 --level 1 --policy examples.hold_policy --device cuda:0 --output data/runs/p3-l1-hold
```

- The result is in `data/runs/p3-l1-hold/summary.json`: `status` and the scores P, Q and SR.
- The same directory holds the initial scene, the 14-D actions, the measured trajectory, a per-step trace, camera previews and the run provenance `provenance.json`.
- Choose the GPU with `CUDA_VISIBLE_DEVICES`. The first run compiles Warp kernels and is noticeably slower.

Render a preview video:

```bash
python -m sim_exam render data/runs/p3-l1-hold --video
```

Videos are written to `data/runs/p3-l1-hold/offline/overview/` (`trajectory.mp4` and `trajectory.webp`). Previews are for viewing only; results come from `summary.json`.

## Common workflows

### Write your own policy

A policy is a Python module that defines `make_policy(task)`, returning a callable that maps one observation to one 14-D command; optional module constants choose the action mode and control frequency:

```python
ACTION_MODE = "joint"  # joint | joint_sample | tcp | delta_tcp
FREQUENCY = 10  # commands per simulated second


def make_policy(task):
    def act(observation):
        ...  # observation["cameras"], ["proprioception"], ["joint_positions"], ["instruction"]
        return command  # 14 values: left arm then right arm

    return act
```

```bash
python -m sim_exam run example --policy my_policy --device cuda:0 --output data/runs/example-mine
```

The policy only observes and acts; the simulation advances through `env.step` and nothing else. The tutorial, observation and action definitions and the Piper hardware limits a policy must respect are in [docs/writing-policies.md](docs/writing-policies.md).

### Evaluate VLA and world-action models

The policy is loaded by an [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) policy server; RoboShadow is the environment client. It sends only camera images, the instruction and proprioception, and executes the joint targets or end-effector poses it gets back:

```bash
python -m sim_exam xpolicylab P3 --level 1 --policy-name Pi_05 --host 10.0.0.5 --port 19000 --device cuda:0 --output data/runs/p3-l1-pi05
```

XPolicyLab is a pinned submodule (`xpolicylab/XPolicyLab`). Dependencies, the observation and action mapping, and the policy-server environments and launch scripts are in [docs/xpolicylab.md](docs/xpolicylab.md).

### Batch evaluation

Evaluate one policy on a set of seeds for every task and level and aggregate per task-level. The policy can be one served by XPolicyLab, your own `--policy` module, or the zero-action baseline (`hold`: both arms keep their initial command), which serves as the reference line:

```bash
python -m scripts.eval.plan data/evals/p3-hold --policy-kind hold --policy-id hold --tasks P3 --seeds 5   # seed table
python3 -m scripts.eval.submit data/evals/p3-hold --workers 2    # submit Slurm worker jobs, one GPU each
python3 -m scripts.eval.report data/evals/p3-hold --markdown     # per task-level report
```

- `plan` writes the evaluation directory and the seed table; workers claim episodes, run them and record the outcomes; `report` averages only episodes that ran to completion under the scorer and flags unfinished task-levels.
- `worker`, `submit` and `report` use only the Python standard library and run on the host `python3`; `python3 -m scripts.eval.worker EVAL --slots 2` runs episodes on a local GPU without Slurm.
- A single baseline episode: `python -m sim_exam hold P3 --level 1 --device cuda:0 --output data/runs/p3-hold`.

The workflow, directory format, status and averaging rules and how to run from frozen code are in [docs/batch-evaluation.md](docs/batch-evaluation.md).

### Change a task

1. Edit `sim_exam/tasks/<id>/task.yaml` (numbers and layouts) or the task code.
2. Run `python -m sim_exam scene export <ID>` to rewrite the scene snapshots and review the `scenes/*.yaml` diff.
3. Run `python -m sim_exam docs` to refresh the generated blocks in the docs.
4. Run the task's tests.

Fields and physics profiles are described in [docs/task-config.md](docs/task-config.md); the full checklist is in [AGENTS.md](AGENTS.md).

### Assets

Assets are versioned, read-only releases kept outside Git, in an asset store (`SIM_EXAM_STORE`). To change them, create a development tree with `assets dev`, edit it, publish a new release with `assets publish`, and commit the updated `assets.lock.json` together with the code that uses it. See [docs/assets.md](docs/assets.md).

### Tests

```bash
scripts/check.sh              # ruff, formatting, release hygiene, tests that need no GPU, whitespace check
scripts/check.sh --all        # also the GPU and renderer tests
```

- Tests that need a GPU, the renderer or generator inputs are marked `gpu`, `render` or `sources`; without those they are skipped with a reason. `python -m pytest tests` works too.
- `check.sh` runs in parallel with pytest-xdist: one process per CPU for CPU tests (`CHECK_JOBS` overrides), one per GPU for GPU and renderer tests, then the tests that need two GPUs.
- GPU physics is not bitwise reproducible across processes, so a case whose result sits right at a threshold can occasionally fail; find the cause instead of loosening the check.

## Repository layout

```text
sim_exam/
  __main__.py              command line: tasks scene run xpolicylab hold teleop replay render review assets docs
  paths.py  io.py          file locations (assets, data, caches, renderer) and atomic writes
  core/                    scene model and hashes, workstation, physics, control, contacts, cameras and observations, scoring
  tasks/<id>/              task.yaml, scene generation, task mechanisms and scoring, scenes/ snapshots, README.md
  episodes/                run, xpolicylab, hold, teleop, the episode recorder policy_episode, replay, provenance
  review/                  offline rendering, videos and WebP, the T2 review plugin
  asset_store.py           asset releases: download link verify dev status publish pack pull
  docgen.py                generated blocks in the docs
examples/                  example policy modules
scripts/assets/            asset generators and importers
scripts/eval/              batch evaluation: seed table, worker, Slurm submission, report
scripts/benchmark/         simulation and online-camera performance tests
scripts/build-renderer.sh  offline renderer build
scripts/freeze-code.sh     freeze a commit into a code directory for long jobs
xpolicylab/                XPolicyLab benchmark root: robot config, environment entry point, policy-server requirements and scripts, submodules
third_party/simphysica         SimPhysica physics engine and rendering submodule (nests SimOptica)
tests/                     mirrors the package layers: core/ tasks/ episodes/ review/, plus assets/ batch/ architecture/ docs/
docs/                      topic documents
assets.lock.json           locked asset release
```

`assets/` (a link to the asset release) and `data/` (run outputs and caches) are not tracked.

## Documentation

| Document | Contents |
|---|---|
| [AGENTS.md](AGENTS.md) | Rules for working in this repository: module ownership, hard rules, validation, Git (for people and coding agents) |
| [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | Third-party components and open-source licence notices |
| [docs/tasks.md](docs/tasks.md) | Task index |
| [docs/evaluation.md](docs/evaluation.md) | Evaluation design: abilities and difficulty, observations and actions, scoring, anti-shortcut constraints |
| [docs/writing-policies.md](docs/writing-policies.md) | Writing your own policy module |
| [docs/xpolicylab.md](docs/xpolicylab.md) | Evaluating VLA, WAM and other observation-based policies with XPolicyLab; policy-server environments |
| [docs/batch-evaluation.md](docs/batch-evaluation.md) | Batch evaluation: seed tables, evaluation directories, workers and Slurm, status and averages, the zero-action baseline |
| [docs/architecture.md](docs/architecture.md) | Package layers, scene model and hashes, physics, control, contacts, scoring, episode directories |
| [docs/robot.md](docs/robot.md) | Workstation, cameras, Piper parameters and controller, hardware limits, reach, collision models |
| [docs/task-config.md](docs/task-config.md) | `task.yaml`, physics profiles, scene snapshots |
| [docs/real-replay.md](docs/real-replay.md) | R1–R9 real-to-sim tasks, teleoperation replay and known limits |
| [docs/assets.md](docs/assets.md) | Asset releases, the lock file, development trees and licences |
| [docs/rendering.md](docs/rendering.md) | Rendering paths, offline rendering and task review |
| [docs/environment.md](docs/environment.md) | Installation, the asset store, renderer build, environment variables, running on a cluster |

## Data and licences

- Run outputs are written to `data/` by default and are not tracked.
- Asset releases are distributed separately from this repository. Sources and licences of third-party models are recorded in each asset directory's `ATTRIBUTION.md` or manifest; see [docs/assets.md](docs/assets.md).
