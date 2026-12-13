# Environment: installation, assets, renderer and troubleshooting

This page covers everything needed to run RoboShadow on a workstation or a GPU cluster: requirements, installing the Python environment, obtaining the assets, building the offline renderer, the environment variables the code reads, running long jobs under Slurm, and the checks to run before sending a change.

## Requirements

- Linux x86_64 with an NVIDIA GPU and a CUDA-capable driver. Physics (Warp, the rigid-body solver, Newton) runs on CUDA; the offline renderer uses Vulkan, so the driver must ship a Vulkan ICD. DLSS (used by the renderer) additionally needs the driver's `libnvidia-ngx.so`.
- [uv](https://docs.astral.sh/uv/). The Python version is pinned to 3.12 (`.python-version`, `requires-python = "==3.12.*"`); uv installs it automatically.
- `git` with submodule support, and `tar`/`ssh` if you copy assets from another machine (see [Asset store](#asset-store)).

A GPU is required for simulation, rendering and the GPU tests. Scene inspection (`python -m sim_exam tasks`, `scene show`) and the CPU tests run without one.

## Installation

```bash
git clone --recurse-submodules https://github.com/CSCG-FIT/roboshadow.git
cd roboshadow
uv sync --locked
```

- Submodules: `third_party/simphysica` ([SimPhysica](https://github.com/CSCG-FIT/simphysica), the physics engine) and `third_party/simoptica` ([SimOptica](https://github.com/CSCG-FIT/simoptica), the renderer). For an existing clone: `git submodule update --init`. The parts of XPolicyLab and PyRUA-Lean that RoboShadow uses are ordinary directories under `xpolicylab/` ([xpolicylab.md](xpolicylab.md#layout)).
- `uv sync --locked` installs the dependencies pinned in `uv.lock` and the default dependency groups, `dev` (pytest, pytest-xdist, ruff) and `planning` (cuRobo, torch). Dependencies are exact versions because the physics results depend on them.
- Optional groups:

  | Group | Install | Purpose |
  |---|---|---|
  | `assets` | `uv sync --locked --group assets` | asset generators (coacd, manifold3d, networkx, vhacdx) |
  | `xpolicylab` | `uv sync --locked --group xpolicylab` | the XPolicyLab WebSocket client for `python -m sim_exam xpolicylab` |

- `uv.lock` resolves packages from a PyPI mirror (`pypi.tuna.tsinghua.edu.cn`). If that mirror is unreachable from your network, re-lock against your own index (`uv lock --default-index <URL>`) and expect an unrelated diff in `uv.lock`; the version pins do not change.
- `simphysica` (the SimPhysica physics engine) is installed in editable mode from the `third_party/simphysica` submodule. The transitive dependencies it declares are blanked by `[[tool.uv.dependency-metadata]]`, equivalent to `pip install --no-deps -e`; the dependencies actually used at run time are all locked by this repository's `uv.lock`. Do not run the solver's own `uv sync` in this environment.
- In the commands in these docs, `python` means the project interpreter: `.venv/bin/python` or `uv run python`.

First checks:

```bash
python -m sim_exam tasks                  # tasks, levels and settings
python -m sim_exam assets download        # see the next section
python -m sim_exam scene show P3 --level 2 --variant 1
```

### Physics and renderer dependency boundary

| Layer | Pinned by | Interface required |
|---|---|---|
| RoboShadow | the `third_party/simphysica` and `third_party/simoptica` gitlinks; Python 3.12 and `uv.lock` | `RigidSimulation` per-substep graph observers, device contact/coupling-force buffers |
| Physics runtime | Newton 1.4.0 (modelling and I/O), Warp 1.16.0, the local rigid-body / collision / XPBD / SPH solvers of `third_party/simphysica` | CUDA physics; no-slip; monitoring reductions and pinned-memory readback captured in the same graph |
| Offline rendering | the `third_party/simoptica` gitlink ([SimOptica](https://github.com/CSCG-FIT/simoptica)) | calibrated projection, transmission, D1+I4 and real spp, independent per-camera history slots with first-frame warm-up, shader/pipeline caches, resident service (`simoptica_service`) |
| Native build | `SimOptica` bundles all its header-only third-party libraries; offline builds add the toolchain archive | Vulkan, Slang, DLSS, CUDA interop, pybind11 (DLSS and CUDA interop are optional in SimOptica but required here); the built Python extension must match the interpreter that imports it |

SimPhysica's demo dependencies do not enter this project; `dependency-metadata` empties its transitive requirements and this project uses the locked versions above. The physics is computed by the local Warp solvers and collision pipeline in `third_party/simphysica` and does not depend on an external rigid-body solver package; all dependency versions are locked by `pyproject.toml` and `uv.lock`. Changing a submodule is not the same as changing a Python physics package.

A remote branch does not change a gitlink. When updating, push the SimPhysica or SimOptica commit first, then move its pointer in this repository. Afterwards run `git submodule update --init`, `python -m sim_exam assets link` (and `uv sync --locked`), and rebuild the renderer. `git submodule status --recursive` lists the commits; run and render provenance records the versions actually used.

## Asset store

Assets (models, textures, URDFs, collision meshes, cards, fonts) are not in the Git repository. They are distributed separately as **read-only, versioned releases**; `assets.lock.json` in the repository names the release (and the SHA-256 of its `MANIFEST.json`) that the checked-out code expects. The release/lock/dev-tree model is described in [assets.md](assets.md).

A release is a directory `<store>/assets/releases/<release>/` with `MANIFEST.json`, a `RELEASE` marker and the asset files. Releases are published on Hugging Face, in the dataset repository [`CSCG-FIT/roboshadow-assets`](https://huggingface.co/datasets/CSCG-FIT/roboshadow-assets). After cloning, download the locked release once:

```bash
python -m sim_exam assets download                     # fetch the locked release, verify it, link <repo>/assets
python -m sim_exam assets verify                       # SHA-256 of every file (--quick: sizes only)
```

- `download` fetches the release named in `assets.lock.json` (about 6 GB) into `$SIM_EXAM_STORE/assets/releases/<release>/`. It checks the downloaded `MANIFEST.json` against the SHA-256 in the lock, downloads the release's tar archives one at a time, checks each archive's SHA-256, unpacks only the files the manifest lists, checks every file's SHA-256 against the manifest, makes the release read-only and links `<repo>/assets` to it. Peak extra disk use is one archive (about 1 GB). Files that an older release in the store already has are hard-linked instead of downloaded, so after a commit that changes the lock only the changed archives come over the network. An interrupted download resumes where it stopped when you run the command again.
- It needs only Python's standard library and HTTPS access to `huggingface.co`. `HF_ENDPOINT` selects a mirror (for example `HF_ENDPOINT=https://hf-mirror.com`); `HF_TOKEN`, or the token stored by `hf auth login`, is sent to the Hub (and only to the Hub host) for a private or gated repository. `--revision` picks a branch, tag or commit of the dataset repository, `--repo` another repository, and `--url` any other location with the same layout: an HTTP(S) base URL or a local directory (for example a copy made with `git clone` or `hf download`). Nothing is trusted without the checks above, whatever the source.
- `SIM_EXAM_STORE` defaults to `~/.local/share/roboshadow`; set it before `download` to keep releases elsewhere. Run `python -m sim_exam assets link` after switching to a commit that changes `assets.lock.json` (or `download` again if that release is not in the store yet). `link` fails if the release named in `assets.lock.json` is missing from the store or its manifest does not match the lock.
- To use an asset tree directly, without a store, set `SIM_EXAM_ASSETS=/path/to/release` (or to a development tree, see [assets.md](assets.md)). `verify` then checks that directory.
- `python -m sim_exam assets pull HOST` copies the locked release over `ssh` from a machine that already has it (`--remote-store PATH` gives its store path). It reads the remote manifest and checks it against the lock, transfers only missing files as one `tar` stream, hard-links files that an older local release already has, verifies every SHA-256, makes the release read-only and links it. Both ends need `tar`; you need key-based `ssh` access to the host.
- The generators in `scripts/assets/` need their raw inputs in `$SIM_EXAM_SOURCES` (default `$SIM_EXAM_STORE/sources`); these are only needed to regenerate assets, not to run tasks, and they are not distributed.

## Offline renderer

The work cameras a policy observes through, review videos and high-quality renders all use the Python module `simoptica` from `third_party/simoptica`. Build it once before the first policy run or render, after a fresh clone, and after the `third_party/simoptica` pointer changes:

```bash
scripts/build-renderer.sh            # --clean rebuilds from scratch
```

- The renderer is always built with DLSS Ray Reconstruction and CUDA interop (`ENABLE_DLSS=ON`, `ENABLE_CUDA_INTEROP=ON`). `sim_exam` renders every camera with DLSS on the CUDA device it simulates on, and a module built without either is rejected when the renderer starts; there is no DLSS-free mode.
- By default the script runs `SimOptica/scripts/build_linux.sh`, which takes the build dependencies from the machine: CMake 3.22 or newer and a C++20 compiler (GCC 11 or newer); Vulkan headers 1.3.260 or newer with the loader (a Vulkan SDK, `VULKAN_SDK`); the Slang SDK (`SLANG_ROOT`); the NVIDIA DLSS SDK from <https://github.com/NVIDIA/DLSS>, under NVIDIA's own licence (`DLSS_SDK_DIR`); a CUDA toolkit 12 or newer (`CUDAToolkit_ROOT`); and pybind11 in the Python environment or as sources (`SIMOPTICA_PYBIND11_DIR`). None of them is downloaded by the build. The builds used for validation took Vulkan-Headers 1.4.362, Slang 2026.8, DLSS SDK 310.5.0, pybind11 2.13.6 and CUDA 13.
- With an offline toolchain archive, located by `SIM_EXAM_TOOLCHAIN` (default `$SIM_EXAM_STORE/toolchain/renderer-deps-2026.09.27`; the archive's `README.md` records sources and versions), the build dependencies (Vulkan headers and loader, Slang, DLSS, pybind11) come from the archive and the CUDA runtime from a local CUDA toolkit (`SIM_EXAM_CUDA_TOOLKIT`); the build then needs neither network access nor root access.
- The build output is in `third_party/simoptica/_bin/Release` (`simoptica.cpython-*.so` with the runtime shaders and shared libraries). The libraries it loads are copied into the same directory and the runpath is `$ORIGIN`, so no `LD_LIBRARY_PATH` is needed.
- SimOptica keeps persistent Slang SPIR-V and Vulkan pipeline caches by default, in `simoptica_pipeline_cache` under the system temporary directory. A mismatching driver or device, or a corrupt cache, is rebuilt automatically. The caches only shorten start-up; they do not change the frame's spp.
- To render the same scene repeatedly, use the resident renderer service `simoptica_service` ([rendering.md](rendering.md#resident-renderer)).
- The online policy cameras reuse one Vulkan/DLSS context in the process and switch scenes per environment; the standalone review commands run in their own process. Both share the loading of the `simoptica` module. The native context cannot be re-created in a process, so a scene must be closed before switching; the GPU is selected at first initialisation, and switching GPU needs a new process.
- If rendering fails with `NGX Error: NVSDK_NGX_Result_FAIL_FeatureNotSupported`, the driver's `libnvidia-ngx.so` is not visible to the process (inside a container, add it to the NVIDIA library list that exposes driver libraries).

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `SIM_EXAM_ASSETS` | `<repo>/assets` | asset root; point it at a development tree to use local changes |
| `SIM_EXAM_STORE` | `~/.local/share/roboshadow` | directory holding `assets/releases/` and `sources/` |
| `SIM_EXAM_SOURCES` | `$SIM_EXAM_STORE/sources` | raw inputs of the asset generators |
| `HF_ENDPOINT` | `https://huggingface.co` | Hugging Face host or mirror for `assets download` |
| `HF_TOKEN` | the token `hf auth login` stored, if any | Hugging Face token for `assets download` from a private or gated repository |
| `SIM_EXAM_DATA` | `<repo>/data` | run outputs; caches in `data/cache/`; policy-server environments default to `data/envs/` ([xpolicylab.md](xpolicylab.md#policy-server)) |
| `SIM_EXAM_RENDERER` | `third_party/simoptica` | renderer sources and build directory |
| `SIM_EXAM_TOOLCHAIN` | `$SIM_EXAM_STORE/toolchain/renderer-deps-2026.09.27` | renderer build dependencies (`build-renderer.sh`) |
| `SIM_EXAM_CUDA_TOOLKIT` | the first that exists of `/opt/cuda-toolkit/nvidia/cu13`, `$SIM_EXAM_TOOLCHAIN/../cuda-toolkit/nvidia/cu13`, `/usr/local/cuda` | CUDA toolkit (headers and `libcudart.so*`) for a renderer build from the toolchain archive with CUDA interop |
| `SIM_EXAM_RENDERER_VALIDATION` | `0` | `1` turns on the Vulkan validation layers in the renderer (debugging) |
| `SIM_EXAM_XPOLICYLAB` | `<repo>/xpolicylab/XPolicyLab` | use another XPolicyLab checkout, for example one with more policies ([xpolicylab.md](xpolicylab.md#layout)) |
| `SIM_EXAM_CHECKOUT_CACHE` | `~/.cache/roboshadow` | shared SimPhysica and SimOptica checkouts used by `freeze-code.sh` (`<name>/<sha>`) |
| `SIM_EXAM_SIF` | unset | container image path recorded in a batch plan's runtime (only if you run inside an Apptainer image); falls back to `APPTAINER_CONTAINER` |
| `CUDA_VISIBLE_DEVICES` | all GPUs | which GPUs the process sees; `cuda:0` in code is the first visible one |

The application does not read `.env` files. Slurm variables (`SLURM_JOB_ID`, `SLURM_JOB_GPUS`, `SLURM_JOB_END_TIME`, …) are read only by the batch-evaluation worker.

## Running on a Slurm cluster

Simulation and rendering need a GPU, so on a cluster they belong in jobs. Request at least one GPU per job; the GPU the scheduler grants is exposed through `CUDA_VISIBLE_DEVICES`, so `--device cuda:0` is the first granted GPU. Adapt partition names, time limits and memory to your site.

Interactive shell:

```bash
srun --gpus=1 --cpus-per-task=8 --mem=64G --time=01:00:00 --pty bash
```

Batch job running a policy from a frozen checkout (see below):

```bash
#!/bin/bash
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH -o /path/to/run-dir/logs/%x-%j.out
cd /path/to/run-dir/code                      # frozen code
python -m sim_exam run example --policy my_policy --level 1 --device cuda:0 \
  --output /path/to/run-dir/runs/example-$SLURM_JOB_ID
```

Evaluating a policy over a whole table of tasks, levels and seeds uses `scripts/eval` (`plan`, `worker`, `submit`, `report`), which runs workers as Slurm jobs; see [batch-evaluation.md](batch-evaluation.md). Batch evaluation writes one directory per evaluation; keep evaluations that must be compared together under one parent directory next to the frozen code. Output size is dominated by each episode's `trace.jsonl` and `trajectory.json` (about 8 MB for a 60 s episode at 10 Hz, 22–25 MB at 25 Hz), so do not put a full evaluation in a small home directory: point `SIM_EXAM_DATA` and the output paths at bulk storage.

### Long jobs: freeze the code

Batch evaluations and multi-seed validation run for hours while the development checkout keeps changing. Do not run them from the development checkout. Commit, then freeze that commit into the output directory:

```bash
scripts/freeze-code.sh <commit> /path/to/run-dir/code
```

- The frozen directory is a shallow, standalone clone of the commit (about 10 MB, its own `.git`), not a worktree; tracked files are read-only. Runs from it record a clean commit in `provenance.json`, so every result traces back to that commit.
- `third_party/simphysica` and `third_party/simoptica` link to shared checkouts of the pinned commits (`~/.cache/roboshadow/<name>/<sha>`, `SIM_EXAM_CHECKOUT_CACHE` overrides the root), created on first use from the local submodule objects or, without them, from the submodule URL. The renderer build (`_bin`) is copied from any checkout that built the same renderer commit; if none exists, the script prints the build command. `assets` is linked to the release named in the frozen `assets.lock.json`, taken from `$SIM_EXAM_STORE`.
- Only committed code can be frozen. To validate uncommitted changes, commit them on a branch first.
- Keep the frozen directory with the results it produced, and delete them together.

## Testing

```bash
scripts/check.sh            # ruff, format check, release hygiene, CPU tests, git diff --check (about 5 minutes on 16 CPUs)
scripts/check.sh --gpu      # also tests that need a GPU
scripts/check.sh --render   # also tests that need the built offline renderer
scripts/check.sh --all      # everything (about 14 minutes on two GPUs and 16 CPUs)
```

- Tests whose GPU, renderer or generator inputs are missing are skipped with a reason, not failed. They carry the pytest markers `gpu` (`gpu(count=2)` needs two visible devices), `render`, `sources` and `xpolicylab`.
- `check.sh` uses pytest-xdist (from the `dev` group): CPU tests on `CHECK_JOBS` workers (default: all CPUs), then GPU and renderer tests on one worker per visible GPU, each seeing only its own device; two-GPU tests run last in one process. `PYTHON` overrides the interpreter.
- GPU physics is not bit-reproducible across processes. A test near a pass/fail threshold can flip between runs; check whether the failure is near the threshold before looking for a cause, and never loosen a threshold to hide it.
- A skipped group is not a passed group: when a check could not run for lack of a GPU or renderer, say so.

## Simulation performance benchmarks

The benchmark scripts use the locked dependencies, the released assets and `third_party/simphysica`, and keep each task's default backend, robot, mechanism, contact parameters and substep length. They measure throughput, not success rates, and never relax step size, contacts or checks.

```bash
python scripts/benchmark/suite.py --steps 20 --warmup 5 --repeats 3 --output data/performance/default-suite
```

This runs every task at L1–L3. `--tasks S1 P3` and `--levels 1` select a subset, `--seed` selects the scene, `--device` the visible device, `--timeout` caps wall-clock time per scene (default 1800 s). The output directory must not exist. Each scene runs in its own process; a failure or timeout keeps the log, continues with the next scene and makes the suite exit non-zero. Output: per-scene `benchmark.json`, logs and result checkpoints, plus `suite.json` and `suite.csv`. A single scene can be run with `scripts/benchmark/runtime.py`.

Measurement uses `env.step()` with no actions, advancing 0.1 s per step, without rendering or task scoring. First initialisation (including kernel compilation) and warm-up are timed separately; three consecutive segments follow in the same environment, with GPU synchronisation before and after each, including mechanism hooks, contact monitoring and state snapshots. It reflects the throughput of the initial scene at rest and of autonomous mechanisms, not the load during grasping, assembly or pouring.

For a manipulation load, `scripts/benchmark/actions.py` first records the 200 Hz controller nodes from a finished episode's `trace.jsonl` (no physics advance), then replays them from the recorded initial state through `env.step`; timing excludes planning and rendering but includes mechanisms, contact monitoring and snapshots:

```bash
python scripts/benchmark/actions.py record EPISODE --output RECORDING
python scripts/benchmark/actions.py replay RECORDING --linear-solver direct --output BASELINE
python scripts/benchmark/actions.py replay RECORDING --linear-solver block --output CANDIDATE
python scripts/benchmark/actions.py replay RECORDING --linear-solver pcg --solver-code SOLVER_SNAPSHOT --output ITERATIVE
```

`--steps` measures a prefix; `--solver-code` selects another committed solver checkout, and `--linear-solver pcg` needs that checkout to provide the sparse Newton linear-solver adapter. Output records the code commit, assets, original scene hash, trajectory checksum and final measured state.

- `control_steps_per_second`: completed 0.1 s environment steps per second.
- `physics_frames_per_second`: rigid-body substeps per second, computed from the simulated time advanced divided by the rigid substep length; fluid substeps do not count as rigid frames. The snapshot's `physics_frame` only counts `runtime.step()` calls and is stored separately as `runtime_frames`.
- `realtime_factor`: simulated seconds per wall-clock second (1 is real time).
- Summaries are medians over segments; raw timings, advance, final state, scene hash, commit, software versions, GPU and asset release are in the per-scene records.

Before measuring, make sure the GPU is idle. Compare across versions with the same device, seed, parameters and assets, interleaving runs; tasks with different substep lengths cannot be compared on physics FPS alone. To compare a solver branch, check it out in `third_party/simphysica`; the per-scene records' `solver` (commit and dirty flag) and `solver_path` show which code was loaded.

### Compute options and fallbacks

These optimisations keep the physics step, materials, contact distance, iteration caps and task thresholds unchanged. Each can be switched in the scene's `config.params` for comparison:

| Parameter | Default | Fallback |
|---|---|---|
| `block_solve` | `false` (`true` for T1 L1–L3) | factorises the current Hessian by independent contact blocks; `false` uses the full factorisation, and small systems keep the original path automatically |
| `sph_neighbor_cache` | `true` | `false` re-traverses neighbours on every IISPH iteration |
| `sph_prune_contacts` | `true` | `false` uses the original fluid contact candidate traversal |
| `narrow_phase_cooperative` | `true` | `false` restores per-thread convex-hull scanning; CPU, small hulls and partial-warp configurations fall back automatically |
| `narrow_phase_block_dim` | `64` | `null` uses Newton's default thread block size |
| `narrow_phase_num_threads` | `null` (Newton chooses) | a positive integer fixes the total thread count |
| `compact_handoff_observation` | `true` | `false` (T3) restores a full snapshot every substep |

Hessian blocking changes the order of floating-point operations and can change the quality score of long trajectories, so the global default keeps the full solve and T1 L1–L3 enable blocking explicitly in `task.yaml`. For other tasks, set `scene.config["params"]["block_solve"] = True` before creating the environment. Blocks are recomputed from each current matrix; if any block exceeds 32 degrees of freedom the world falls back to the full solve on the GPU. Newton models with a non-elliptic friction cone use the full factorisation from the first solve so the incremental update cache stays valid. The IISPH cache lives only inside one pressure solve with fixed positions and falls back to the original traversal above 128 neighbours per particle. The fluid candidate queue is rebuilt on every collision and, on overflow, all original candidates are traversed; contacts are never truncated. T3 is still sampled every physics substep; the cable end elastic forces are computed in one kernel launch with the three-sample bandwidth per end and the reaction forces kept; the T3 compact observation computes centroid offsets, finger-origin velocities and two-finger averages in double precision on the GPU, normalises quaternions as the full snapshot does and reads the current gripper target. The observation is read-only, so contact-force thresholds, gripper-closed thresholds and the cooperation evidence rules are unchanged. Fluid pipelines with non-unit-scaled meshes use the original contact path to preserve the signed-distance behaviour of open meshes; rebuild the pipeline after changing mesh geometry or scale, as Newton requires for its precomputed mesh bounds. The narrow phase keeps Newton's automatic thread count; the parameter also affects mesh-triangle contacts, and fixing it to a small value slows dense-mesh scenes such as B2. These switches select a computation; measurement accuracy and full-trajectory behaviour must be validated separately, and FPS never substitutes for success rate.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `GnuTLS, handshake failed` while cloning submodules | HTTPS access to GitHub is restricted: `git config --global url."git@github.com:".insteadOf https://github.com/`, then `git submodule update --init` |
| `Asset root … is missing` | assets are not linked: run `python -m sim_exam assets download` (or `assets link` if the locked release is already in `SIM_EXAM_STORE`) |
| `… does not match assets.lock.json` | the local release differs from the lock: you switched commits without re-linking, or the release was modified (`assets verify`) |
| `Build SimOptica's simoptica module first` | build the renderer ([Offline renderer](#offline-renderer)) |
| a test is skipped with `needs 2 visible CUDA device(s)` | tests marked `gpu(count=2)` need two visible GPUs; tests missing a GPU, renderer or generator inputs are skipped with a reason |
| a physics test passes and fails intermittently | GPU physics is not bit-reproducible across processes; check whether the result is near the pass threshold and find the cause rather than loosening it |
| `task.yaml` reports "is text" | PyYAML reads `5e-05` as a string; write `5.0e-05` |
| CUDA initialisation fails in one job but not others on the same cluster | a faulty GPU: note the node and GPU index, report it to the administrators and exclude that node when resubmitting |
| `NGX Error: NVSDK_NGX_Result_FAIL_FeatureNotSupported` | see the DLSS note in [Offline renderer](#offline-renderer) |

The same code and assets can produce different scene hashes on different CPUs: OpenBLAS and NumPy select kernels per CPU, which can change the last bits of calibration rotations, geometric inertia and convex-hull face order. Compare scene fields first, then run snapshot checks in a computation environment that matches the committed snapshots; do not rewrite snapshots in bulk because of an environment difference. To force the same CPU code path for a light scene check, set these variables for that process only:

```bash
OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 \
NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512F,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL,AVX512_SPR \
  python -m sim_exam scene show B2 --level 2
```

This changes neither the scene definition, the hash algorithm nor the scoring precision.
