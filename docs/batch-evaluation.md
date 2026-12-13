# Batch evaluation

A batch evaluation runs one episode of one evaluated subject (a policy with its weights, a policy module, or the zero-action baseline) for every cell of a "task × level × seed" table and aggregates the results per task-level. Each episode is still run by `python -m sim_exam xpolicylab`, `run` or `hold` and scored by the same scorer ([evaluation.md](evaluation.md#scoring)); `scripts/eval/` only draws the seed table, hands the episodes to GPUs on a Slurm cluster, records how every attempt ended, and aggregates.

| Step | Command | Where it runs |
|---|---|---|
| Plan: draw the seed table, write the evaluation directory and `eval.json` | `python -m scripts.eval.plan` | the simulator's Python (it generates scenes) |
| Run: claim episodes, start policy servers, run, record the outcome | `python3 -m scripts.eval.worker` | the compute node's host `python3`; one worker uses one GPU (two when the policy server has its own) |
| Submit: submit workers as Slurm jobs | `python3 -m scripts.eval.submit` | any node with `sbatch` |
| Report: per-task-level tables and reference lines | `python3 -m scripts.eval.report` | any `python3` |

- All four commands run from the root of a checkout (`scripts` has no `__init__.py`; they are started by module name).
- `worker`, `submit`, `report` and the `state` module they share use only the standard library, support Python 3.9 and never import `sim_exam`: a compute node's host Python may be a bare 3.9 without any packages. The worker starts the simulator only through the plan's `runtime.python`, once per episode.
- The layout of the evaluation directory, the claim rules and the status rules live in one place, `scripts/eval/state.py`; every other module reads and writes through it.
- An evaluation directory holds plain files only: no locks, pipes or resident processes. A separate monitoring tool can import `scripts/eval/state.py` and read the same files.

## What is evaluated

The plan's `policy.kind` decides which command each episode runs:

| `kind` | Episode command | Actions | Cameras | Purpose |
|---|---|---|---|---|
| `xpolicylab` | `python -m sim_exam xpolicylab` | joint targets or end-effector poses returned by the policy, 25 Hz by default | the three work cameras are rendered for every observation; needs a built renderer | a policy served by XPolicyLab ([xpolicylab.md](xpolicylab.md)) |
| `policy` | `python -m sim_exam run --policy MODULE` | 14-D commands of the module's `make_policy(task)`, in its `ACTION_MODE` at its `FREQUENCY` (default `joint`, 10 Hz) | the three work cameras are rendered for every observation; needs a built renderer | your own policy module ([writing-policies.md](writing-policies.md)) |
| `hold` | `python -m sim_exam hold` | the scene's initial joint commands and gripper openings, 10 Hz by default | no observations, no renderer needed | zero-action baseline: what doing nothing scores |

`policy.id` is the display name of what is evaluated (policy plus weights, e.g. `ACT@untrained-s0`); reports and reference lines call the evaluation by it.

### Zero-action baseline `hold`

```bash
python -m sim_exam hold TASK --output DIR [--level N] [--seed S] [--variant V] [--split train|test] [--device cuda:0] [--frequency 10]
```

- Every action is the scene's initial command: `joint1`–`joint6` of both arms in `scene.robots` and the commanded gripper openings, left arm first, executed with `env.step(..., action_mode="joint")` until the scorer ends the episode (usually `timeout`).
- The commands are the scene's initial values, not measured ones: an arm at rest sits slightly below its target, and taking the measured joint angles as the next target would let the arm sink slowly.
- `--level`, `--seed`, `--variant` and `--split` default to 1, 0, 0 and `test`, as for `run`; `--frequency` has the same requirements as for `xpolicylab`. The output directory must be new or empty.
- The episode directory has the layout of `xpolicylab` (`policy_id` is `hold`, the `kind` in `provenance.json` is `hold`), with `progress.json` and `progress.jsonl` but no previews ([architecture.md](architecture.md#progress-and-preview-files)).
- Exit status: 0 when SR = 1, else 1. The baseline normally ends `failed` with exit status 1.

### Policy module `policy`

```bash
python -m sim_exam run TASK --policy MODULE --output DIR [--level N] [--seed S] [--variant V] [--split train|test] [--device cuda:0] [--max-steps N] [--camera-size WxH]
```

- `MODULE` is importable from the episode's working directory (`runtime.code`) or from the plan's `--client-pythonpath`, and defines `make_policy(task)`; the returned callable maps one observation (`env.observe()`) to one 14-D command. The module's `ACTION_MODE` and `FREQUENCY` decide how the commands are executed, so the plan records no frequency for this kind ([writing-policies.md](writing-policies.md)).
- The episode directory has the layout of `xpolicylab` and `hold` (`policy_id` is the module name, the `kind` in `provenance.json` is `run`), with progress files, previews every 2 simulated seconds and the observed camera videos.
- Exit status: 0 when SR = 1, else 1. A module that is not found, lacks `make_policy`, or sets an invalid `ACTION_MODE` or `FREQUENCY` (or a frequency the scene cannot execute) makes the command exit with 2 before any episode starts, without `summary.json`; the batch records such attempts as `error`.

## Seed table

For every task-level, `plan` takes the first `--seeds` seeds from `--first-seed` on whose scene generates:

1. It calls `generate_scene(task, level, seed, split=SPLIT)` without a variant and records the goal variant the seed draws (`scene.selected_goal`). The episode runs that seed with that variant, so every episode is one well-defined scene. Note that this differs from the `--variant 0` default of the `run` and `hold` command lines.
2. A seed whose scene raises is listed under `skipped` in `eval.json` (task, level, seed, error) and the next seed takes its place. The scan stops at `first + 3 × count + 10`; a task-level that still has fewer than `count` seeds is planned anyway and listed under `short` in the plan's output. If not a single seed generates, `plan` fails and creates nothing.
3. Each row also records `timeout_s`, `bonus_s`, `time_mode` and the number of goal variants. `timeout_s` comes from the generated scene, so levels that set the time limit per scene (M2, M1 L3) can have different limits for different seeds.
4. `--tasks all` means the 18 benchmark tasks; `example` and the real-replay tasks R1–R9 are included only when named. Every level of a task is planned; `--levels` filters the graded tasks.
5. With a `--frequency` (given or by default), every scene must be able to execute it, otherwise `plan` fails (requirements in [xpolicylab.md](xpolicylab.md#running)). A policy module's frequency is checked when its episode starts.

`--split` picks the asset split ([evaluation.md](evaluation.md#seeds-splits-and-goal-variants)): evaluate on `test` (the default), keep `train` for training data. The default first seed 1000 keeps evaluation scenes apart from the low seeds used during development (scene snapshots use seed 0).

The seed table records no `scene_hash`: the same scene can hash differently on different CPU types ([environment.md](environment.md#troubleshooting)). Each episode's `summary.json` carries the hash of the scene it actually ran, and the report lists it per episode. Two evaluations are comparable scene by scene only with the same code, assets, split, first seed and seed count.

## A complete evaluation

The example evaluates an ACT served by XPolicyLab, with the zero-action baseline as reference line. `B` is the directory of this batch of evaluations.

### Preparation

```bash
B=/path/to/batch
scripts/freeze-code.sh <commit> $B/code
cd $B/code
```

- An evaluation takes hours, so the episodes run from frozen code (see "Running from frozen code"). To try a few episodes, work directly in the development checkout and put the evaluation directory under `data/evals/`.
- The `xpolicylab` kind also needs an XPolicyLab checkout, the environment-side client packages, the policy server's Python environment and the weights ([xpolicylab.md](xpolicylab.md#policy-server)). The frozen directory has none of these; they are given below by absolute path.

### Plan

`plan` generates scenes in several processes (54 task-levels with 20 seeds each take about half a minute with 16 processes). Run it with the simulator's Python, e.g. in a short CPU job:

```bash
python -m scripts.eval.plan $B/evals/hold --policy-kind hold --policy-id hold --tasks all --seeds 5
```

The evaluated policy takes this evaluation as its reference line. The worker substitutes `{port}`, `{code}` and `{xpolicylab}`:

```bash
DEV=/path/to/dev-checkout
CKPT=/path/to/checkpoint
python -m scripts.eval.plan $B/evals/act \
  --policy-kind xpolicylab --policy-id 'ACT@<weights>' --policy-name ACT --checkpoint $CKPT \
  --camera-size 640x360 --tasks all --seeds 5 \
  --xpolicylab $DEV/xpolicylab/XPolicyLab --client-pythonpath $DEV/data/xpl-site \
  --server-command "POLICY_ENV=$DEV/data/envs/ACT TORCH_HOME=$DEV/data/cache/torch SIM_EXAM_XPOLICYLAB={xpolicylab} {code}/xpolicylab/scripts/serve_policy.sh ACT {port} ckpt_dir=$CKPT" \
  --reference hold=$B/evals/hold
```

A policy module is planned the same way; `--client-pythonpath` names the directory it is imported from when it is not inside `runtime.code`:

```bash
python -m scripts.eval.plan $B/evals/mine --policy-kind policy --policy-id 'mine@v3' \
  --policy-module my_policy --client-pythonpath /path/to/my/policies \
  --tasks all --seeds 5 --reference hold=$B/evals/hold
```

- `$DEV` is the development checkout holding XPolicyLab, the client packages and the policy environment. Its XPolicyLab must be the commit this repository pins (`git submodule update --init xpolicylab/XPolicyLab`, [xpolicylab.md](xpolicylab.md#changing-the-pinned-commit)), which fixes ACT's temporal aggregation: upstream ACT fails once it has executed 5000 actions, which is 200 simulated seconds at 25 Hz, and 20 of the 54 task-levels have longer time limits (counted on a plan with the `test` split and seeds 1000–1019); the failed server is unusable afterwards.
- ACT's `ckpt_dir` holds `policy_last.ckpt` and `dataset_stats.pkl`. To exercise the pipeline without trained weights, use the checkpoint from "Checking the pipeline with an untrained ACT".
- `plan` prints one JSON line on standard output: the evaluation directory, the number of task-levels, episodes and skipped seeds, the task-levels that are short of seeds, and the commit of the code that runs the episodes and whether it is clean.
- An evaluation directory is created once and `eval.json` is never rewritten; to change a plan, plan a new directory.

### Run

Workers cooperate only through the evaluation directory and can be added or removed at any time. Submit them as Slurm jobs:

```bash
python3 -m scripts.eval.submit $B/evals/hold --workers 4 --time 2-00:00:00
python3 -m scripts.eval.submit $B/evals/act --workers 8 --time 2-00:00:00 --partition gpu
```

Or run one worker on a GPU of your own (debugging, a trial run, or a policy server provided elsewhere):

```bash
srun --gpus=1 --cpus-per-task=16 --mem=120G --time=04:00:00 python3 -m scripts.eval.worker $B/evals/hold --slots 2
```

- A job has to hold an episode's wall limit. With the default limit an episode with a 60 s time limit needs 110 minutes, so an hour-long job holds no benchmark episode; a 4-hour job holds time limits up to 156 s, and 40 of the 54 benchmark task-levels have longer ones. The longest, B2 L3 (1200 s), needs about 27 hours; a 12-hour job leaves out every level with a time limit above 516 s (P1 L2/L3, all three B2 levels, P4 L3, S2 L3, T1 L2/L3, S3 L2/L3, M1 L1/L2, T2 L2/L3). Evaluating only some tasks, or planning a smaller wall limit, makes shorter jobs usable (see "Wall-clock limit, retries and errors"). `submit` says how many episodes a job of the given length cannot hold.
- When the plan is written on one node and submitted from another, wait a minute before submitting: on a shared filesystem `eval.json` can take tens of seconds to appear on other nodes (see "Known behaviour").

### Policies behind a remote API

Policies that compute behind a remote API, such as closed VLMs and agents, are planned with `--inference remote`. The server (`--server-command`) is the process on the node that forwards XPolicyLab's calls to the API, or the session calls the API itself (`open_session`, see [xpolicylab.md](xpolicylab.md#episode-loop-and-clock)):

```bash
python -m scripts.eval.plan $B/evals/agent \
  --policy-kind xpolicylab --policy-id '<model>@api' --policy-name <policy> --camera-size 640x360 \
  --inference remote --wall-per-sim 200 --tasks all --seeds 5 \
  --xpolicylab $DEV/xpolicylab/XPolicyLab --client-pythonpath $DEV/data/xpl-site \
  --server-command '<server forwarding to the API, listening on {port}>' --reference hold=$B/evals/hold
python3 -m scripts.eval.submit $B/evals/agent --workers 4 --slots 4 --time 2-00:00:00
```

- Such a plan may run several episodes on one GPU (`--slots`), and within an episode the simulation runs on while an answer is pending; neither changes the result, both save wall time. A local model (including one on another GPU of the same node) cannot be planned this way: it competes with the simulation for resources, and its measured latency grows.
- The number of slots is bounded by GPU memory, GPU compute, CPUs and memory, estimated from what an episode uses (see "Timing and size"); the API's concurrency limit counts too: each slot has at most one request waiting for an answer, so GPUs × slots requests may wait at once.
- A policy server that puts a large model on the GPU itself limits the slots by its memory (by default every PyRUA-Lean server loads its own SAM3, 6.4 GiB of GPU memory, two slots per card). Move such models into a separate service shared by all slots: for PyRUA-Lean see [xpolicylab.md](xpolicylab.md#shared-sam3-service). The service address goes into `--server-command` (it cannot change once in `eval.json`), and the service is submitted separately with `xpolicylab/scripts/submit_sam3.sh`, not as a job of `scripts.eval.submit`.
- Raise `--wall-per-sim` for a slow API (200 above is only an example); how to estimate it, latency fluctuations and retries after HTTP 429 are covered under remote inference in [xpolicylab.md](xpolicylab.md#remote-inference).

### A policy server on a GPU of its own

A large local model and a heavy scene may not fit together on one 24 GB card: the episode crashes when the renderer initialises DLSS (the log shows `NGX Error: NVSDK_NGX_Result_FAIL_PlatformError`, exit status -5, no `summary.json`), because simulation, rendering and model share GPU memory (S4 L3 has many objects; an InternW0 server on the same card crashed two episodes out of three). Plan with `--server-gpu own` then:

```bash
python -m scripts.eval.plan $B/evals/big --policy-kind xpolicylab ... \
  --server-command '<server command listening on {port}>' --server-gpu own --tasks S3,S4 --seeds 5
python3 -m scripts.eval.submit $B/evals/big --workers 4 --time 2-00:00:00
```

- `submit` asks for two GPUs per worker; the worker sets the episodes' `CUDA_VISIBLE_DEVICES` to the first and the servers' to the second, and the episodes still use `--device cuda:0`. Do not set `CUDA_VISIBLE_DEVICES` in the server command.
- This only makes room for the model; it does not change timing: the same model measured the same median inference time both ways (InternW0 0.70 vs 0.73 s, OpenWAM 0.93–0.98 vs 0.95 s), so plans with `wall` latency stay comparable. Slots follow the rules of "Policies behind a remote API": a `local` plan runs one episode per GPU.
- A model that fits uses the default `shared`; do not take GPUs you do not need.

### Progress and reports

```bash
squeue -u $USER -o '%i %P %j %T %M %L'
tail -n 5 $B/evals/act/workers/*/worker.log
python3 -m scripts.eval.report $B/evals/act --markdown
python3 -m scripts.eval.report $B/evals/act --output $B/act-report.json
```

- A report can be made at any time. While the evaluation is unfinished, task-levels that miss episodes are marked `incomplete` and their numbers carry a `*`; they are not results for the whole table.
- When a worker ends, the last line of its log gives the counts of the whole evaluation. `slurm/<job name>-<job id>.out` is the job's output and contains the worker's log too.
- An unfinished evaluation (job time limit, cancellation, node failure) continues when another batch of workers is submitted: episodes with results are not rerun, and lost or failed attempts are retried within `max_attempts`.

## Commands

### plan

```bash
python -m scripts.eval.plan EVAL_DIR --policy-kind xpolicylab|policy|hold --policy-id ID --tasks all|P1,P3,... --seeds COUNT [options]
```

| Option | Default | Effect |
|---|---|---|
| `EVAL_DIR` | required | a new evaluation directory; an existing one is refused |
| `--policy-kind`, `--policy-id` | required | the kind and display name of what is evaluated |
| `--tasks` | required | `all` (the benchmark tasks) or comma-separated task IDs |
| `--levels` | `1,2,3` | filters the levels of graded tasks; a single-setting task always contributes its one setting |
| `--seeds COUNT` | required | seeds per task-level |
| `--first-seed` | 1000 | first seed |
| `--split` | `test` | asset split |
| `--frequency` | 25 for `xpolicylab`, 10 for `hold` | actions per simulated second; not for `policy` (the module's `FREQUENCY` decides) |
| `--checkpoint` | none | path or label of the weights, recorded only |
| `--max-attempts` | 2 | attempts per episode; after that an error or a lost attempt is final |
| `--wall-base`, `--wall-per-sim` | 1800, 80 | wall limit = `base + per_sim × timeout_s` (seconds) |
| `--reference LABEL=DIR …` | none | other evaluation directories shown as reference lines, several allowed; `DIR` is read as typed in the shell (relative to the current directory) and stored relative when it shares the evaluation's parent directory; a directory without `eval.json` yet only gets a note on the terminal, not a refusal (the reference can be planned later) |
| `--name`, `--description` | directory name, empty | name and description of the evaluation |
| `--jobs` | the available CPUs, at most 32 | processes generating scenes |
| `--code` | the checkout running `plan` | the checkout that runs the episodes. The seed table always comes from the checkout running `plan`, so another one must generate the same scenes |
| `--renderer` | `SIM_EXAM_RENDERER`, or the built renderer in this checkout | the `SimOptica` directory; required for `xpolicylab` and `policy` |
| `--client-pythonpath` | for `xpolicylab`: `<data root>/xpl-site` when it exists | `PYTHONPATH` of an `xpolicylab` or `policy` episode: the environment-side client packages ([xpolicylab.md](xpolicylab.md#dependencies)), or where the policy module and its packages are found. Ignored for `hold` |
| `--python` | the Python running `plan` | the Python that runs the episodes as `PYTHON -m sim_exam …`: an interpreter (for a virtual environment, its `bin/python`; the path is kept unresolved), or a wrapper script that runs one inside a container image. The worker checks that it is executable on the compute node |
| `--sif` | `SIM_EXAM_SIF` or the current Apptainer image, `null` outside one | the container image the episodes run in, passed to them and to the policy servers as `SIM_EXAM_SIF`; the plan resolves symlinks and stores the actual file |

A plan written inside an Apptainer image records that image in `runtime.sif`, so workers submitted later do not pick up another image from the submitting shell (mixing different versions of the runtime image at start-up). A worker refuses to start when the image is missing on its node. A plan made with a local interpreter records `null`, and the worker removes `SIM_EXAM_SIF` from the episodes' environment.

Options of `--policy-kind policy` only:

| Option | Default | Effect |
|---|---|---|
| `--policy-module` | required | the module defining `make_policy(task)`, e.g. `examples.hold_policy`; a dotted module name, not a file path |
| `--camera-size` | the scene's resolution (benchmark tasks 1280×720, R1–R9 1920×1080) | work camera resolution `WIDTHxHEIGHT`, both even; a size the episode command refuses is refused when planning |

Options of `--policy-kind xpolicylab` only:

| Option | Default | Effect |
|---|---|---|
| `--policy-name` | required | `XPolicyLab/policy/<name>` |
| `--action-type` | `joint` | `joint` or `ee`, as the server expects |
| `--camera-size` | the scene's resolution | as for `policy` |
| `--preview-period` | 2 | simulated seconds between previews, 0 for none |
| `--latency` | `wall` | simulated time one call of the policy takes: its measured wall time (`wall`), 0 (`zero`), a fixed number of seconds per request, or `tokens:RATE,OVERHEAD` (charged from the model calls and output tokens the session reports; [xpolicylab.md](xpolicylab.md#episode-loop-and-clock)). Only `wall` together with `--inference local` limits a GPU to one episode |
| `--replan-after`, `--align` | none; `start`, or `time` with `--replan-after` | when the next action chunk is requested and from which action a new chunk starts, as above |
| `--depth-calibration` | off | adds `--depth-calibration` to the episode command: the observation also carries the top camera's depth and the cameras' intrinsics and extrinsics ([xpolicylab.md](xpolicylab.md#depth-and-camera-calibration---depth-calibration)); PyRUA-Lean needs it |
| `--timeout-scale` | 1 | multiplies every episode's time limit (bonus time unchanged); the seed table's `timeout_s` and the wall limit grow with it, and the episode command gets `--timeout-scale`. Results are not comparable with evaluations under the tasks' own limits; the report says so in the policy line and in reference notes |
| `--start-pose` | `scene` | adds `--start-pose ready` to the episode command: both arms start from the real station's ready pose ([xpolicylab.md](xpolicylab.md#running)), which changes every episode's `scene_hash` |
| `--inference` | `local` | where the policy computes: on this node (`local`) or elsewhere, e.g. behind the API of a closed VLM or agent (`remote`). A `remote` plan may run several episodes per GPU, and the simulation runs on while an answer is pending ([xpolicylab.md](xpolicylab.md#episode-loop-and-clock)); a local model must be `local` |
| `--server-command` | none | shell command that starts one policy server per slot; must contain `{port}` and may use `{slot}`, `{code}`, `{xpolicylab}` and `{eval}`. Without it the worker connects with `--url` to servers started elsewhere |
| `--ready-timeout` | 900 | seconds to wait for a server's port to accept connections |
| `--server-gpu` | `shared` | where started servers compute: on the worker's GPU next to simulation and rendering (`shared`), or on a second GPU of their own (`own`: every worker job asks for two GPUs, see "A policy server on a GPU of its own"). Only with `--server-command` |
| `--xpolicylab` | `SIM_EXAM_XPOLICYLAB` or the submodule | the XPolicyLab checkout; it must hold the policy's `deploy.py` |

A bad argument exits with status 2 and creates nothing.

### worker

```bash
python3 -m scripts.eval.worker EVAL [--slots 2] [--url ws://HOST:PORT] [--max-episodes N] [--stagger 10] [--exclusive TASK,...]
```

| Option | Default | Effect |
|---|---|---|
| `--slots` | 2; 1 for a plan with `latency` `wall` and `inference` `local`; one per URL with `--url` | episodes running at once on the GPU. A plan with `latency` `wall` and `inference` `local` allows only 1: a second episode on the card would slow the policy's inference down and change its result. A plan with `inference` `remote` is not limited and may run more than 2, up to what GPU memory, CPUs and memory allow (see "Policies behind a remote API") |
| `--url` | none | a policy server started elsewhere, one per slot, the option repeated; only for `xpolicylab` plans without `--server-command` |
| `--max-episodes` | unlimited | claim at most this many attempts |
| `--stagger` | 10 | seconds between the starts of two slots and of two episode processes |
| `--exclusive` | none | tasks whose episodes have the GPU to themselves, comma separated: while one runs, the worker's other slots claim nothing, and one is claimed only when every other slot is idle. The names must be tasks of the plan |

Each slot repeats:

1. When the plan has `policy.server`, it starts a policy server of its own: it picks a port that no other worker on the node uses, runs the command with its placeholders filled in through `bash -c` in `runtime.code`, writes its output to `server-<slot>.log` and waits until the port accepts a connection. Every slot has its own server, because an XPolicyLab policy keeps the state of the current episode in one global model. The server command must stay in the foreground: the worker watches the process it started, accepts the port only from a process in that process's session, and ends the whole session when it is done.
2. It claims the next claimable episode (see "Status and means"), unless the job's remaining time cannot hold that episode's wall limit plus a 120 s margin.
3. It runs the episode command with `runtime.python` in `runtime.code`, with standard output and standard error in `logs/<episode>.a<k>.log`. The log's first line is the complete command the worker ran, to check the code, environment and options of the attempt. It cannot be rerun as it is: it has to run in `runtime.code` (`python -m sim_exam` imports from the current directory first), `--output` must be a new directory (the episode command does not write into a directory with content), `SIM_EXAM_DATA` and `WARP_CACHE_PATH` must be your own directories (they point into the worker's temporary directory, removed when the episode or the worker ended), and an `xpolicylab` episode's `--url` must name a free server.
4. When the episode process has ended it writes `result.json`. Every claimed attempt gets one, however it ended; an attempt whose `claim.json` cannot be written after the claim is recorded as `launch_failed` on the spot.

The plan alone decides the episode command's environment; nothing is inherited from the job:

```text
env -u SIM_EXAM_ASSETS SIM_EXAM_REPO=<code> [SIM_EXAM_SIF=…]
    [SIM_EXAM_RENDERER=…] [SIM_EXAM_XPOLICYLAB=…] [CUDA_VISIBLE_DEVICES=<the job's first GPU>]
    SIM_EXAM_DATA=<worker's temporary directory> WARP_CACHE_PATH=<this process's copy of the Warp kernel cache>
    [PYTHONPATH=<client_pythonpath>] <python> -m sim_exam <command> TASK --level L --seed S
    --variant V --split SPLIT --device cuda:0 --output EVAL/episodes/<id>/a<k> <options of the kind>
```

| `kind` | `<command>` and options |
|---|---|
| `xpolicylab` | `xpolicylab … --policy-name NAME --url ws://127.0.0.1:PORT --action-type T --frequency F [--camera-size WxH] --latency L [--replan-after K] --align A --inference I --preview-period P [--depth-calibration] [--timeout-scale X] [--start-pose ready]` |
| `policy` | `run … --policy MODULE [--camera-size WxH]` |
| `hold` | `hold … --frequency F` |

- A `runtime` entry that is `null` is removed from the environment rather than inherited from the job. `PYTHONPATH` is `client_pythonpath` for `xpolicylab` and `policy`, and removed for `hold`.
- `SIM_EXAM_DATA` points to the worker's own directory under the node's temporary directory (`TMPDIR`, else `/tmp`) and holds only render and reference-image caches; the episode data go to `--output`. Every episode process compiles kernels into its own copy of `~/.cache/warp`, removed when the episode ends; the whole temporary directory is removed when the worker ends. Why: see "Known behaviour".
- The policy server's command is the opposite: it inherits the job's environment as it is, except that `SIM_EXAM_SIF` is set from the plan's `runtime.sif` (removed when `null`), so a server that enters a container image (such as `serve_policy.sh` with `LAUNCHER`) runs the same image as the episodes.
- With `policy.server.gpu` `own`, the episode command's `CUDA_VISIBLE_DEVICES` is the job's first GPU and the server's the second; with `shared`, both keep the job's setting.

The worker rewrites `workers/<id>/heartbeat.json` every 5 s and logs to `workers/<id>/worker.log` and standard output.

| Exit status | Meaning |
|---|---|
| 0 | nothing left to do: no claimable episode, none fits in the job's remaining time, or `--max-episodes` reached. Failed or erroneous episodes do not change the exit status |
| 1 | the worker itself cannot work: a policy server does not come up or dies 3 times in a row, a `--url` accepts no connection within 15 s, 3 attempts in a row left no `summary.json` (the node or the configuration is broken; it stops rather than use up the retries; attempts ended at their wall limit or interrupted by a stop are not counted and do not break the row), or the evaluation directory keeps failing |
| 2 | bad command line, unreadable plan, `runtime.python` not executable, `runtime.code` missing, or fewer than two GPUs for a plan with `policy.server.gpu` `own` |
| 128 + signal | SIGTERM, SIGINT or SIGHUP: ends the running episodes and servers, records those attempts as `interrupted` and writes a last heartbeat (`state` `done`). After `scancel`, `sacct` shows the batch step as FAILED 143; that is expected |

### submit

```bash
python3 -m scripts.eval.submit EVAL --workers N --time TIME [--partition P] [--slots 2] [--cpus 16] [--mem 120G] [--name eval-<evaluation name>] [--exclude a,b] [--nice 0] [--exclusive TASK,...]
```

| Option | Default | Effect |
|---|---|---|
| `--workers` | required | jobs to submit, one GPU each; two each for a plan with `policy.server.gpu` `own` |
| `--time` | required | job time limit in a Slurm format (`2-00:00:00`, `04:00:00`, `90`) |
| `--partition` | the cluster's default | Slurm partition; without it no `-p` is passed |
| `--slots` | 2; 1, and only 1, for a plan with `latency` `wall` and `inference` `local` | passed to the workers |
| `--cpus`, `--mem` | 16, `120G` | CPUs and memory per job |
| `--name` | `eval-<evaluation name>` | job name, also the prefix of the output files in `slurm/` |
| `--exclude` | none | nodes not to use |
| `--nice` | 0 | lowers the jobs' priority |
| `--exclusive` | none | passed to the workers |

- Every job runs `scripts/eval/worker.sbatch`, which starts the worker with the node's own `python3` in the checkout that ran `submit`; the episodes use the plan's `runtime.code`.
- The job ids are printed one per line on standard output and appended to `EVAL/slurm/jobs.jsonl`.
- `submit` checks only that `--time`, `--cpus` and `--mem` are well formed; whether the cluster grants them is Slurm's decision. A malformed request, or no `sbatch` on `PATH`, exits with status 2 and submits nothing.
- If the wall limit of no claimable episode fits in the job's time, `submit` refuses; if only some do not fit, it warns, and these jobs leave them.
- It warns when `runtime.code` is not a frozen checkout.
- An `xpolicylab` plan without `--server-command` cannot be submitted as independent jobs: run the worker by hand with `--url` where the servers are reachable.
- Nothing claimable, or a failing `sbatch`, exits with status 1.

### report

```bash
python3 -m scripts.eval.report EVAL_DIR [--markdown] [--output FILE]
```

- By default it prints JSON (`schema` `sim_exam.eval-report.v1`): the plan, episode counts by status, one aggregate per task-level in `cells`, per-level and overall macro means in `levels` and `total`, one row per episode in `episodes` (status, scores, `scene_hash`, episode directory), and under `references` the same aggregates of every reference line. A reference line is aggregated over this evaluation's task-levels only; its `task_levels` says how many of them it covers (see "Reference lines").
- `--markdown` prints one table per level instead: a row per task with valid/planned episodes, Score (with standard error), P, Q, SR, time penalty, contact/drop/retry counts, protective-stop share, hand-press share, the policy's wall time per request (Latency s), the simulated time the robot waited for the policy (Wait s) and every reference line's Score (followed by that evaluation's own valid/planned count), then the macro-mean row. On a macro-mean row, when the reference's mean comes from a different number of tasks than this evaluation plans at that level, `; k/n tasks` follows the count. Below the tables come the episodes left out of the means with their reasons, and the seeds the plan skipped. Under "All settings" it also gives the summed usage of the policy reports and the `agent` each episode reported (when there is a `policy_report.json`).
- `--output` never overwrites a file.
- To read the status from a program, call `scripts.eval.state.eval_status(EVAL)`: it returns everything the report uses (`schema` `sim_exam.eval-status.v1`); the keys are documented in that module's docstring.

## The evaluation directory

```text
<EVAL>/
  eval.json                      the plan, written once by plan and never changed
  claims/<episode>/a<k>/         attempt k (from 1); made with mkdir, which is the claim
      claim.json                 who claimed it, written right after mkdir
      result.json                how the episode process ended, written after it exited
  episodes/<episode>/a<k>/       the attempt's episode directory (the episode command's --output)
  logs/<episode>.a<k>.log        standard output and standard error of the episode process
  workers/<worker>/
      heartbeat.json             the worker's state, rewritten atomically
      worker.log
      server-<slot>.log          output of the slot's policy server
  slurm/                         sbatch output <job name>-<job id>.out and jobs.jsonl
```

- An episode ID is `<task>-L<level>-s<seed>-v<variant>`, e.g. `P3-L1-s1000-v1`.
- A worker ID is `<Slurm job id or local>-<short host name>-<pid>`.
- `mkdir` is atomic on NFS: when workers on several nodes claim at once, exactly one creates `a<k>` and the others move on to the next episode.
- Whole files (`eval.json`, `claim.json`, `result.json`, `heartbeat.json`) are written atomically; readers never see half a file, and a file that cannot be read counts as not there yet.
- The directory holding evaluation directories (`$B/evals` above) can hold any number of them; reference lines point at each other with relative paths (`../hold`), so a batch can move as a whole.

### eval.json

`schema` is `sim_exam.eval.v1`. An `xpolicylab` plan (one episode row shown):

```json
{
  "schema": "sim_exam.eval.v1",
  "name": "act",
  "created_utc": "2026-10-13T16:49:46+00:00",
  "description": "",
  "policy": {
    "kind": "xpolicylab",
    "id": "ACT@untrained-s0",
    "name": "ACT",
    "action_type": "joint",
    "frequency": 25,
    "camera_size": "640x360",
    "preview_period_s": 2,
    "depth_calibration": false,
    "timeout_scale": 1,
    "start_pose": "scene",
    "checkpoint": "/abs/checkpoints/ACT-untrained-piper-joint-s0",
    "server": {"command": "… {port} …", "ready_timeout_s": 900, "gpu": "shared"},
    "clock": {"latency": "wall", "fixed_latency_s": null, "replan_after": null, "align": "start",
              "inference": "local", "token_rate": null, "call_overhead_s": null}
  },
  "split": "test",
  "seeds": {"first": 1000, "count": 5},
  "max_attempts": 2,
  "wall_limit": {"base_s": 1800, "per_sim_s": 80},
  "runtime": {
    "python": "/abs/venv/bin/python",
    "sif": null,
    "code": "/abs/checkout",
    "code_commit": "<commit>",
    "code_dirty": false,
    "frozen": true,
    "xpolicylab": "/abs/xpolicylab/XPolicyLab",
    "renderer": "/abs/third_party/simoptica",
    "client_pythonpath": "/abs/xpl-site"
  },
  "references": {"hold": "../hold"},
  "episodes": [
    {"id": "P3-L1-s1000-v1", "task": "P3", "level": 1, "seed": 1000, "variant": 1,
     "timeout_s": 60.0, "bonus_s": 30.0, "time_mode": "static", "goal_count": 2}
  ],
  "skipped": [{"task": "T1", "level": 2, "seed": 1003, "error": "ValueError: …"}]
}
```

| Key | Meaning |
|---|---|
| `policy.name`, `camera_size` | `xpolicylab`: the XPolicyLab policy; `policy`: the policy module. `null` for `hold` |
| `policy.action_type`, `preview_period_s`, `depth_calibration`, `timeout_scale`, `start_pose`, `server`, `clock` | `xpolicylab` only, `null` for the other kinds. `depth_calibration` is `true` or `false`; `timeout_scale` multiplies the time limits; `start_pose` is `scene` or `ready`. A plan written before one of these keys existed is read with the old behaviour (`false`, 1, `scene`); the file is not changed |
| `policy.clock` | how the policy's time is charged as simulated time: `latency` (`wall`, `zero`, `fixed` or `tokens`; `fixed_latency_s` is the seconds for `fixed`, else `null`; for `tokens`, `token_rate` is output tokens per second and `call_overhead_s` seconds per model call, else both `null`), `replan_after` (`null` for "when used up"), `align` (`start` or `time`) and `inference` (`local` or `remote`: where the policy computes); see [xpolicylab.md](xpolicylab.md#episode-loop-and-clock). `plan` writes the settings with their defaults resolved, and the worker passes them to the episode command as they are. A new plan must have this key. An `xpolicylab` plan written before it existed ran on a paused clock and is read as `{"latency": "zero", "fixed_latency_s": null, "replan_after": null, "align": "start", "inference": "local"}` (`null` for the other kinds); a clock without `inference` is read as `local`, one without `token_rate` and `call_overhead_s` with both `null`. The files are not changed, so older evaluations remain readable and usable as reference lines, whose notes then name the different clock |
| `policy.frequency` | action frequency of `xpolicylab` and `hold`; `null` for `policy` (the module's `FREQUENCY`) |
| `policy.server` | `null` means the worker needs `--url`; otherwise the server command, the seconds to wait for it and its GPU |
| `runtime.python` | the Python that runs `-m sim_exam` for every episode |
| `runtime.code` | the checkout that runs the episodes; `code_commit` and `code_dirty` are its commit and whether it had uncommitted changes when planned; `frozen` says it is a frozen directory of `scripts/freeze-code.sh` (it has `FROZEN.json`) |
| `runtime.sif`, `xpolicylab`, `renderer`, `client_pythonpath` | may be `null`; the corresponding environment variable is then not set |
| `references` | label → another evaluation directory, relative to this one or absolute; `hold` is the conventional label of the baseline |
| `episodes` | the seed table, grouped by task-level, seeds ascending |
| `skipped` | seeds skipped because their scene failed to generate |

### claim.json, result.json, heartbeat.json and jobs.jsonl

```json
{"episode": "P3-L1-s1000-v1", "attempt": 1, "worker": "22401-node09-31337", "job": "22401",
 "host": "node09", "slot": 0, "gpu": "0", "port": 31234, "claimed_utc": "…"}
```

```json
{"exit_code": 1, "wall_time_s": 123.4, "finished_utc": "…", "reason": null}
```

```json
{"worker": "22401-node09-31337", "job": "22401", "host": "node09", "pid": 31337, "gpu": "0",
 "partition": "gpu", "started_utc": "…", "updated_utc": "…", "state": "running", "left_s": 12345,
 "slots": [{"slot": 0, "port": 31234, "server": "ready", "server_pid": 4242,
            "episode": "P3-L1-s1000-v1", "attempt": 1, "episodes_done": 3}]}
```

- `claim.json`: `job` is `local` outside Slurm; `gpu` is the physical GPU index the job was given; `port` is the slot's policy server port, `null` without a server.
- `result.json`: `exit_code` is the episode process's exit status, negative when a signal ended it, `null` when the process could not start. A failed episode (SR = 0) exits with 1, which is a normal result. `reason` `null` means the process ended by itself; the other values are listed under "Wall-clock limit, retries and errors".
- `heartbeat.json`: `state` is `starting`, `running`, `draining` (claims nothing more and waits for its running episodes) or `done`; a slot's `server` is `none`, `starting`, `ready` or `dead`; `left_s` is the job's remaining seconds, `null` outside Slurm. **Whether a worker is alive is the modification time of this file**: alive within 120 s.
- `slurm/jobs.jsonl`: `submit` appends `{"job", "partition", "submitted_utc"}` for every job it submits (`partition` `null` for the cluster's default).

## Status and means

An attempt's status is decided in this order:

| Condition | Attempt status |
|---|---|
| the episode directory has a readable `summary.json` whose `error` is empty, and the score report has SR = 1 | `success` |
| the same with SR = 0 | `failed` |
| `summary.json` has a non-empty `error`, or no usable score report | `error` |
| no `summary.json`, but a `result.json` | `error` (the reason is `result.reason`, or "no summary.json") |
| neither, and the claiming worker is alive or the claim is younger than 60 s | `running` |
| neither, and the worker is no longer alive | `lost` |

Every episode command (`xpolicylab`, `run`, `hold`) sets `error` only for an exception or an interrupt before the scorer ended the episode; such an episode did not run to its own end and is no result.

An episode's status follows its latest attempt:

| Episode status | Meaning |
|---|---|
| `pending` | no attempt yet |
| `running` | the latest attempt is running |
| `success`, `failed` | the latest attempt ran to its own end under the scorer: **valid**, enters the means |
| `retry` | the latest attempt is `error` or `lost` and there were fewer than `max_attempts` attempts: waiting for a retry |
| `error` | the same, with the attempts used up: final, not in the means |

- `pending` and `retry` are claimable. Never-claimed episodes are claimed first, then retries, both round-robin over the task-levels (the first episode of every task-level, then the second, …), so a half-finished evaluation covers the whole table.
- Only valid episodes enter a mean. Every aggregate carries the counts of the other statuses, so the denominator is always visible; `error` episodes are listed in the report with their reasons, never averaged in as 0 and never silently dropped.
- An evaluation is `complete` when every planned episode is valid, and `finished` when nothing is `pending`, `running` or `retry`. A `finished` evaluation that is not `complete` has episodes that ended in a final error.

The aggregate of one task-level (an entry of `cells`):

| Key | Meaning |
|---|---|
| `planned`, `valid`, `success`, `failed`, `error`, `running`, `pending` | episode counts; this `pending` includes `retry` |
| `complete` | `valid == planned` |
| `Score`, `P`, `Q`, `SR`, `penalty` | means over the valid episodes; `penalty` is the points lost to lateness; `null` without valid episodes |
| `Score_sem` | standard error of Score, `null` below 2 valid episodes |
| `incidents` | mean counts per episode of `contact`, `drop` and `retry` (counted, not scored) |
| `protective_stop_rate` | share of episodes with a protective stop |
| `press_rate` | share of episodes with a hand press (`press`: a stretch with the hand overloaded beyond 50 N); presses are not scored |
| `termination` | termination reason → episode count |
| `sim_time_s`, `wall_time_s`, `wall_time_total_s` | mean simulated duration and mean episode wall time, and the sum of wall times |
| `latency_median_s`, `latency_p90_s` | the policy's wall time per request (the first left out): median over episodes of each episode's median, and of each episode's P90 (from `clock.latency_s` in `summary.json`; `null` for `policy` and `hold`) |
| `wait_s` | mean simulated time the robot waited for the policy (`clock.wait_s`) |
| `usage`, `usage_episodes` | key-by-key sums of the numbers under `usage` in the valid episodes' `policy_report.json` (`null` without any), and how many valid episodes have one |

An episode row also has `usage` and `agent`: from the latest attempt's `policy_report.json` (the server's answer to `trial_end`, [xpolicylab.md](xpolicylab.md#episode-directory)), the numbers under `usage` (tokens, cost) and the texts under `agent` (the code commit, runtime and model the policy reports). They are the policy's own record and change neither statuses nor scores; erroneous episodes do not enter the sums.

The per-level summaries (`levels`) and the total (`total`) are macro means over the task-settings with valid episodes, every task-setting weighing the same however many episodes it has; counts, `termination`, `wall_time_total_s`, `usage` and `usage_episodes` are summed. When `tasks_with_results` is below `tasks_planned` (for the total, `cells_with_results` below `cells_planned`), or `complete` is false, the number is not a result for the whole table.

Rows of single-setting tasks carry `single_setting: true` and a non-empty `setting_name`, with the internal `level` fixed at `1`. Their episode IDs are `TASK-s1000-v0`, the worker passes no `--level`, and the Markdown report groups them under `Single setting`. JSON `cells`, `episodes` and the matching `levels` summaries keep the marker; single settings are aggregated apart from graded L1, and one task cannot mix both modes or setting names. Reference lines match by mode too and never count another mode's results as coverage. When every task is single-setting, the plan's terminal summary lists `single_setting_tasks` instead of the level filter. Status and report read only this plan metadata and do not import the task library.

An evaluation does not promote level by level: every task-level runs the same number of seeds and is reported on its own; a higher level is never skipped because a lower one failed, and there is no task score that counts untested levels as 0.

## Reference lines

Every evaluation under `references` is a column in the report: its Score on the same task-level, with its own valid/planned count. All of a reference's numbers (counts, `complete`, per-task-level aggregates, per-level and overall macro means) are computed over the task-levels planned in this evaluation only; task-levels the reference has and this evaluation does not are left out, so both macro means in a row come from the same task-levels.

The conventional reference line is **`hold`, the zero-action baseline.** It answers "what does doing nothing score", and a policy's scores are to be read against it. It is not guaranteed to be 0: some levels have checkpoints that hold from the start or at the timeout, e.g. S4 L3 starts with P = 0.1, and one variant of P4 L2 reaches P = 0.15 at the timeout without any motion (see the READMEs of [S4](../sim_exam/tasks/s4/README.md#goals-and-scoring) and [P4](../sim_exam/tasks/p4/README.md#goals-and-scoring)); penalties can make it negative. Which levels are not 0 is in the baseline evaluation's report. Any other evaluation can be a reference too, e.g. an earlier checkpoint of the same policy.

When using reference lines:

- A reference should use the same split, first seed and seed count as the evaluated subject, so that every episode is the same scene. When they differ, the report says so in the reference's notes (e.g. `seeds 1000+5 instead of 1000+20`); the numbers are still shown but cannot be compared cell by cell. When both are `xpolicylab` with different clock settings it says that too (`clock … instead of …`): with the `zero` evaluation of a policy as reference of its `wall` evaluation, the difference is the cost of inference latency.
- An unfinished reference marks its cells with `*` and its own counts. When a reference directory cannot be read, the report says why and is otherwise complete.
- A reference's action frequency need not match the evaluated policy's: `hold` runs at 10 Hz by default.
- When a reference does not cover every task-level of this evaluation, the report says so: the reference line notes `covers k of the N task-levels evaluated here (not …)`, naming at most 8 missing ones; on a macro-mean row `; k/n tasks` follows the count, meaning the reference's mean at this level comes from k tasks with results while this evaluation plans n (this also happens while the reference has no valid episodes for some tasks yet); under "All settings" the reference's sentence reads `over k/N task-levels`, N being this evaluation's task-levels. In JSON every reference also has `task_levels`: `evaluated`, `covered`, `missing` (the missing tasks and levels) and `outside` (task-levels the reference has and this evaluation does not). For a cell-by-cell comparison, plan the reference with the same tasks and levels.

## Wall-clock limit, retries and errors

**Failed and error are different things.** `failed` is a result of the policy: the episode ran under the scorer to a timeout, a protective stop or a failure condition, SR = 0, and it enters the means. `error` means the episode did not run to its own end, and it stays out of the means:

| Source of the error | What it looks like |
|---|---|
| an exception or interrupt in the episode process: the policy server cannot be reached or drops the connection; the served policy returns an empty action chunk, missing fields, non-finite values or zero quaternions, or raises (for `xpolicylab`, including a `BaseException` that is not an `Exception`, such as `sys.exit`); a policy module raises an `Exception`; or the simulator fails (GPU memory, renderer, non-finite physics, I/O) | `summary.json` with a non-empty `error` |
| the worker ended it at the wall limit | `result.reason` `wall_limit`; the slot's policy server is replaced afterwards, since it may be what hung; not counted towards "the node is broken" |
| the policy server died and the episode did not end by itself within 30 s, or then exited non-zero | `server_died`; the server is restarted before the next claim |
| the worker was told to stop (`scancel`, job time limit, Ctrl-C) | `interrupted` |
| the episode process could not start (exit status 126 or 127, or a failed start) | `launch_failed` |
| the episode process exited by itself without leaving `summary.json` (crash, out of memory, CUDA initialisation failure, a policy module that cannot be loaded or exits the process) | `reason` `null`; the status gives "no summary.json" as the reason |
| the worker disappeared together with its episode (node failure, SIGKILL), no `result.json` | `lost` 120 s after its heartbeat stopped |

- The first row includes errors the policy causes itself: a policy that returns an empty chunk or an invalid action gets `error`, not 0 points. Such an episode usually fails again on retry, ends up in the list of episodes left out of the means, and its task-level stays `incomplete`. Read that list along with the means.
- **Retries**: `error` and `lost` episodes are queued again while they have had fewer than `max_attempts` attempts (default 2); the new attempt goes to `a<k+1>` and the old one is kept as it is. A valid result of a retry is the episode's result. An attempt without `summary.json` is retried only 90 s after its `result.json` was written (why: see "Known behaviour"). An interrupted attempt (`scancel`, Ctrl-C) counts too; an episode whose attempts are used up never runs again and the plan cannot change, so plan a larger `--max-attempts` when you expect to cancel and resume repeatedly.
- **Wall limit**: every episode process runs at most `base_s + per_sim_s × timeout_s` seconds from its start, by default `1800 + 80 × timeout_s`. It protects the infrastructure from hangs and is no scoring rule: scores depend on simulated time only.
- **Job length**: a worker claims only episodes whose wall limit plus 120 s fits in the job's remaining time. With the default limit an episode with a 60 s time limit needs 110 minutes: an hour-long job holds no benchmark episode, and a 4-hour job holds only time limits up to 156 s, which are 14 of the 54 benchmark task-levels (S1 L1/L3, P3 L1, P4 L1, S2 L1, all three D2 levels, D3 L1/L2, D4 L1, M2 L1/L2, T3 L3); the other 40 need longer jobs, up to about 27 hours for B2 L3 (1200 s). For shorter jobs, plan smaller `--wall-base` and `--wall-per-sim` using the ratios under "Timing and size".
- **A broken node**: after 3 attempts in a row without `summary.json`, the worker stops claiming and exits with 1, so a broken node cannot use up the retries of a whole plan. Attempts ended at their wall limit or interrupted by a stop do not count and do not break the row: they cannot leave a `summary.json` anyway, and they say the policy is slow or stuck or the job is ending, not that the node is broken. A policy that always exceeds its wall limit therefore does not stop the worker; only `max_attempts` bounds it: every episode runs its full wall limit `max_attempts` times and then ends as `error` (`wall_limit`).

## Episodes in flight

`episodes/<episode>/a<k>/` is the episode command's output directory. While running, `xpolicylab`, `run` and `hold` episodes write progress files ([architecture.md](architecture.md#progress-and-preview-files)):

| File | Updated | Purpose |
|---|---|---|
| `progress.json` | rewritten at most every 2 s of wall time, and once at the end | the episode's state so far: simulated time, action count, P, Q, Score, incident counts, whether it ended |
| `progress.jsonl` | one line appended per action | P, Q and Score over simulated time, and the steps that waited for the policy |
| `preview/` | one mosaic every `preview_period_s` simulated seconds (`xpolicylab`; `run` every 2 s) | small mosaic of the three camera images the policy received |
| `observed/` | one frame per action (`xpolicylab` and `run`) | full videos of the three cameras `top.mp4`, `left.mp4`, `right.mp4` in real time, ink, water surfaces and tea bags included; `index.jsonl` gives every frame's action count, simulated time and `observed` (whether the policy received the frame: steps that waited for the policy are rendered separately and not sent to it) |

- These are previews, not results: an episode's result is `summary.json` alone. Mosaics and video frames are copies of the observations the policy actually received, not rendered again and not interpolated.
- While an episode has no `summary.json`, `eval_status` puts the contents of `progress.json` under that episode's `progress`; the score columns come only from `summary.json`, so running numbers are never averaged by mistake.
- A failure to write progress, previews or videos (full disk, quota, a stale NFS handle) does not end the episode: it is reported once in the episode log, and that file is not written any more.

## Running from frozen code

An evaluation runs for hours while the development checkout keeps changing. As in [environment.md](environment.md#long-jobs-freeze-the-code), commit first, freeze the commit into the batch directory, and run `plan` and `submit` in the frozen directory:

```bash
scripts/freeze-code.sh <commit> $B/code
cd $B/code
```

- `runtime.code` is then the frozen directory, `frozen` is true and `code_commit` is a clean commit; every episode's `provenance.json` records the same commit, so results trace back to it. An evaluation run from a checkout with uncommitted changes is a smoke test only.
- The frozen directory has no `data/`, and its `xpolicylab/XPolicyLab` submodule is empty. `hold` is unaffected; a `policy` module outside the frozen code needs `--client-pythonpath`; the `xpolicylab` kind needs three things by absolute path:
  - `--xpolicylab`: a real XPolicyLab checkout (the directory must be named `XPolicyLab`, next to `env_cfg/`; see [xpolicylab.md](xpolicylab.md#layout)). Without it `plan` fails, as the frozen directory holds no policy's `deploy.py`. It should be the commit the frozen code pins (`git -C $B/code ls-tree HEAD xpolicylab/XPolicyLab` prints it); for ACT it must contain the fix described under "Plan".
  - `--client-pythonpath`: the directory of the environment-side client packages, needed unless the simulator's environment includes the `xpolicylab` dependency group.
  - `POLICY_ENV`, `TORCH_HOME` and `SIM_EXAM_XPOLICYLAB` in `--server-command`: the defaults of `serve_policy.sh` point into its own checkout's `data/` and submodule, which do not exist in a frozen directory, and the script exits with an error before starting anything. See "Plan" for the form.
- XPolicyLab itself is not frozen: leave the checkout given to `--xpolicylab` alone while the evaluation runs; every episode's `provenance.json` records its commit at the time and whether it had uncommitted changes (`policy.xpolicylab`).
- Keep or delete the frozen directory together with the evaluations it ran.

## Checking the pipeline with an untrained ACT

Without trained weights, an **untrained** ACT exercises the whole chain "policy server → environment client → worker → report". **Its scores mean nothing**: transformer and output heads are randomly initialised (the backbone is ImageNet's ResNet18), and the normalisation statistics are centred on the arms' home pose with standard deviation 0.05, so it only keeps both arms near the home pose. Any evaluation made with it must say `untrained` in its `--policy-id`, name and description, and its results must never be cited as ACT's.

```bash
srun --gpus=1 --cpus-per-task=8 --mem=48G --time=00:30:00 xpolicylab/scripts/build_policy_env.sh ACT
srun --gpus=1 --cpus-per-task=8 --mem=48G --time=00:10:00 data/envs/ACT/bin/python xpolicylab/scripts/act_untrained_checkpoint.py data/checkpoints/ACT-untrained-piper-joint-s0
```

```bash
python -m scripts.eval.plan data/evals/act-untrained --policy-kind xpolicylab --policy-id 'ACT@untrained-s0' \
  --policy-name ACT --checkpoint $PWD/data/checkpoints/ACT-untrained-piper-joint-s0 --camera-size 640x360 \
  --server-command 'bash {code}/xpolicylab/scripts/serve_policy.sh ACT {port} ckpt_dir={code}/data/checkpoints/ACT-untrained-piper-joint-s0' \
  --description 'UNTRAINED ACT: pipeline check, the scores mean nothing' --tasks example --levels 1 --seeds 2
python3 -m scripts.eval.submit data/evals/act-untrained --workers 1 --time 04:00:00
```

- The first command builds the server's Python environment (about a minute, about 3.9 GB), the second writes the checkpoint directory (about 320 MB; needs a GPU; the same `--seed` and `--action-std` reproduce it byte for byte). The scripts' options, environment variables and requirements on XPolicyLab are in [xpolicylab.md](xpolicylab.md#policy-server).
- This example runs in the development checkout, so the server command can use the default paths under `{code}`. With the default wall limit a 60 s episode needs 6600 s, so the job is longer than an hour.
- Episode times, server start-up and GPU memory are in the next section.

## Timing and size

Orders of magnitude for estimating wall limits and job counts, measured on a single RTX 4090; all these episodes ran their full 60 s time limit and ended with `timeout`. Estimate other tasks from their own backend and time limit.

| Evaluated | Scene | Setup | Wall time per episode |
|---|---|---|---|
| `hold`, 10 Hz | `example` L1, 60 s, XPBD backend | one GPU, two slots | episode process 278–295 s, of which the episode itself 233–247 s |
| `hold`, 10 Hz | P3 L1, 60 s, `rigid` backend | a single process | episode itself 45 s, whole command about 100 s |
| untrained ACT, 25 Hz, 640×360 | `example` L1, 60 s | one GPU, two slots, two servers | episode process 498–508 s, of which the episode itself 447–456 s; median time per policy call 30–36 ms (ACT is called for every action) |
| untrained ACT, 25 Hz, 640×360 | P3 L1, 60 s | one episode, one server | episode itself 239 s plus about 60 s start-up; median 29 ms |
| fake remote policy: the server sleeps 1 s per request, chunks of 25; 25 Hz, 640×360 | P3 L1, 60 s | one episode, `--inference local` and `remote` alternating on the same node | episode itself `local` 136.6–137.3 s, `remote` 112.2–114.1 s. 30 requests (the 29 timed ones about 29 s in total), the robot waited 754 steps, all executed while waiting for an answer under `remote` |
| the same, 3 s per request, chunks of 10 | P3 L1, 60 s | one episode | `local` 151.4 s, `remote` 102.2 s. 19 requests (the 18 timed ones 54 s), 1320 waiting steps, all executed while waiting for an answer |
| the same, 1 s per request, chunks of 25, `remote` | P3 L1, 60 s | one GPU, two slots, each with a server (worker) | episode itself 131.6–140.7 s, episode process 149–161 s; 4 episodes done in 5.5 minutes |

- The episode process takes 45–60 s longer than the episode itself: start-up, imports, model building and wrap-up, independent of the episode's length.
- With remote inference (`--inference remote`) the simulation runs on while an answer is pending, saving at most the duration of each call: the two groups above saved 23–25 s and 49 s, out of at most 29 s and 54 s of timed requests. They fall short because at the start of every chunk the simulation must render the observation and execute the policy's actions, which cannot overlap with the call. How much is saved depends on the share of waiting in an episode: the slower the API and the shorter the chunks, the more. Two such episodes on one GPU are each about 20% slower, for about 1.6 times the throughput of running them one after the other. In these groups the actions, every step's source and chunk number, the chunk-switching steps and every row of `inferences.jsonl` (except the timing columns) are identical to `local` (the fake server's actions depend only on the chunk number, not on the observation, so they can be compared step by step).
- With overlap, the measured latency is about 0.5–1 ms higher than paused: beyond the server's sleep, `local` median 1.9 ms, `remote` 2.4–3.7 ms, at most 4.9 ms.
- The first episode of a job on a node is markedly slower: the same `local` episode took 173 s the first time and 137 s afterwards. Do not compare wall times on a first episode.
- An ACT server started by the worker is ready after 26–36 s and uses about 1.1–1.2 GB of GPU memory; two slots with one server each fit on a 24 GB GPU. Check larger models yourself; a model that does not fit on one GPU next to the simulation ([xpolicylab.md](xpolicylab.md#model-weights)) cannot use `--server-command`: start its server elsewhere and give the worker `--url`.

Slots per 24 GiB RTX 4090 measured with PyRUA-Lean behind a remote model API (`--latency tokens:50,2 --inference remote`), with the policy servers sharing one SAM3 service ([xpolicylab.md](xpolicylab.md#shared-sam3-service)); the first row is the earlier setup with SAM3 loaded in every server. Each group is one worker limited to 16 CPUs and 120 GB, with episodes from the same plan (L1/L2 of P1, S1, P3, P4 and D2, 2 seeds each). The episode wall time is the mean over the 8 episodes all groups share, and the throughput is the slot count divided by it (episodes took 12–22 minutes on average, at most 39 minutes; most did not complete the task: this measures resources, not success):

| Slots | SAM3 | Episode wall time | Throughput per card | GPU utilisation mean / p90 | GPU memory mean / peak | Resident memory mean / peak | CPU cores (mean) |
|---|---|---|---|---|---|---|---|
| 2 | one per server | 707 s | 10.2 episodes/hour (1.00×) | 34% / 66% | 16.5 / 17.9 GiB | 11.3 / 13.2 GiB | 1.6 |
| 3 | shared service | 749 s | 14.4 (1.41×) | 48% / 79% | 6.0 / 7.1 GiB | 12.9 / 14.9 GiB | 2.3 |
| 4 | shared service | 826 s | 17.4 (1.71×) | 61% / 93% | 8.0 / 9.1 GiB | 17.1 / 19.0 GiB | 3.1 |
| 6 | shared service | 977 s | 22.1 (2.17×) | 75% / 100% | 11.9 / 13.1 GiB | 26.1 / 28.2 GiB | 4.5 |
| 8 | shared service | 1224 s | 23.5 (2.31×) | 89% / 100% | 16.2 / 17.2 GiB | 35.6 / 37.6 GiB | 6.3 |
| 10 | shared service | 1384 s | 26.0 (2.55×) | 95% / 100% | 20.5 / 21.7 GiB | 43.6 / 45.2 GiB | 8.4 |

- Each slot's simulation process uses about 2.0 GiB of GPU memory; each slot uses about 4.4 GiB of resident memory in all, of which the policy server is about 0.5 GiB and no GPU (with SAM3 in every server, each server took 6.4 GiB of GPU memory and 1.9 GiB of memory). GPU memory, memory and CPU grow linearly with the slots.
- **What sets the limit**: GPU memory sets the hard limit, 10 slots on a 24 GiB card (peak 21.7 GiB); 11 slots would need 23.7 GiB or more at 2.0 GiB each, leaving no margin, and were not tried. GPU compute sets the useful limit: from 6 slots on the p90 of the utilisation is 100%, and every further slot slows every episode (episode wall time 707 s with 2 slots, 977, 1224 and 1384 s with 6, 8 and 10); 6 to 8 slots add only 6% throughput, 8 to 10 add 10%. CPUs (8–10 cores for 10 slots, out of 16) and memory (45 GiB, out of 120 GB) are not the bottleneck; they would be at about 16 and 25 slots. The API's concurrency limit was not reached in these runs (at most about 24 requests at once, no HTTP 429); a full evaluation with 6–8 slots per card keeps a hundred or more requests waiting at once, so check the provider's limit beforehand.
- Longer episode wall times do not change results: with `remote` inference the simulation runs on while an answer is pending, and the `tokens` and `zero` clocks do not charge wall time. The `wall` clock charges the wall time of tool calls and simulation as simulated time; with more slots the simulation is slower and the charged time grows. That was not measured: measure your slot count first when using the `wall` clock.
- With the shared service instead of SAM3 in every server, the same 16 cards run 96 (6 slots) or 128 (8 slots) episodes at once instead of 32, and the whole evaluation takes about 0.46 or 0.43 of the time (episode wall time × 2 / slots, from the table). The longest episodes (high levels of P1 and S3, more than an hour and a half with 2 slots) are slower with more slots and bound the whole evaluation from below.
- A 60 s episode directory is about 8 MB for `hold` (600 actions) and 22–25 MB for a 25 Hz policy (1500 actions), mostly `trace.jsonl` and `trajectory.json`, growing with the number of actions.

## Known behaviour

Each item reads "symptom → cause → what to do".

- **A file just written appears late on other nodes**: an `eval.json` written on a compute node becomes visible on another machine only after 30–60 s, and `submit` reports "no eval.json"; a new file appeared 21–26 s late on another host → the NFS client caches directory contents, and a directory seen without the file keeps looking that way → the status rules leave margins: an attempt claimed less than 60 s ago counts as running (120 s while not even `claim.json` is visible), and a heartbeat younger than 120 s counts as alive. After planning, wait a minute before submitting from another machine.
- **A finished episode looks resultless**: another node sees `result.json` before the `summary.json` written earlier → as above, that node had looked into the episode directory before → an attempt without `summary.json` is retried only 90 s after its `result.json` was written; otherwise a valid result would be run again. Meanwhile the worker does not exit but waits to ask again.
- **`progress.jsonl` lags `progress.json` by tens of seconds**: seen from another host, the curve is up to 72 lines (about 30 s) behind the state → the lines are written but still in the compute node's page cache → the recorder `fsync`s `progress.jsonl` before every rewrite of `progress.json` (measured with `hold` on `example`; no lag since).
- **Episodes started in parallel corrupt caches**: compiling Warp kernels in parallel, processes fought over the metadata files of a kernel cache shared on NFS; reading the shared GLB cache failed during concurrent starts on several nodes → several processes write the same cache directory → every episode process uses its own copy of `~/.cache/warp`, every worker points `SIM_EXAM_DATA` at the node's temporary directory, and two episode processes start 10 s apart.
- **A policy server's port is taken by someone else**: loading a model takes from tens of seconds to minutes, and a chosen port cannot be held for the server meanwhile → workers on one node use even ports P and keep P + 1 bound as a reservation; when the port accepts connections but the listener is not the process this slot started, the worker restarts the server on another port rather than send an episode to someone else's program.
- **The end of an evaluation is slow**: most episodes are long done, and the last stretch runs only a few long episodes (tasks with long time limits, such as T1, T2 and B2), often two of them sharing one GPU → the slowest episodes set the length of the whole run; claims go round the task-levels, so the last round of a slow task starts late; two slow episodes in one worker share one GPU and its CPUs → submit with `--exclusive TASK,...` naming the slow tasks: their episodes then have a GPU to themselves while the other tasks still run two at a time.
- **Other accounts cannot read the evaluation directory**: directories written in jobs are `0700` and files `0600` → episodes and workers follow the process's umask, and some clusters set `077` in jobs whatever the submitting shell's umask is → to share results, run `chmod -R go+rX` on the evaluation directory afterwards.

## Fabricated evaluation directories

`python3 tests/eval_fixtures.py ROOT [--seeds N] [--live SECONDS]` writes three fabricated evaluation directories that reference each other (an XPolicyLab policy, the zero-action baseline and a policy module), with episodes in every state, without a simulator, a GPU or a container image; `--live` keeps their running episodes updating for that many seconds. All numbers are invented; they exist to test `scripts/eval` and to develop tools that read evaluation directories.
