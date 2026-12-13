# PyRUA_Lean

**Contributor:** PKU DAGroup | **Paper:** PyRUA-Lean | **arXiv:** [2610.01939](https://arxiv.org/abs/2610.01939) | **Original code:** https://github.com/DAGroup-PKU/PyRUA-Lean

`PyRUA_Lean` runs a code-writing agent as an XPolicyLab policy on RoboShadow. A language model writes Python against a small robot API (`robo`), one cell at a time, while the episode runs. Each motion call becomes a series of absolute end-effector pose actions. The same program-writing loop, primitives and prompt serve every task: nothing is tuned, routed or stored per task. There is no VLA and no training entry; SAM3 (segmentation) is the only model the policy side loads.

This copy serves `bench_name=sim-exam`, RoboShadow's bench: `env_cfg_type=piper`, `action_type=ee` and the robot `sim_exam`. XPolicyLab's `policy/PyRUA_Lean` links to this directory. Building the server environment, starting the server, running one episode and batch evaluation are described in RoboShadow's [docs/xpolicylab.md](../../../../../docs/xpolicylab.md#pyrua-lean). The observation must carry depth and calibration (`--depth-calibration`), so use RoboShadow's `python -m sim_exam xpolicylab` as the client, not XPolicyLab's `eval.sh`.

## Configuration

`deploy.yml` keys beyond XPolicyLab's shared set; `xpolicylab/scripts/serve_policy.sh` passes `robot=sim_exam action_type=ee wrap_up_s=600`, and further `key=value` arguments override the rest:

| Key | Role |
| --- | --- |
| `robot` | `sim_exam`: the robot the programs are written against |
| `primitives` | `no-vla` (this adapter serves no VLA) |
| `runtime`, `model` | the agent that writes the programs: `openai` (a chat-completions endpoint), `pi`, `codex` or `claude`, and the model's name there (or `PYRUALEAN_MODEL`) |
| `pi_bin`, `pi_config` | with `runtime: pi` (`model` as pi's `provider/id`; `reasoning_effort` is pi's thinking level): the `pi` executable and a directory holding pi's `auth.json` / `models.json` (or `PYRUALEAN_PI_BIN`, `PYRUALEAN_PI_CONFIG`) |
| `reasoning_effort`, `codex_bin`, `codex_home`, `claude_cli` | for the `codex` and `claude` runtimes: the reasoning effort (default `xhigh`), the `codex` executable, a clean `CODEX_HOME`, the `claude` executable; left out, `pyrualean.play`'s defaults |
| `max_turns`, `budget_s` | an episode's decision budget (model replies that call a tool) and its wall-clock limit in seconds |
| `images`, `feedback` | `on-demand`: the model sees a camera when its program asks for it; `pure`: a tool call returns what the program printed and nothing else |
| `openai_options` | passed to the endpoint with every request (`max_tokens`, `extra_body.reasoning_effort`) and `nudges`, the text-only replies tolerated before the episode is ended |
| `poll_s` | the longest the policy server holds one `get_action` before answering "wait" |
| `wrap_up_s` | the longest the verdict's acknowledgement waits for the episode's record to be written |
| `request_timeout_s` | the client's longest wait for one answer (900 s); keep `wrap_up_s` below it |
| `result_dir` | where each episode's record is written |

Environment variables: `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `PYRUALEAN_MODEL` (above); `SAM3_CHECKPOINT_PATH`, SAM3's `sam3.pt`; `PYRUALEAN_SAM3_SERVICE`, a shared SAM3 service used instead of loading SAM3 in the server; `PYRUALEAN_RESULT_DIR` overrides `result_dir`.

## Notes

- **What the policy reads.** RoboShadow's XPolicyLab observation with `--depth-calibration`: the three colour images, the top camera's depth, every camera's intrinsics and camera-to-world pose, both arms' measured TCP poses, joint angles and gripper openings, and the instruction. No scene, goal poses, object poses or success signal: the policy server is a separate process that sees only the observation.
- **What the model is told.** One text for every task (`src/pyrualean/knowledge/sim_exam-novla.md`): frames and units, how the primitives behave, the guarded stop and how an episode is judged. It holds no task recipes. The API reference is generated from the docstrings of `src/pyrualean/sim_exam.py`.
- **The session.** `deploy.py` defines `open_session`, which RoboShadow's client uses: `get_action` is asked again while the server answers "wait" (a model thinks for minutes; no request is held longer than `poll_s`), and the verdict reaches the server through `trial_end` once the episode is over (it is recorded; the model never sees it).
- **Cost.** One episode is up to `max_turns` model calls with images; a rate-limited endpoint (HTTP 429) is waited out, not failed.
