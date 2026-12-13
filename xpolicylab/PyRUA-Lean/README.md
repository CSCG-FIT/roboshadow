# PyRUA-Lean (RoboShadow's copy)

This directory is a subset of [PyRUA-Lean](https://github.com/DAGroup-PKU/PyRUA-Lean) ([arXiv 2610.01939](https://arxiv.org/abs/2610.01939)), based on upstream commit `e8a85df81e42f0265dbadea9e507f2dc358690cc` with RoboShadow's additions. PyRUA-Lean is licensed under the Apache License 2.0 ([LICENSE](LICENSE)); its attribution notice is [NOTICE](NOTICE). How RoboShadow runs it is described in [docs/xpolicylab.md](../../docs/xpolicylab.md#pyrua-lean).

It holds what the XPolicyLab policy `PyRUA_Lean` needs on RoboShadow: the adapter (`integrations/xpolicylab/PyRUA_Lean`, linked from `../XPolicyLab/policy/PyRUA_Lean`) and the library `src/pyrualean` with the robot `sim_exam`. The library is not installed: `xpolicylab/scripts/serve_policy.sh` puts `src/` on the server's `PYTHONPATH`.

## What was removed

Everything RoboShadow does not use:

- the other robots' hosts and adapters (`hosts/rpent_*.py`, `hosts/xpolicylab_robodojo*.py`, `hosts/robodojo_client_root.py`, `hosts/robodojo_env_server.py`, `robocasa.py`, `robotwin.py`, `robodojo_xpl*.py`) and their knowledge texts. `libero.py`, `robodojo.py` and the RoboDojo kinematics, sight, tool and native modules stay, because the package and the `sim_exam` tools import them.
- the command line (`cli.py`, `__main__.py`) and `evaluation/`;
- tests, documentation, examples, `runs/`, packaging (`pyproject.toml`, `mkdocs.yml`), and the adapter's RoboDojo summaries and submission notes;
- the adapter's `eval.sh`, `setup_eval_*.sh`, `install.sh` and `download_assets.sh`. RoboShadow builds the server environment with `xpolicylab/scripts/build_policy_env.sh`. XPolicyLab's `eval.sh` route cannot send the depth and calibration this policy needs.

## What was changed

Relative to upstream commit `e8a85df`:

- Added: the robot `sim_exam` (`src/pyrualean/sim_exam.py`), its tools and host (`hosts/sim_exam_tools.py`, `hosts/sim_exam_sight.py`, `hosts/xpolicylab_sim_exam.py`), the arm geometry its arm gate uses (`hosts/data/sim_exam_arms.npz`, written by `scripts/export_sim_exam_arms.py` from RoboShadow), its knowledge texts (`knowledge/sim_exam.md`, `knowledge/sim_exam-novla.md`), a SAM3 service shared by several policy servers (`hosts/sam3_service.py`, `hosts/sam3_remote.py`, `hosts/sam3_wire.py`), the `pi` runtime (`pi_runtime.py`, `pi_extension/`) and per-response usage reporting (`meter.py`).
- Changed: the adapter (`integrations/xpolicylab/PyRUA_Lean`) serves the `sim-exam` bench through `open_session`, reports its commit, runtime, model and usage in `trial_end`, and passes the `codex` and `claude` runtimes' options; `openai_runtime.py` also waits out a gateway's 503 like a 429, retries an HTTP 400 and counts reasoning tokens a gateway reports beside the completion tokens; `play.py`, `hosts/sam3_local.py` and `hosts/xpolicylab_bridge.py` follow these changes.
- Changed for this copy: the module docstring of `sim_exam.py` names RoboShadow and its simulator; the adapter serves only `sim-exam` (its default `bench_name`), and its `deploy.yml` defaults to the robot `sim_exam` and `action_type: ee`; the robot registry (`robots.py`) lists only `sim_exam`, and `play.py` defaults to it; the adapter reports the commit of the checkout PyRUA-Lean is imported from, which for this copy is RoboShadow's; the adapter's README is rewritten for RoboShadow; this README replaces upstream's.
