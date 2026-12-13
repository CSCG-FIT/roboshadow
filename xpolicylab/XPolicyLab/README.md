# XPolicyLab (RoboShadow's copy)

This directory is a subset of [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab), copied into RoboShadow from upstream commit `f6e309e8ece20bfa33c0e5d7b05a5f3287522757`. XPolicyLab is licensed under the Apache License 2.0 ([LICENSE](LICENSE)). How RoboShadow uses it is described in [docs/xpolicylab.md](../../docs/xpolicylab.md).

The directory must stay named `XPolicyLab` next to `../env_cfg/`: it is imported as the package `XPolicyLab` from its parent, and `utils/process_data.py` reads the robot configuration from `../../env_cfg/` relative to its own file.

## What is here

- The policy server (`setup_policy_server.py`, `model_template.py`) and the WebSocket and TCP transports (`client_server/`), which RoboShadow's client (`python -m sim_exam xpolicylab`) also imports.
- `utils/process_data.py` and `utils/load_file.py`, and the scripts that start the simulated environment client from a policy's `eval.sh` (`utils/*.sh`).
- Three policies:
  - `policy/demo_policy`: returns zero actions; its `deploy.py` is the reference loop RoboShadow compares other policies' loops with.
  - `policy/ACT`: Action Chunking with Transformers ([code](https://github.com/tonyzhaozh/act), [arXiv 2304.13705](https://arxiv.org/abs/2304.13705)), serving only. ACT is under the MIT License ([policy/ACT/LICENSE](policy/ACT/LICENSE)) and its DETR code under the Apache License 2.0 ([policy/ACT/detr/LICENSE](policy/ACT/detr/LICENSE)).
  - `policy/PyRUA_Lean`: a link to `../../PyRUA-Lean/integrations/xpolicylab/PyRUA_Lean`, the adapter in RoboShadow's copy of PyRUA-Lean.

## What was removed

Everything RoboShadow does not use:

- the other policies;
- ACT's training and data-processing code and its training environment (`train.sh`, `process_data.sh`, `imitate_episodes.py`, `utils.py`, `constants.py`, `conda_env.yaml`, `install.sh`, `detr/setup.py`, `detr/process_data.py`, `detr/util/box_ops.py`, `detr/util/plot_utils.py`; RoboShadow builds ACT's server environment from `xpolicylab/envs/ACT.txt`) and `demo_policy`'s `train.sh` and `process_data.sh`;
- the debug and real-world environment clients and the remaining helpers in `utils/`;
- the upstream README files, contribution and agent guides, CI configuration, `scripts/` and `assets/`.

To evaluate another XPolicyLab policy, copy its `policy/<name>` directory from upstream XPolicyLab into `policy/`, or point `SIM_EXAM_XPOLICYLAB` at a full XPolicyLab checkout (see [docs/xpolicylab.md](../../docs/xpolicylab.md#layout)).

## What was changed

- `policy/ACT/detr/act_policy.py`, `policy/ACT/model.py`: ACT's temporal ensemble (`temporal_agg`) keeps only the latest `chunk_size` predictions, and `reset` clears it in place. Actions are bit-identical to upstream's; upstream fails after 5000 executed actions in one episode.
- `policy/PyRUA_Lean`: added (the link above).
- `utils/setup_env_client.sh`: `EVAL_ENV_TYPE=debug` and `EVAL_ENV_TYPE=real` exit with an error, because their clients are not included.
- `model_template.py`, `client_server/tcp/utils.py`: docstrings in English only.
- Trailing whitespace removed (no other change) in `setup_policy_server.py`, `client_server/tcp/model_client.py`, `client_server/tcp/model_server.py` and these ACT files: `deploy.py`, `model.py`, `detr/act_policy.py`, `detr/main.py` and `detr/models/detr_vae.py`.
- This README replaces upstream's.
