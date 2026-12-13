"""Write an untrained ACT checkpoint for pipeline tests (docs/xpolicylab.md).

    data/envs/ACT/bin/python xpolicylab/scripts/act_untrained_checkpoint.py OUT

Run it with the Python of the ACT environment (build_policy_env.sh) on a GPU:
XPolicyLab builds the model on CUDA. OUT gets the two files the ACT adapter
loads for env_cfg_type piper and action_type joint, plus a README.txt:

    policy_last.ckpt    the state_dict of the model the policy server builds from
                        policy/ACT/deploy.yml: the transformer and heads as
                        initialised under --seed, on the ImageNet ResNet18 backbone
    dataset_stats.pkl   mean = RoboShadow's home pose, std = --action-std, for both
                        the joint state the policy reads and the action it returns

The policy returns the home pose plus a few --action-std of offset, so the
arms stay near home. Its scores mean nothing; it exists to exercise the chain
from policy server to report without a trained model.

Environment: SIM_EXAM_XPOLICYLAB (checkout, default xpolicylab/XPolicyLab),
SIM_EXAM_DATA and TORCH_HOME (the ResNet18 download, default
<data root>/cache/torch, where serve_policy.sh looks for it too).
"""

import argparse
import os
import pickle
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ENV_CFG_TYPE = "piper"
# Both arms start at these joint angles (rad) with the jaws fully open:
# sim_exam/core/station.py (the default of initial_arm_joints) and the arm
# table in docs/robot.md. XPolicyLab grippers are normalised, 1 is fully open.
HOME_ARM_JOINTS = (0.0, 0.5, -0.7, 0.0, 0.4, 0.0)
HOME_GRIPPER = 1.0


def _commit(root):
    """``<sha>`` of a checkout, marked when it has uncommitted changes."""
    try:
        sha, status = (
            subprocess.run(
                ["git", "-C", str(root), *command],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            for command in (["rev-parse", "HEAD"], ["status", "--porcelain"])
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha} with uncommitted changes" if status else sha


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("out", type=Path, metavar="OUT", help="new checkpoint directory")
    p.add_argument("--seed", type=int, default=0, help="torch seed of the weights")
    p.add_argument(
        "--action-std",
        type=float,
        default=0.05,
        help="standard deviation in the statistics: rad for the joints, "
        "fraction of the stroke for the grippers (default 0.05)",
    )
    args = p.parse_args(argv)
    if args.out.exists():
        p.error(f"{args.out} exists; checkpoints are not overwritten")
    if not args.action_std > 0:
        p.error("--action-std must be positive")

    xpolicylab = Path(
        os.environ.get("SIM_EXAM_XPOLICYLAB", REPO / "xpolicylab" / "XPolicyLab")
    ).resolve()
    data = Path(os.environ.get("SIM_EXAM_DATA", REPO / "data"))
    os.environ.setdefault("TORCH_HOME", str(data / "cache" / "torch"))
    # The checkout is the package ``XPolicyLab``, found from its parent.
    sys.path.insert(0, str(xpolicylab.parent))

    import numpy as np
    import torch
    import torchvision
    import yaml
    from XPolicyLab.utils.process_data import get_robot_action_dim_info

    dims = get_robot_action_dim_info(ENV_CFG_TYPE)
    if dims != {"arm_dim": [6, 6], "ee_dim": [1, 1]}:
        p.error(f"the home pose is for two 6-joint arms with one gripper, got {dims}")
    # The adapter's packing order: left arm, left gripper, right arm, right gripper.
    pose = [*HOME_ARM_JOINTS, HOME_GRIPPER] * 2
    home = np.array(pose, dtype=np.float32)
    std = np.full(home.shape, args.action_std, dtype=np.float32)
    stats = {
        "qpos_mean": home,
        "qpos_std": std,
        "action_mean": home.copy(),
        "action_std": std.copy(),
    }

    # What the policy server does: policy/ACT/model.py passes deploy.yml with
    # its overrides to ACTPolicy, and the model's size comes from ACT_ACTION_DIM.
    os.environ["ACT_ACTION_DIM"] = str(len(pose))
    from XPolicyLab.policy.ACT.detr.act_policy import ACTPolicy

    config = yaml.safe_load((xpolicylab / "policy/ACT/deploy.yml").read_text())
    config.update(env_cfg_type=ENV_CFG_TYPE, action_type="joint", action_dim=len(pose))
    torch.manual_seed(args.seed)
    policy = ACTPolicy(config, argparse.Namespace(**config)).cpu()

    args.out.mkdir(parents=True)
    torch.save(policy.state_dict(), args.out / "policy_last.ckpt")
    with open(args.out / "dataset_stats.pkl", "wb") as file:
        pickle.dump(stats, file)
    parameters = sum(value.numel() for value in policy.parameters())
    (args.out / "README.txt").write_text(
        "UNTRAINED ACT weights for RoboShadow pipeline tests; scores obtained with "
        "them mean nothing. policy_last.ckpt is the state_dict of the model "
        "XPolicyLab's policy server builds from policy/ACT/deploy.yml for "
        f"env_cfg_type {ENV_CFG_TYPE} and action_type joint ({parameters} "
        "parameters): transformer and heads as initialised under torch seed "
        f"{args.seed}, on torchvision's ImageNet ResNet18 backbone. "
        "dataset_stats.pkl centres the joint state and the action on RoboShadow's "
        f"home pose {pose} (left arm, left gripper, right arm, right "
        f"gripper; grippers fully open) with standard deviation {args.action_std} "
        "in every dimension, so the policy keeps the arms near home. Written by "
        "xpolicylab/scripts/act_untrained_checkpoint.py --seed "
        f"{args.seed} --action-std {args.action_std} with XPolicyLab "
        f"{_commit(xpolicylab)}, torch {torch.__version__}, torchvision "
        f"{torchvision.__version__}, numpy {np.__version__}.\n"
    )
    print(f"Wrote {args.out}: untrained ACT, seed {args.seed}, std {args.action_std}")


if __name__ == "__main__":
    main()
