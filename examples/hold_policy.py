"""A minimal policy: keep both arms where the first observation found them.

Run it from the repository root:

  python -m sim_exam run example --policy examples.hold_policy \\
      --output data/runs/example-hold --device cuda:0

A policy module defines ``make_policy(task)`` and may set ``ACTION_MODE`` and
``FREQUENCY`` (docs/writing-policies.md). ``run`` calls ``make_policy`` once
per episode with a dict describing it (task, level, seed, variant, split,
instruction, action_mode, frequency) and then calls the returned function with
one observation (``env.observe()``) per command, ``FREQUENCY`` times per
simulated second, until the scorer ends the episode.

This policy reads the measured arm state of its first observation and then
always commands it: in ``joint`` mode a command is, per arm (left first), the
six joint angles (rad) and the jaw opening (m). It is a do-nothing baseline
like ``hold`` (which commands the scene's initial targets instead of measured
values) and a starting point for your own policy.
"""

import numpy as np

# Absolute joint targets, executed with env.step(..., action_mode="joint").
ACTION_MODE = "joint"
# Commands per simulated second; each one lasts 0.1 s.
FREQUENCY = 10
# The V100 jaws open 0 to 0.1 m (docs/robot.md); a measured opening can lie a
# hair outside that range, which the controller would reject as a command.
JAW_RANGE_M = (0.0, 0.1)


def hold_command(observation):
    """The 14-D ``joint`` command of the arm state in ``observation``.

    ``joint_positions`` holds joint1-joint6 of the left, then the right arm;
    ``proprioception`` holds, per arm, the TCP position (3), the wrist's xyz
    Euler angles (3) and the jaw opening, so the openings are entries 6 and 13.
    """
    joints = np.asarray(observation["joint_positions"], dtype=float)
    arm_state = np.asarray(observation["proprioception"], dtype=float)
    jaws = np.clip(arm_state[[6, 13]], *JAW_RANGE_M)
    return np.concatenate([joints[:6], jaws[:1], joints[6:], jaws[1:]])


def make_policy(task):
    """A function from one observation to one 14-D command for ``task``."""
    command = None

    def policy(observation):
        nonlocal command
        if command is None:
            command = hold_command(observation)
        return command.copy()

    return policy
