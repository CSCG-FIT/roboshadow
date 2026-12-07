"""R4: Real replay: Stack Cups.

Teleoperated episode "stack_cups" on the real rig, rebuilt in simulation. Not
part of the benchmark; see sim_exam/tasks/common/real_replay.py.
"""

from sim_exam.tasks import config
from sim_exam.tasks.common import real_replay

CONFIG = config.load(__file__)
TASK = real_replay.definition(CONFIG)
