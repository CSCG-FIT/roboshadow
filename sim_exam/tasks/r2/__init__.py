"""R2: Real replay: Flip the Arch and Place the Cylinder.

Teleoperated episode "build_rotate" on the real rig, rebuilt in simulation. Not
part of the benchmark; see sim_exam/tasks/common/real_replay.py.
"""

from sim_exam.tasks import config
from sim_exam.tasks.common import real_replay

CONFIG = config.load(__file__)
TASK = real_replay.definition(CONFIG)
