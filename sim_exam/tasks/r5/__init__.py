"""R5: Real replay: Plates into the Dish Rack.

Teleoperated episode "put_plate" on the real rig, rebuilt in simulation. Not
part of the benchmark; see sim_exam/tasks/common/real_replay.py.
"""

from sim_exam.tasks import config
from sim_exam.tasks.common import real_replay

CONFIG = config.load(__file__)
TASK = real_replay.definition(CONFIG)
