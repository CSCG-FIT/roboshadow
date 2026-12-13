"""Authored board coordinates and station coordinates, including board yaw."""

import numpy as np
from scipy.spatial.transform import Rotation

from sim_exam.core.station import TABLE_TOP_Z

# Grid lines of the supplied board artwork, a 2048 px square spanning the
# board: ranks along the board's x axis, files along its y axis.
ARTWORK_PX = 2048
RANK_PIXELS = (121, 326, 531, 735, 939, 1103, 1308, 1512, 1717, 1922)
FILE_PIXELS = (1843, 1638, 1434, 1229, 1024, 820, 615, 410, 205)


def grid_lines(params):
    """Level params: rank and file positions (m) of the board's grid lines."""
    size = params["board_size_m"]
    return {
        "board_rank_positions_m": [
            params["board_center_x"] + (pixel / ARTWORK_PX - 0.5) * size
            for pixel in RANK_PIXELS
        ],
        "board_file_positions_m": [
            (0.5 - pixel / ARTWORK_PX) * size for pixel in FILE_PIXELS
        ],
    }


def board_rotation(config):
    return Rotation.from_euler("z", config["params"]["board_yaw_deg"], degrees=True)


def point(config, square):
    file, rank = square
    p = config["params"]
    offset = board_rotation(config).apply(
        [
            p["board_rank_positions_m"][rank] - p["board_center_x"],
            p["board_file_positions_m"][file],
            0,
        ]
    )
    return (
        offset
        + [
            p["board_center_x"],
            0,
            TABLE_TOP_Z + p["board_thickness_m"] + p["height_m"] / 2,
        ]
    ).tolist()


def nearest_square(config, position):
    squares = [(file, rank) for file in range(9) for rank in range(10)]
    distances = [
        np.linalg.norm(np.subtract(point(config, s), position)) for s in squares
    ]
    index = int(np.argmin(distances))
    return squares[index], float(distances[index])


def tray_position(config):
    return [
        *config["params"]["tray_center_xy"],
        TABLE_TOP_Z + 0.005 + config["params"]["height_m"] / 2,
    ]


def in_tray(config, position, tolerance):
    center = tray_position(config)
    size = config["params"]["tray_size_xy"]
    radius = config["params"]["diameter_m"] / 2
    return bool(
        all(
            abs(position[i] - center[i]) <= size[i] / 2 - radius - 0.006 for i in (0, 1)
        )
        and abs(position[2] - center[2]) <= tolerance
    )


def tilt(quaternion):
    """Angle in radians between a piece's axis and the vertical."""
    x, y = quaternion[0], quaternion[1]
    return float(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))
