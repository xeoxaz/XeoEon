"""Constants used throughout the application."""
from enum import IntEnum


class Action(IntEnum):
    """Action directions for the agent."""
    RIGHT = 0
    DOWN = 1
    LEFT = 2
    UP = 3


# Reward values
REWARD_GOAL = 100.0
REWARD_KEY = 50.0  # Reward for collecting key
REWARD_DOOR_UNLOCK = 25.0  # Reward for unlocking door
REWARD_WALL_HIT = -5.0
REWARD_STEP = -0.1
REWARD_THINKING = -2.0  # Penalty for thinking (encourages sparse use)

# Direction deltas for actions (dx, dy)
ACTION_DELTAS = [
    (0, 1),   # RIGHT
    (1, 0),   # DOWN
    (0, -1),  # LEFT
    (-1, 0)   # UP
]

# Neighbor offsets for maze traversal
NEIGHBOR_OFFSETS = [(0, 1), (1, 0), (0, -1), (-1, 0)]

