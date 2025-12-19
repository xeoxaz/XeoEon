"""Configuration and constants."""

from .config import Config
from .constants import (
    ACTION_DELTAS,
    REWARD_GOAL,
    REWARD_WALL_HIT,
    REWARD_STEP,
    REWARD_KEY,
    REWARD_DOOR_UNLOCK,
    REWARD_THINKING,
    NEIGHBOR_OFFSETS
)

__all__ = [
    'Config',
    'ACTION_DELTAS',
    'REWARD_GOAL',
    'REWARD_WALL_HIT',
    'REWARD_STEP',
    'REWARD_KEY',
    'REWARD_DOOR_UNLOCK',
    'REWARD_THINKING',
    'NEIGHBOR_OFFSETS',
    'configure_training_menu'
]

# Lazy import to avoid circular dependency
def __getattr__(name):
    if name == 'configure_training_menu':
        from .menu import configure_training_menu
        return configure_training_menu
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

