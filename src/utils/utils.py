"""Utility functions for maze and agent operations."""
from typing import Tuple, List, Dict, TYPE_CHECKING

if TYPE_CHECKING:
    from ..core.maze import Cell


def calculate_distance(pos1: Tuple[int, int], pos2: Tuple[int, int]) -> int:
    """Calculate Manhattan distance between two positions."""
    return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])


def ensure_odd(value: int) -> int:
    """Ensure a value is odd."""
    return value if value % 2 == 1 else value + 1


def get_cell_type_string(cell) -> str:
    """Convert cell enum to string representation for vision."""
    # Import here to avoid circular dependency
    from ..core.maze import Cell

    cell_type_map = {
        Cell.WALL: 'wall',
        Cell.PATH: 'path',
        Cell.KEY: 'key',
        Cell.DOOR: 'door',
        Cell.GOAL: 'goal',
        Cell.START: 'start'
    }
    return cell_type_map.get(cell, 'path')


def extract_vision_feature(seen: List[str]) -> str:
    """Extract the most important feature from vision list."""
    if not seen:
        return 'none'
    elif 'goal' in seen:
        return 'goal'
    elif 'key' in seen:
        return 'key'
    elif 'door' in seen:
        return 'door'
    elif 'wall' in seen:
        wall_dist = seen.index('wall') + 1
        return f'wall{min(wall_dist, 3)}'
    else:
        return 'path'


def calculate_q_value_statistics(q_values: List[float]) -> Dict[str, float]:
    """Calculate statistics about Q-values for uncertainty detection."""
    if not q_values:
        return {'mean': 0.0, 'variance': 0.0, 'max': 0.0, 'min': 0.0}

    mean = sum(q_values) / len(q_values)
    variance = sum((q - mean) ** 2 for q in q_values) / len(q_values)

    return {
        'mean': mean,
        'variance': variance,
        'max': max(q_values),
        'min': min(q_values)
    }


def format_q_values_display(action_q_values: Dict[int, float],
                           action_names: Dict[int, str],
                           max_length: int = 25) -> str:
    """Format Q-values for display in status panel."""
    q_vals_str = " ".join([
        f"{action_names.get(a, '?')}:{q:.1f}"
        for a, q in sorted(action_q_values.items())
    ])
    return q_vals_str[:max_length]

