"""Utility modules for helpers, statistics, and persistence."""

# Lazy imports to avoid circular dependencies
__all__ = [
    'find_path_cells',
    'place_item_at_position',
    'carve_simple_path',
    'check_wall_neighbors',
    'ensure_odd',
    'get_cell_type_string',
    'extract_vision_feature',
    'StatisticsTracker',
    'SystemInfo',
    'EpisodeTiming',
    'PerformanceTracker',
    'TimingContext',
    'QTablePersistence',
    'SimplePersistence'
]

def __getattr__(name):
    """Lazy import for module attributes."""
    if name == 'find_path_cells' or name == 'place_item_at_position' or name == 'carve_simple_path' or name == 'check_wall_neighbors':
        from .maze_helpers import find_path_cells, place_item_at_position, carve_simple_path, check_wall_neighbors
        return locals()[name]
    elif name == 'ensure_odd' or name == 'get_cell_type_string' or name == 'extract_vision_feature':
        from .utils import ensure_odd, get_cell_type_string, extract_vision_feature
        return locals()[name]
    elif name == 'StatisticsTracker':
        from .statistics import StatisticsTracker
        return StatisticsTracker
    elif name in ('SystemInfo', 'EpisodeTiming', 'PerformanceTracker', 'TimingContext'):
        from .performance import SystemInfo, EpisodeTiming, PerformanceTracker, TimingContext
        return locals()[name]
    elif name in ('QTablePersistence', 'SimplePersistence'):
        from .persistence import QTablePersistence, SimplePersistence
        return locals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

