"""Helper class for tracking key possession along a path."""
from typing import Tuple, List
from .maze import Maze


class KeyTracker:
    """Tracks key possession state along a path."""

    def __init__(self, maze: Maze):
        """Initialize key tracker."""
        self.maze = maze
        self.has_key = False

    def update(self, pos: Tuple[int, int], step_index: int) -> bool:
        """
        Update key status based on current position.

        Args:
            pos: Current position
            step_index: Current step in path

        Returns:
            Current has_key status
        """
        # Key is collected when we step on it
        if self.maze.is_key_position(pos):
            self.has_key = True

        return self.has_key

