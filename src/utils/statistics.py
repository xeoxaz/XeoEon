"""Statistics tracking for Q-learning training."""
from typing import List, Dict, Optional
from collections import deque


class StatisticsTracker:
    """Tracks and computes training statistics."""

    def __init__(self, window_size: int = 10):
        """
        Initialize statistics tracker.

        Args:
            window_size: Number of recent episodes to track for rolling statistics
        """
        self.window_size = window_size
        self.recent_successes: deque = deque(maxlen=window_size)
        self.recent_steps: deque = deque(maxlen=window_size)

        # Overall statistics
        self.total_episodes = 0
        self.total_successful_episodes = 0
        self.total_steps = 0

    def record_episode(self, success: bool, steps: int):
        """
        Record statistics for an episode.

        Args:
            success: Whether the episode was successful
            steps: Number of steps taken in the episode
        """
        self.recent_successes.append(1 if success else 0)
        self.recent_steps.append(steps)

        self.total_episodes += 1
        if success:
            self.total_successful_episodes += 1
        self.total_steps += steps

    def get_rolling_stats(self) -> Dict[str, float]:
        """
        Get rolling statistics for recent episodes.

        Returns:
            Dictionary with success_rate and avg_steps
        """
        if not self.recent_successes:
            return {'success_rate': 0.0, 'avg_steps': 0.0}

        success_rate = (sum(self.recent_successes) / len(self.recent_successes)) * 100
        avg_steps = sum(self.recent_steps) / len(self.recent_steps)

        return {
            'success_rate': success_rate,
            'avg_steps': avg_steps
        }

    def get_overall_stats(self) -> Dict[str, float]:
        """
        Get overall statistics across all episodes.

        Returns:
            Dictionary with overall statistics
        """
        if self.total_episodes == 0:
            return {
                'total_episodes': 0,
                'successful_episodes': 0,
                'success_rate': 0.0,
                'avg_steps': 0.0
            }

        return {
            'total_episodes': self.total_episodes,
            'successful_episodes': self.total_successful_episodes,
            'success_rate': (self.total_successful_episodes / self.total_episodes) * 100,
            'avg_steps': self.total_steps / self.total_episodes
        }

    def reset(self):
        """Reset all statistics."""
        self.recent_successes.clear()
        self.recent_steps.clear()
        self.total_episodes = 0
        self.total_successful_episodes = 0
        self.total_steps = 0

