"""Performance tracking and timing utilities for Q-learning training."""
import time
import platform
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from collections import defaultdict
import threading

# Try to import psutil, but make it optional
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False


@dataclass
class SystemInfo:
    """System information for performance comparison."""
    platform: str
    processor: str
    cpu_count: int
    cpu_freq: float
    total_memory_gb: float
    python_version: str

    @classmethod
    def capture(cls) -> 'SystemInfo':
        """Capture current system information."""
        import multiprocessing

        if PSUTIL_AVAILABLE:
            try:
                cpu_freq = psutil.cpu_freq()
                freq_mhz = cpu_freq.current if cpu_freq else 0.0
            except:
                freq_mhz = 0.0

            try:
                memory = psutil.virtual_memory()
                total_memory_gb = memory.total / (1024 ** 3)
            except:
                total_memory_gb = 0.0

            try:
                cpu_count = psutil.cpu_count()
            except:
                cpu_count = multiprocessing.cpu_count()
        else:
            # Fallback when psutil is not available
            freq_mhz = 0.0
            total_memory_gb = 0.0
            cpu_count = multiprocessing.cpu_count()

        return cls(
            platform=platform.platform(),
            processor=platform.processor() or "Unknown",
            cpu_count=cpu_count,
            cpu_freq=freq_mhz,
            total_memory_gb=total_memory_gb,
            python_version=platform.python_version()
        )

    def to_dict(self) -> Dict:
        """Convert to dictionary for storage."""
        return {
            'platform': self.platform,
            'processor': self.processor,
            'cpu_count': self.cpu_count,
            'cpu_freq_mhz': self.cpu_freq,
            'total_memory_gb': self.total_memory_gb,
            'python_version': self.python_version
        }


@dataclass
class EpisodeTiming:
    """Timing information for a single episode."""
    episode: int
    total_time: float
    training_time: float
    q_update_time: float
    action_selection_time: float
    reward_calculation_time: float
    rendering_time: float = 0.0

    def to_dict(self) -> Dict:
        """Convert to dictionary for storage."""
        return {
            'episode': self.episode,
            'total_time': self.total_time,
            'training_time': self.training_time,
            'q_update_time': self.q_update_time,
            'action_selection_time': self.action_selection_time,
            'reward_calculation_time': self.reward_calculation_time,
            'rendering_time': self.rendering_time
        }


class PerformanceTracker:
    """Tracks performance metrics and timings for training."""

    def __init__(self):
        """Initialize performance tracker."""
        self.system_info = SystemInfo.capture()
        self.episode_timings: List[EpisodeTiming] = []
        self.total_training_time: float = 0.0
        self.total_testing_time: float = 0.0
        self.start_time: Optional[float] = None
        self.test_start_time: Optional[float] = None

        # Detailed timing breakdowns
        self.q_update_times: List[float] = []
        self.action_selection_times: List[float] = []
        self.reward_calc_times: List[float] = []
        self.rendering_times: List[float] = []

        # Thread-safe timing for parallel operations
        self._lock = threading.Lock()

    def start_training(self):
        """Mark the start of training."""
        self.start_time = time.perf_counter()

    def end_training(self):
        """Mark the end of training."""
        if self.start_time:
            self.total_training_time = time.perf_counter() - self.start_time

    def start_testing(self):
        """Mark the start of testing."""
        self.test_start_time = time.perf_counter()

    def end_testing(self):
        """Mark the end of testing."""
        if self.test_start_time:
            self.total_testing_time = time.perf_counter() - self.test_start_time

    def record_episode_timing(self, timing: EpisodeTiming):
        """Record timing for an episode."""
        with self._lock:
            self.episode_timings.append(timing)
            self.q_update_times.append(timing.q_update_time)
            self.action_selection_times.append(timing.action_selection_time)
            self.reward_calc_times.append(timing.reward_calculation_time)
            if timing.rendering_time > 0:
                self.rendering_times.append(timing.rendering_time)

    def get_statistics(self) -> Dict:
        """Get performance statistics summary."""
        if not self.episode_timings:
            return {
                'total_training_time': self.total_training_time,
                'total_testing_time': self.total_testing_time,
                'episodes_timed': 0
            }

        episode_times = [t.total_time for t in self.episode_timings]

        stats = {
            'total_training_time': self.total_training_time,
            'total_testing_time': self.total_testing_time,
            'episodes_timed': len(self.episode_timings),
            'avg_episode_time': sum(episode_times) / len(episode_times),
            'min_episode_time': min(episode_times),
            'max_episode_time': max(episode_times),
            'total_episode_time': sum(episode_times),
        }

        if self.q_update_times:
            stats['avg_q_update_time'] = sum(self.q_update_times) / len(self.q_update_times)
            stats['total_q_update_time'] = sum(self.q_update_times)

        if self.action_selection_times:
            stats['avg_action_selection_time'] = sum(self.action_selection_times) / len(self.action_selection_times)
            stats['total_action_selection_time'] = sum(self.action_selection_times)

        if self.reward_calc_times:
            stats['avg_reward_calc_time'] = sum(self.reward_calc_times) / len(self.reward_calc_times)
            stats['total_reward_calc_time'] = sum(self.reward_calc_times)

        if self.rendering_times:
            stats['avg_rendering_time'] = sum(self.rendering_times) / len(self.rendering_times)
            stats['total_rendering_time'] = sum(self.rendering_times)

        return stats

    def get_system_info(self) -> Dict:
        """Get system information."""
        return self.system_info.to_dict()

    def get_episode_timings(self) -> List[Dict]:
        """Get all episode timings as dictionaries."""
        return [t.to_dict() for t in self.episode_timings]


class TimingContext:
    """Context manager for timing code blocks."""

    def __init__(self, tracker: PerformanceTracker, category: str):
        """
        Initialize timing context.

        Args:
            tracker: Performance tracker instance
            category: Category of timing (e.g., 'q_update', 'action_selection')
        """
        self.tracker = tracker
        self.category = category
        self.start_time: Optional[float] = None
        self.elapsed: float = 0.0

    def __enter__(self):
        """Start timing."""
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """End timing and record."""
        if self.start_time:
            self.elapsed = time.perf_counter() - self.start_time
        return False

    def get_elapsed(self) -> float:
        """Get elapsed time in seconds."""
        return self.elapsed

