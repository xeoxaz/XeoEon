"""Configuration settings for the Q-learning maze solver."""
from dataclasses import dataclass
from typing import Optional


@dataclass
class MazeConfig:
    """Configuration for maze generation."""
    width: int = 21  # Must be odd for Prim's algorithm
    height: int = 15  # Must be odd for Prim's algorithm

    def __post_init__(self):
        """Ensure dimensions are odd and valid."""
        if self.width < 5:
            raise ValueError("Maze width must be at least 5")
        if self.height < 5:
            raise ValueError("Maze height must be at least 5")
        self.width = self.width if self.width % 2 == 1 else self.width + 1
        self.height = self.height if self.height % 2 == 1 else self.height + 1


@dataclass
class QLearningConfig:
    """Configuration for Q-learning agent."""
    learning_rate: float = 0.1
    discount_factor: float = 0.95
    epsilon_start: float = 0.9
    epsilon_decay: float = 0.995
    epsilon_min: float = 0.01
    vision_range: int = 3  # How many cells ahead the agent can see in each direction

    def __post_init__(self):
        """Validate Q-learning parameters."""
        if not 0 < self.learning_rate <= 1:
            raise ValueError("Learning rate must be between 0 and 1")
        if not 0 < self.discount_factor <= 1:
            raise ValueError("Discount factor must be between 0 and 1")
        if not 0 <= self.epsilon_start <= 1:
            raise ValueError("Epsilon start must be between 0 and 1")
        if not 0 < self.epsilon_decay <= 1:
            raise ValueError("Epsilon decay must be between 0 and 1")
        if not 0 <= self.epsilon_min <= 1:
            raise ValueError("Epsilon min must be between 0 and 1")

    def get_epsilon(self, episode: int) -> float:
        """Calculate epsilon for a given episode."""
        return max(self.epsilon_min, self.epsilon_start * (self.epsilon_decay ** episode))


@dataclass
class TrainingConfig:
    """Configuration for training."""
    episodes: int = 100
    max_steps_per_episode: int = 500
    stats_window_size: int = 10  # Number of recent episodes for rolling stats
    parallel_episodes: int = 1  # Number of parallel episodes (1 = sequential, deprecated - use ParallelTrainer)
    enable_performance_tracking: bool = True  # Track detailed performance metrics
    use_parallel_training: bool = True  # Use parallel training by default
    num_parallel_runs: int = 4  # Number of parallel training runs to execute

    def __post_init__(self):
        """Validate training parameters."""
        if self.episodes < 1:
            raise ValueError("Number of episodes must be at least 1")
        if self.max_steps_per_episode < 1:
            raise ValueError("Max steps per episode must be at least 1")
        if self.stats_window_size < 1:
            raise ValueError("Stats window size must be at least 1")
        if self.parallel_episodes < 1:
            raise ValueError("Parallel episodes must be at least 1")


@dataclass
class RenderingConfig:
    """Configuration for rendering."""
    enabled: bool = True
    delay: float = 0.05  # seconds between frames
    show_progress: bool = True  # Show progress when rendering is disabled
    clear_interval: int = 50  # Clear terminal every N frames (0 to disable)
    thinking_enabled: bool = True  # Enable agent-driven thinking
    thinking_duration: float = 1.0  # How long to think when agent decides to (seconds)
    thinking_uncertainty_threshold: float = 0.5  # Q-value difference threshold for thinking
    thinking_variance_threshold: float = 2.0  # Q-value variance threshold for thinking
    max_thinking_per_episode: int = 10  # Maximum thinking actions per episode


@dataclass
class TestingConfig:
    """Configuration for testing phase."""
    episodes: int = 5
    max_steps_per_episode: int = 500


@dataclass
class Config:
    """Main configuration container."""
    maze: MazeConfig
    q_learning: QLearningConfig
    training: TrainingConfig
    rendering: RenderingConfig
    testing: TestingConfig

    @classmethod
    def default(cls) -> 'Config':
        """Create a default configuration."""
        return cls(
            maze=MazeConfig(),
            q_learning=QLearningConfig(),
            training=TrainingConfig(),
            rendering=RenderingConfig(),
            testing=TestingConfig()
        )

    @classmethod
    def fast(cls) -> 'Config':
        """Create a fast configuration for quick testing."""
        return cls(
            maze=MazeConfig(width=15, height=11),
            q_learning=QLearningConfig(epsilon_decay=0.99),
            training=TrainingConfig(episodes=50, max_steps_per_episode=300),
            rendering=RenderingConfig(enabled=True, delay=0.02),
            testing=TestingConfig(episodes=3)
        )

