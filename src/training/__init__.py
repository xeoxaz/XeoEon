"""Training modules for Q-learning."""

from .trainer import MazeTrainer
from .parallel_trainer import ParallelTrainer

__all__ = ['MazeTrainer', 'ParallelTrainer']

