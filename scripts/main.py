"""Main entry point for Q-learning maze solver."""
import sys
import time
import multiprocessing
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import Config, configure_training_menu
from src.training import ParallelTrainer, MazeTrainer
from src.core import Maze, QLearningAgent
from src.rendering import TerminalRenderer


def main():
    """Main entry point for the Q-learning maze solver."""
    print("Initializing Q-Learning Maze Solver...")
    print()

    # Load base configuration
    # Use Config.default() for normal operation or Config.fast() for quick testing
    base_config = Config.default()

    # Show configuration menu
    config, num_workers, enable_visualization = configure_training_menu(base_config)

    # Check if parallel training is enabled
    if config.training.use_parallel_training:
        num_runs = config.training.num_parallel_runs

        print(f"Using parallel training with {num_workers} workers")
        print(f"Running {num_runs} independent training sessions in parallel")
        print()

        # Use parallel training with visualization setting from menu
        parallel_trainer = ParallelTrainer(config, num_workers=num_workers, enable_visualization=enable_visualization)

        try:
            # Run parallel training
            results = parallel_trainer.run_parallel_training(num_runs=num_runs)

            # Print comparison of results
            parallel_trainer.print_comparison()

        except KeyboardInterrupt:
            print("\n\nInterrupted by user. Cleaning up...")
    else:
        # Sequential training (original behavior)
        print("Using sequential training (single session)")
        print()

        # Create maze using Prim's Algorithm
        print("Generating maze with Prim's Algorithm...")
        maze = Maze(width=config.maze.width, height=config.maze.height)

        # Create agent with vision
        agent = QLearningAgent(
            maze=maze,
            learning_rate=config.q_learning.learning_rate,
            discount_factor=config.q_learning.discount_factor,
            epsilon=config.q_learning.epsilon_start,
            vision_range=config.q_learning.vision_range
        )

        # Create renderer with clear interval from config
        renderer = TerminalRenderer(maze, clear_interval=config.rendering.clear_interval)

        # Create trainer
        # Set use_database=True to enable SQLite persistence
        # Set use_database=False for simple JSON file persistence
        use_database = False  # Change to True to use SQLite database
        trainer = MazeTrainer(maze, agent, renderer, config,
                             use_database=use_database)

        try:
            # Training phase
            trainer.train()

            # Testing phase
            trainer.test()

            # Print final statistics
            trainer.print_final_stats()

        except KeyboardInterrupt:
            print("\n\nInterrupted by user. Cleaning up...")

        finally:
            # Cleanup renderer
            renderer._cleanup_terminal()
            time.sleep(0.5)


if __name__ == "__main__":
    # Required for Windows multiprocessing
    multiprocessing.freeze_support()

    try:
        main()
    except KeyboardInterrupt:
        print("\n\nProgram interrupted. Exiting...")
        sys.exit(0)
    except Exception as e:
        print(f"\n\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
