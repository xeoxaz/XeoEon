"""Interactive menu for configuring training parameters."""
import sys
import multiprocessing
from typing import Tuple, Optional
from .config import Config
from ..utils.performance import SystemInfo


def print_menu_header():
    """Print menu header."""
    print("\n" + "=" * 60)
    print("Q-LEARNING MAZE SOLVER - CONFIGURATION MENU")
    print("=" * 60)
    print()


def get_integer_input(prompt: str, default: int, min_value: int = 1,
                      max_value: Optional[int] = None) -> int:
    """
    Get integer input from user with validation.

    Args:
        prompt: Prompt message
        default: Default value if user presses Enter
        min_value: Minimum allowed value
        max_value: Maximum allowed value (None for no limit)

    Returns:
        Integer value entered by user
    """
    while True:
        try:
            if max_value:
                user_input = input(f"{prompt} [{default}] (min: {min_value}, max: {max_value}): ").strip()
            else:
                user_input = input(f"{prompt} [{default}] (min: {min_value}): ").strip()

            if not user_input:
                return default

            value = int(user_input)

            if value < min_value:
                print(f"Error: Value must be at least {min_value}")
                continue

            if max_value and value > max_value:
                print(f"Error: Value must be at most {max_value}")
                continue

            return value

        except ValueError:
            print("Error: Please enter a valid integer")
        except KeyboardInterrupt:
            print("\n\nCancelled by user.")
            sys.exit(0)


def get_yes_no_input(prompt: str, default: bool = True) -> bool:
    """
    Get yes/no input from user.

    Args:
        prompt: Prompt message
        default: Default value if user presses Enter

    Returns:
        Boolean value
    """
    default_str = "Y/n" if default else "y/N"
    while True:
        try:
            user_input = input(f"{prompt} [{default_str}]: ").strip().lower()

            if not user_input:
                return default

            if user_input in ['y', 'yes']:
                return True
            elif user_input in ['n', 'no']:
                return False
            else:
                print("Error: Please enter 'y' or 'n'")

        except KeyboardInterrupt:
            print("\n\nCancelled by user.")
            sys.exit(0)


def determine_optimal_settings() -> dict:
    """
    Determine optimal settings based on system specifications.

    Returns:
        Dictionary with recommended settings
    """
    system_info = SystemInfo.capture()
    cpu_count = system_info.cpu_count
    memory_gb = system_info.total_memory_gb

    # Determine optimal number of parallel runs
    # Use 2-4 runs for most systems, scale up for high-end systems
    if cpu_count >= 8 and memory_gb >= 8:
        optimal_runs = min(6, cpu_count // 2)
        optimal_workers = cpu_count
    elif cpu_count >= 4 and memory_gb >= 4:
        optimal_runs = min(4, cpu_count // 2)
        optimal_workers = cpu_count
    else:
        optimal_runs = min(2, max(1, cpu_count // 2))
        optimal_workers = max(1, cpu_count)

    # Determine optimal episodes based on system performance
    # More episodes for faster systems, fewer for slower ones
    if cpu_count >= 8:
        optimal_episodes = 200
    elif cpu_count >= 4:
        optimal_episodes = 150
    else:
        optimal_episodes = 100

    # Determine max steps based on maze complexity
    # Larger mazes need more steps
    optimal_max_steps = 500

    # Visualization is always enabled
    enable_visualization = True

    # Enable parallel training by default for multi-core systems
    use_parallel = cpu_count >= 2

    return {
        'num_runs': optimal_runs,
        'num_workers': optimal_workers,
        'episodes': optimal_episodes,
        'max_steps': optimal_max_steps,
        'enable_visualization': enable_visualization,
        'use_parallel': use_parallel,
        'system_info': system_info
    }


def configure_training_menu(base_config: Config) -> Tuple[Config, int, bool]:
    """
    Interactive menu for configuring training parameters.

    Args:
        base_config: Base configuration to modify

    Returns:
        Tuple of (modified_config, num_workers, enable_visualization)
    """
    print_menu_header()

    # Determine optimal settings based on system specs
    optimal = determine_optimal_settings()
    system_info = optimal['system_info']

    # Display system information
    print(f"System Information:")
    print(f"  Platform: {system_info.platform}")
    print(f"  Processor: {system_info.processor}")
    print(f"  CPU Cores: {system_info.cpu_count}")
    if system_info.cpu_freq > 0:
        print(f"  CPU Frequency: {system_info.cpu_freq:.0f} MHz")
    if system_info.total_memory_gb > 0:
        print(f"  Total Memory: {system_info.total_memory_gb:.2f} GB")
    print(f"  Python Version: {system_info.python_version}")
    print()

    # Display recommended settings
    print("Recommended Settings (based on your system):")
    print(f"  Parallel Training: {'Enabled' if optimal['use_parallel'] else 'Disabled'}")
    if optimal['use_parallel']:
        print(f"  Number of Parallel Runs: {optimal['num_runs']}")
        print(f"  Number of Workers: {optimal['num_workers']}")
        print(f"  Visualization: {'Enabled' if optimal['enable_visualization'] else 'Disabled'}")
    print(f"  Episodes per Run: {optimal['episodes']}")
    print(f"  Max Steps per Episode: {optimal['max_steps']}")
    print()

    # Ask if user wants to use recommended settings
    use_recommended = get_yes_no_input(
        "Use recommended settings? (press Enter to accept, or 'n' to customize)",
        default=True
    )

    if use_recommended:
        # Use optimal settings
        use_parallel = optimal['use_parallel']
        num_runs = optimal['num_runs']
        num_workers = optimal['num_workers']
        enable_visualization = optimal['enable_visualization']
        episodes = optimal['episodes']
        max_steps = optimal['max_steps']

        print()
        print("Using recommended settings...")
        print()
    else:
        # Custom configuration
        print()
        print("Custom Configuration:")
        print()

        # Configure parallel training
        use_parallel = get_yes_no_input(
            "Use parallel training? (multiple agents learning simultaneously)",
            default=optimal['use_parallel']
        )

        num_workers = optimal['num_workers']
        num_runs = optimal['num_runs']
        enable_visualization = optimal['enable_visualization']

        if use_parallel:
            # Get number of parallel runs
            num_runs = get_integer_input(
                "Number of parallel training runs",
                default=optimal['num_runs'],
                min_value=1,
                max_value=system_info.cpu_count * 2
            )

            # Get number of workers
            num_workers = get_integer_input(
                "Number of worker threads/processes",
                default=optimal['num_workers'],
                min_value=1,
                max_value=system_info.cpu_count * 2
            )

            # Visualization is always enabled
            enable_visualization = True
            print("Visualization: Always enabled")

        # Get number of episodes
        episodes = get_integer_input(
            "Number of training episodes per run",
            default=optimal['episodes'],
            min_value=1,
            max_value=10000
        )

        # Get max steps per episode
        max_steps = get_integer_input(
            "Maximum steps per episode",
            default=optimal['max_steps'],
            min_value=10,
            max_value=10000
        )


    # Create modified config
    from .config import Config, MazeConfig, QLearningConfig, TrainingConfig, RenderingConfig, TestingConfig

    modified_config = Config(
        maze=MazeConfig(
            width=base_config.maze.width,
            height=base_config.maze.height
        ),
        q_learning=QLearningConfig(
            learning_rate=base_config.q_learning.learning_rate,
            discount_factor=base_config.q_learning.discount_factor,
            epsilon_start=base_config.q_learning.epsilon_start,
            epsilon_decay=base_config.q_learning.epsilon_decay,
            epsilon_min=base_config.q_learning.epsilon_min,
            vision_range=base_config.q_learning.vision_range
        ),
        training=TrainingConfig(
            episodes=episodes,
            max_steps_per_episode=max_steps,
            stats_window_size=base_config.training.stats_window_size,
            parallel_episodes=base_config.training.parallel_episodes,
            enable_performance_tracking=base_config.training.enable_performance_tracking,
            use_parallel_training=use_parallel,
            num_parallel_runs=num_runs
        ),
        rendering=RenderingConfig(
            enabled=not use_parallel or enable_visualization,  # Enable if not parallel or if visualization enabled
            delay=base_config.rendering.delay,
            show_progress=base_config.rendering.show_progress,
            clear_interval=base_config.rendering.clear_interval,
            thinking_enabled=base_config.rendering.thinking_enabled,
            thinking_duration=base_config.rendering.thinking_duration,
            thinking_uncertainty_threshold=base_config.rendering.thinking_uncertainty_threshold,
            thinking_variance_threshold=base_config.rendering.thinking_variance_threshold,
            max_thinking_per_episode=base_config.rendering.max_thinking_per_episode
        ),
        testing=TestingConfig(
            episodes=base_config.testing.episodes,
            max_steps_per_episode=base_config.testing.max_steps_per_episode
        )
    )

    # Summary
    print()
    print("=" * 60)
    print("CONFIGURATION SUMMARY")
    print("=" * 60)
    print(f"Parallel Training: {'Enabled' if use_parallel else 'Disabled'}")
    if use_parallel:
        print(f"  Number of Runs: {num_runs}")
        print(f"  Number of Workers: {num_workers}")
        print(f"  Visualization: {'Enabled' if enable_visualization else 'Disabled'}")
    print(f"Episodes per Run: {episodes}")
    print(f"Max Steps per Episode: {max_steps}")
    print(f"Maze Size: {modified_config.maze.width}x{modified_config.maze.height}")
    print("=" * 60)
    print()

    # Confirm
    proceed = get_yes_no_input("Proceed with these settings?", default=True)

    if not proceed:
        print("Configuration cancelled.")
        sys.exit(0)

    return modified_config, num_workers, enable_visualization

