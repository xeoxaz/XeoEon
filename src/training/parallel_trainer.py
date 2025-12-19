"""Parallel training support for multiple independent training runs."""
from typing import List, Dict, Optional
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import multiprocessing
import threading
import time
from queue import Queue
from ..core.maze import Maze
from ..core.q_learning import QLearningAgent
from ..rendering.renderer import TerminalRenderer
from ..config.config import Config
from .trainer import MazeTrainer
from ..utils.performance import PerformanceTracker
from ..rendering.multi_maze_renderer import MultiMazeRenderer
from ..rendering.single_maze_multi_agent_renderer import SingleMazeMultiAgentRenderer


def run_training_worker(config_dict: Dict, worker_id: int) -> Dict:
    """
    Worker function for parallel training runs.
    Each worker runs a completely independent training session.

    Args:
        config_dict: Configuration dictionary (serializable)
        worker_id: Unique identifier for this worker

    Returns:
        Dictionary with training results and performance metrics
    """
    # Reconstruct config from dict
    from ..config.config import Config, MazeConfig, QLearningConfig, TrainingConfig, RenderingConfig, TestingConfig

    config = Config(
        maze=MazeConfig(**config_dict['maze']),
        q_learning=QLearningConfig(**config_dict['q_learning']),
        training=TrainingConfig(**config_dict['training']),
        rendering=RenderingConfig(**config_dict['rendering']),
        testing=TestingConfig(**config_dict['testing'])
    )

    # Create maze
    from ..core.maze import Maze
    maze = Maze(width=config.maze.width, height=config.maze.height)

    # Create agent
    from ..core.q_learning import QLearningAgent
    agent = QLearningAgent(
        maze=maze,
        learning_rate=config.q_learning.learning_rate,
        discount_factor=config.q_learning.discount_factor,
        epsilon=config.q_learning.epsilon_start,
        vision_range=config.q_learning.vision_range
    )

    # Create renderer (disable for parallel runs to avoid terminal conflicts)
    from ..rendering.renderer import TerminalRenderer
    renderer = TerminalRenderer(maze, clear_interval=config.rendering.clear_interval)
    config.rendering.enabled = False  # Disable rendering in parallel mode

    # Create trainer
    from .trainer import MazeTrainer
    trainer = MazeTrainer(maze, agent, renderer, config, use_database=False)

    # Run training
    trainer.train()

    # Get results
    overall_stats = trainer.stats.get_overall_stats()
    performance_stats = {}
    if trainer.performance_tracker:
        performance_stats = trainer.performance_tracker.get_statistics()
        system_info = trainer.performance_tracker.get_system_info()
    else:
        system_info = {}

    return {
        'worker_id': worker_id,
        'success_rate': overall_stats['success_rate'],
        'avg_steps': overall_stats['avg_steps'],
        'total_episodes': overall_stats['total_episodes'],
        'successful_episodes': overall_stats['successful_episodes'],
        'performance_stats': performance_stats,
        'system_info': system_info
    }


def run_training_worker_threaded(config: Config, worker_id: int,
                                  state_queue: Queue,
                                  renderer: Optional[MultiMazeRenderer] = None,
                                  single_maze_renderer: Optional[SingleMazeMultiAgentRenderer] = None,
                                  shared_maze: Optional[Maze] = None,
                                  progress_callback: Optional[callable] = None):
    """
    Threaded worker function for parallel training with visualization.

    Args:
        config: Configuration object
        worker_id: Unique identifier for this worker
        state_queue: Queue to send state updates
        renderer: Optional multi-maze renderer for visualization
    """
    from ..utils.statistics import StatisticsTracker
    from ..core.key_tracker import KeyTracker

    # Use shared maze if provided, otherwise create new one
    if shared_maze is not None:
        maze = shared_maze
    else:
        maze = Maze(width=config.maze.width, height=config.maze.height)

    # Create agent
    agent = QLearningAgent(
        maze=maze,
        learning_rate=config.q_learning.learning_rate,
        discount_factor=config.q_learning.discount_factor,
        epsilon=config.q_learning.epsilon_start,
        vision_range=config.q_learning.vision_range
    )

    # Create stats tracker
    stats = StatisticsTracker(window_size=config.training.stats_window_size)

    # Performance tracker
    performance_stats = {}
    system_info = {}
    if config.training.enable_performance_tracking:
        from ..utils.performance import PerformanceTracker
        perf_tracker = PerformanceTracker()
        perf_tracker.start_training()
    else:
        perf_tracker = None

    try:
        for episode in range(1, config.training.episodes + 1):
            # Update agent's epsilon
            agent.episodes = episode
            agent.epsilon = config.q_learning.get_epsilon(episode)

            # Train one episode
            success, steps, path = agent.train_episode(
                max_steps=config.training.max_steps_per_episode
            )

            # Record statistics
            stats.record_episode(success, steps)

            # Send state updates for visualization
            key_tracker = KeyTracker(maze)
            for step_idx, pos in enumerate(path):
                has_key = key_tracker.update(pos, step_idx)
                rolling_stats = stats.get_rolling_stats()

                # Update multi-maze renderer (if using separate mazes)
                if renderer:
                    renderer.update_agent_state(
                        worker_id, pos, has_key, episode, step_idx + 1,
                        rolling_stats.get('success_rate', 0.0),
                        rolling_stats.get('avg_steps', 0.0)
                    )

                # Update single-maze multi-agent renderer (if using shared maze)
                if single_maze_renderer:
                    single_maze_renderer.update_agent_state(
                        worker_id, pos, has_key, episode, step_idx + 1,
                        rolling_stats.get('success_rate', 0.0),
                        rolling_stats.get('avg_steps', 0.0),
                        max_episodes=config.training.episodes,
                        max_steps=config.training.max_steps_per_episode
                    )

                # Render every few steps to avoid too much flicker
                if (renderer or single_maze_renderer) and (step_idx % 5 == 0 or step_idx == len(path) - 1):
                    if single_maze_renderer:
                        single_maze_renderer.render()
                    elif renderer:
                        renderer.render()
                    time.sleep(0.01)  # Small delay for visibility

            # Also send to queue for other uses
            rolling_stats = stats.get_rolling_stats()
            state_queue.put({
                'worker_id': worker_id,
                'episode': episode,
                'success': success,
                'steps': steps,
                'success_rate': rolling_stats.get('success_rate', 0.0),
                'avg_steps': rolling_stats.get('avg_steps', 0.0)
            })

            # Update overall progress
            if progress_callback:
                progress_callback()

    finally:
        if perf_tracker:
            perf_tracker.end_training()
            performance_stats = perf_tracker.get_statistics()
            system_info = perf_tracker.get_system_info()

    # Get results
    overall_stats = stats.get_overall_stats()

    return {
        'worker_id': worker_id,
        'success_rate': overall_stats['success_rate'],
        'avg_steps': overall_stats['avg_steps'],
        'total_episodes': overall_stats['total_episodes'],
        'successful_episodes': overall_stats['successful_episodes'],
        'performance_stats': performance_stats,
        'system_info': system_info,
        'maze': maze  # Return maze for visualization
    }


class ParallelTrainer:
    """Manages parallel training runs for system comparison."""

    def __init__(self, base_config: Config, num_workers: Optional[int] = None,
                 enable_visualization: bool = True):
        """
        Initialize parallel trainer.

        Args:
            base_config: Base configuration to use for all runs
            num_workers: Number of parallel workers (None = CPU count)
            enable_visualization: Whether to show multi-maze visualization
        """
        self.base_config = base_config
        self.num_workers = num_workers or multiprocessing.cpu_count()
        self.results: List[Dict] = []
        self.enable_visualization = enable_visualization
        self.renderer: Optional[SingleMazeMultiAgentRenderer] = None

    def run_parallel_training(self, num_runs: int = 4) -> List[Dict]:
        """
        Run multiple independent training sessions in parallel.

        Args:
            num_runs: Number of independent training runs to execute

        Returns:
            List of result dictionaries from each run
        """
        if self.enable_visualization:
            return self._run_parallel_training_with_visualization(num_runs)
        else:
            return self._run_parallel_training_processes(num_runs)

    def _run_parallel_training_with_visualization(self, num_runs: int) -> List[Dict]:
        """Run parallel training with single-maze multi-agent visualization using threads."""
        print(f"Starting {num_runs} parallel training runs with visualization...")
        print(f"All agents will learn in the same maze simultaneously")
        print(f"Each run will train {self.base_config.training.episodes} episodes")
        print("Press Ctrl+C to stop")
        print()

        # Create single shared maze for all agents
        shared_maze = Maze(width=self.base_config.maze.width,
                          height=self.base_config.maze.height)

        # Create single-maze multi-agent renderer
        renderer = SingleMazeMultiAgentRenderer(shared_maze, num_agents=num_runs)
        self.renderer = renderer  # Store reference for progress updates

        # Set total progress target
        total_episodes = self.base_config.training.episodes * num_runs
        renderer.set_total_progress(0, total_episodes)

        # State queue for communication
        state_queue = Queue()

        # Track completed episodes for progress
        completed_episodes = 0
        progress_lock = threading.Lock()

        def update_progress():
            """Update progress bar."""
            nonlocal completed_episodes
            with progress_lock:
                completed_episodes += 1
                if renderer:
                    renderer.set_total_progress(completed_episodes, total_episodes)

        # Create and start threads
        threads = []
        results = []
        result_lock = threading.Lock()

        def worker_thread(worker_id: int):
            """Worker thread function."""
            try:
                result = run_training_worker_threaded(
                    self.base_config, worker_id, state_queue,
                    renderer=None,  # Not using multi-maze renderer
                    single_maze_renderer=renderer,  # Using single-maze multi-agent renderer
                    shared_maze=shared_maze,  # All agents share the same maze
                    progress_callback=update_progress
                )
                with result_lock:
                    results.append(result)
            except Exception as e:
                with result_lock:
                    results.append({
                        'worker_id': worker_id,
                        'error': str(e)
                    })

        # Start all worker threads
        for i in range(num_runs):
            thread = threading.Thread(target=worker_thread, args=(i,))
            thread.daemon = True
            thread.start()
            threads.append(thread)

        # Wait for all threads to complete
        try:
            for thread in threads:
                thread.join()
        except KeyboardInterrupt:
            print("\n\nTraining interrupted by user.")
            renderer.cleanup()

        # Final progress update
        if renderer:
            renderer.set_total_progress(total_episodes, total_episodes)
            renderer.render()

        time.sleep(2)
        renderer.cleanup()

        self.results = results
        return results

    def _run_parallel_training_processes(self, num_runs: int) -> List[Dict]:
        """Run parallel training using processes (faster, no visualization)."""
        # Convert config to serializable dict
        config_dict = {
            'maze': {
                'width': self.base_config.maze.width,
                'height': self.base_config.maze.height
            },
            'q_learning': {
                'learning_rate': self.base_config.q_learning.learning_rate,
                'discount_factor': self.base_config.q_learning.discount_factor,
                'epsilon_start': self.base_config.q_learning.epsilon_start,
                'epsilon_decay': self.base_config.q_learning.epsilon_decay,
                'epsilon_min': self.base_config.q_learning.epsilon_min,
                'vision_range': self.base_config.q_learning.vision_range
            },
            'training': {
                'episodes': self.base_config.training.episodes,
                'max_steps_per_episode': self.base_config.training.max_steps_per_episode,
                'stats_window_size': self.base_config.training.stats_window_size,
                'parallel_episodes': 1,
                'enable_performance_tracking': self.base_config.training.enable_performance_tracking
            },
            'rendering': {
                'enabled': False,
                'delay': self.base_config.rendering.delay,
                'show_progress': False,
                'clear_interval': self.base_config.rendering.clear_interval,
                'thinking_enabled': self.base_config.rendering.thinking_enabled,
                'thinking_duration': self.base_config.rendering.thinking_duration,
                'thinking_uncertainty_threshold': self.base_config.rendering.thinking_uncertainty_threshold,
                'thinking_variance_threshold': self.base_config.rendering.thinking_variance_threshold,
                'max_thinking_per_episode': self.base_config.rendering.max_thinking_per_episode
            },
            'testing': {
                'episodes': 0,
                'max_steps_per_episode': self.base_config.testing.max_steps_per_episode
            }
        }

        print(f"Starting {num_runs} parallel training runs with {self.num_workers} workers...")
        print(f"Each run will train {self.base_config.training.episodes} episodes")
        print()

        results = []
        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            futures = {
                executor.submit(run_training_worker, config_dict, i): i
                for i in range(num_runs)
            }

            for future in as_completed(futures):
                worker_id = futures[future]
                try:
                    result = future.result()
                    results.append(result)
                    print(f"Worker {worker_id} completed: "
                          f"Success Rate: {result['success_rate']:.1f}%, "
                          f"Avg Steps: {result['avg_steps']:.1f}, "
                          f"Training Time: {result['performance_stats'].get('total_training_time', 0):.2f}s")
                except Exception as e:
                    print(f"Worker {worker_id} failed with error: {e}")
                    results.append({
                        'worker_id': worker_id,
                        'error': str(e)
                    })

        self.results = results
        return results

    def print_comparison(self):
        """Print comparison of parallel training results."""
        if not self.results:
            print("No results to compare.")
            return

        print("\n" + "=" * 80)
        print("PARALLEL TRAINING RESULTS COMPARISON")
        print("=" * 80)

        # Calculate aggregate statistics
        success_rates = [r['success_rate'] for r in self.results if 'success_rate' in r]
        avg_steps = [r['avg_steps'] for r in self.results if 'avg_steps' in r]
        training_times = [
            r['performance_stats'].get('total_training_time', 0)
            for r in self.results
            if 'performance_stats' in r and 'total_training_time' in r['performance_stats']
        ]

        if success_rates:
            print(f"\nSuccess Rate:")
            print(f"  Average: {sum(success_rates) / len(success_rates):.1f}%")
            print(f"  Min: {min(success_rates):.1f}%")
            print(f"  Max: {max(success_rates):.1f}%")

        if avg_steps:
            print(f"\nAverage Steps:")
            print(f"  Average: {sum(avg_steps) / len(avg_steps):.1f}")
            print(f"  Min: {min(avg_steps):.1f}")
            print(f"  Max: {max(avg_steps):.1f}")

        if training_times:
            print(f"\nTraining Time:")
            print(f"  Average: {sum(training_times) / len(training_times):.2f} seconds")
            print(f"  Min: {min(training_times):.2f} seconds")
            print(f"  Max: {max(training_times):.2f} seconds")
            print(f"  Total: {sum(training_times):.2f} seconds")
            print(f"  Speedup vs sequential: {sum(training_times) / max(training_times):.2f}x")

        print("\nIndividual Results:")
        for result in self.results:
            if 'error' in result:
                print(f"  Worker {result['worker_id']}: ERROR - {result['error']}")
            else:
                print(f"  Worker {result['worker_id']}: "
                      f"Success: {result['success_rate']:.1f}%, "
                      f"Steps: {result['avg_steps']:.1f}, "
                      f"Time: {result['performance_stats'].get('total_training_time', 0):.2f}s")

        print("=" * 80)

