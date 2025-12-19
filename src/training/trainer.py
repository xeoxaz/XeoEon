"""Training and testing logic for Q-learning agent."""
from typing import Tuple, List, Optional
import time
from ..core.maze import Maze
from ..core.q_learning import QLearningAgent
from ..rendering.renderer import TerminalRenderer
from ..config.config import Config
from ..utils.statistics import StatisticsTracker
from ..utils.persistence import QTablePersistence, SimplePersistence
from ..core.key_tracker import KeyTracker
from ..utils.performance import PerformanceTracker, EpisodeTiming, TimingContext


class MazeTrainer:
    """Handles training and testing of Q-learning agent on mazes."""

    def __init__(self, maze: Maze, agent: QLearningAgent,
                 renderer: TerminalRenderer, config: Config,
                 use_database: bool = False, db_path: str = "qlearning_data.db"):
        """
        Initialize trainer.

        Args:
            maze: The maze environment
            agent: The Q-learning agent
            renderer: Terminal renderer
            config: Configuration object
            use_database: Whether to use SQLite database for persistence
            db_path: Path to database file (if using database)
        """
        self.maze = maze
        self.agent = agent
        self.renderer = renderer
        self.config = config
        self.stats = StatisticsTracker(window_size=config.training.stats_window_size)
        self.use_database = use_database
        self.run_id: Optional[int] = None

        # Initialize performance tracker if enabled
        if config.training.enable_performance_tracking:
            self.performance_tracker = PerformanceTracker()
        else:
            self.performance_tracker = None

        if use_database:
            self.persistence = QTablePersistence(db_path)
        else:
            self.persistence = SimplePersistence()

    def train(self) -> None:
        """Run the training phase."""
        print("Starting training...")
        print("Press Ctrl+C to stop early")
        time.sleep(2)

        # Clear screen and reset frame counter for clean start
        self.renderer.clear_screen()
        self.renderer.reset_frame_counter()

        # Start performance tracking
        if self.performance_tracker:
            self.performance_tracker.start_training()
            print(f"Performance tracking enabled")
            print(f"System: {self.performance_tracker.system_info.processor}")
            print(f"CPU Cores: {self.performance_tracker.system_info.cpu_count}")
            print(f"Memory: {self.performance_tracker.system_info.total_memory_gb:.2f} GB")
            print()

        # Initialize database run if using database
        if self.use_database:
            self.run_id = self.persistence.save_training_run(
                self.config, self.stats, "Training run"
            )
            print(f"Training run saved to database (ID: {self.run_id})")

        try:
            for episode in range(1, self.config.training.episodes + 1):
                episode_start_time = time.perf_counter()

                # Update agent's epsilon based on episode
                self.agent.episodes = episode
                self.agent.epsilon = self.config.q_learning.get_epsilon(episode)

                # Train one episode with timing
                timing_info = self._train_episode_with_timing(episode)

                # Record statistics
                self.stats.record_episode(timing_info['success'], timing_info['steps'])

                # Record performance timing
                if self.performance_tracker:
                    episode_timing = EpisodeTiming(
                        episode=episode,
                        total_time=timing_info['total_time'],
                        training_time=timing_info['training_time'],
                        q_update_time=timing_info['q_update_time'],
                        action_selection_time=timing_info['action_selection_time'],
                        reward_calculation_time=timing_info['reward_calc_time'],
                        rendering_time=timing_info.get('rendering_time', 0.0)
                    )
                    self.performance_tracker.record_episode_timing(episode_timing)

                    # Save episode performance to database
                    if self.use_database and self.run_id:
                        self.persistence.save_episode_performance(
                            self.run_id, episode, episode_timing
                        )

                success = timing_info['success']
                steps = timing_info['steps']
                path = timing_info['path']

                # Save episode stats to database if enabled
                if self.use_database and self.run_id:
                    self.persistence.save_episode_stats(
                        self.run_id, episode, success, steps, self.agent.epsilon
                    )

                    # Save Q-table checkpoint every 10 episodes
                    if episode % 10 == 0:
                        self.persistence.save_q_table(self.run_id, episode, self.agent)

                # Get rolling statistics
                rolling_stats = self.stats.get_rolling_stats()
                stats = {
                    **rolling_stats,
                    'epsilon': self.agent.epsilon
                }

                # Render or print progress
                if self.config.rendering.enabled:
                    self._render_training_episode(episode, path, success, stats)
                elif self.config.rendering.show_progress:
                    self._print_progress(episode, steps, success, stats)

                # Show summary periodically
                if episode % 10 == 0 and not self.config.rendering.enabled:
                    self._print_summary(episode, rolling_stats)

        except KeyboardInterrupt:
            print("\nTraining interrupted by user.")
        finally:
            # End performance tracking
            if self.performance_tracker:
                self.performance_tracker.end_training()
                # Save performance metrics
                if self.use_database and self.run_id:
                    self.persistence.save_performance_metrics(
                        self.run_id, self.performance_tracker
                    )
                else:
                    # Save to file
                    self.persistence.save_performance_metrics(self.performance_tracker)

            # Save final Q-table and training run
            if self.use_database:
                if not self.run_id:
                    self.run_id = self.persistence.save_training_run(
                        self.config, self.stats, "Training run"
                    )
                # Save final Q-table
                self.persistence.save_q_table(
                    self.run_id,
                    self.config.training.episodes,
                    self.agent
                )
            else:
                # Simple file-based save
                self.persistence.save_q_table(self.agent)
                self.persistence.save_stats(self.stats)

    def _render_training_episode(self, episode: int, path: List[Tuple[int, int]],
                                success: bool, stats: dict):
        """Render a training episode."""
        key_tracker = KeyTracker(self.maze)

        for i, pos in enumerate(path):
            has_key = key_tracker.update(pos, i)

            # Handle thinking if enabled
            thinking_info = self._handle_thinking(pos, has_key) if self.config.rendering.thinking_enabled else None

            # Render frame
            self._render_frame(episode, i, pos, success, stats, has_key, thinking_info)

            # Delay between frames
            time.sleep(self.config.rendering.delay)
            if i >= len(path) - 1:
                time.sleep(0.2)

    def _handle_thinking(self, pos: Tuple[int, int], has_key: bool) -> dict:
        """Handle agent thinking logic and return thinking info."""
        thinking = self.agent.should_think(
            pos, has_key,
            uncertainty_threshold=self.config.rendering.thinking_uncertainty_threshold,
            q_value_variance_threshold=self.config.rendering.thinking_variance_threshold,
            max_thinking_per_episode=self.config.rendering.max_thinking_per_episode
        )

        if thinking:
            self.agent.record_thinking()
            best_action, best_q, action_q_values = self.agent.get_best_action_info(pos, has_key)
            return {
                'thinking': True,
                'action_q_values': action_q_values,
                'best_action': best_action
            }
        return {'thinking': False}

    def _render_frame(self, episode: int, step: int, pos: Tuple[int, int],
                     success: bool, stats: dict, has_key: bool, thinking_info: dict):
        """Render a single frame."""
        if thinking_info and thinking_info.get('thinking'):
            # Render thinking state first
            self.renderer.render(
                pos, episode=episode, step=step + 1, success=success, stats=stats,
                has_key=has_key, thinking=True,
                action_q_values=thinking_info.get('action_q_values'),
                best_action=thinking_info.get('best_action')
            )
            time.sleep(self.config.rendering.thinking_duration)

        # Normal render
        self.renderer.render(
            pos, episode=episode, step=step + 1, success=success, stats=stats,
            has_key=has_key,
            thinking=thinking_info.get('thinking', False) if thinking_info else False,
            action_q_values=thinking_info.get('action_q_values') if thinking_info else None,
            best_action=thinking_info.get('best_action') if thinking_info else None
        )

    def _print_progress(self, episode: int, steps: int, success: bool, stats: dict):
        """Print progress for an episode."""
        status = "✓" if success else "✗"
        print(f"Episode {episode:3d}: {status} | Steps: {steps:3d} | "
              f"Success Rate: {stats['success_rate']:5.1f}% | "
              f"Epsilon: {stats['epsilon']:.3f}")

    def _print_summary(self, episode: int, stats: dict):
        """Print summary statistics."""
        print(f"--- Episode {episode} Summary ---")
        print(f"Recent Success Rate: {stats['success_rate']:.1f}%")
        print(f"Average Steps: {stats['avg_steps']:.1f}")
        print()

    def test(self) -> None:
        """Run the testing phase."""
        print("\n" + "=" * 60)
        print("Training complete! Testing learned policy...")
        print("=" * 60)
        time.sleep(2)

        # Start performance tracking for testing
        if self.performance_tracker:
            self.performance_tracker.start_testing()

        # Reset renderer and clear screen for clean testing
        self.renderer.visited_positions.clear()
        self.renderer.clear_screen()
        self.renderer.reset_frame_counter()

        # Get overall stats for display
        overall_stats = self.stats.get_overall_stats()

        # Run test episodes
        for test_num in range(1, self.config.testing.episodes + 1):
            success, steps, path = self.agent.solve(
                max_steps=self.config.testing.max_steps_per_episode
            )

            # Prepare stats for rendering
            stats = {
                'success_rate': overall_stats['success_rate'],
                'avg_steps': overall_stats['avg_steps']
            }

            # Render the solution path
            self.renderer.render_path(
                path,
                episode=test_num,
                steps=steps,
                success=success,
                stats=stats
            )

            print(f"\nTest {test_num}: {'SUCCESS' if success else 'FAILED'} in {steps} steps")
            time.sleep(2)

        # End performance tracking for testing
        if self.performance_tracker:
            self.performance_tracker.end_testing()

    def _train_episode_with_timing(self, episode: int) -> dict:
        """Train one episode with detailed timing information."""
        timing_info = {
            'total_time': 0.0,
            'training_time': 0.0,
            'q_update_time': 0.0,
            'action_selection_time': 0.0,
            'reward_calc_time': 0.0,
            'rendering_time': 0.0,
            'success': False,
            'steps': 0,
            'path': []
        }

        episode_start = time.perf_counter()

        # Train episode
        success, steps, path = self.agent.train_episode(
            max_steps=self.config.training.max_steps_per_episode
        )

        timing_info['success'] = success
        timing_info['steps'] = steps
        timing_info['path'] = path

        episode_end = time.perf_counter()
        timing_info['total_time'] = episode_end - episode_start
        timing_info['training_time'] = timing_info['total_time']

        # Get detailed timings from agent if available (future enhancement)
        # For now, we track episode-level timing only
        # Agent-level timing can be added later if needed

        # Calculate rendering time if rendering is enabled
        if self.config.rendering.enabled:
            # Rendering time is included in total, approximate it
            timing_info['rendering_time'] = timing_info['total_time'] * 0.1  # Rough estimate

        return timing_info

    def print_final_stats(self) -> None:
        """Print final statistics."""
        overall_stats = self.stats.get_overall_stats()

        print("\n" + "=" * 60)
        print("Final Statistics:")
        print(f"Total Episodes: {overall_stats['total_episodes']}")
        print(f"Successful Episodes: {overall_stats['successful_episodes']}")
        print(f"Overall Success Rate: {overall_stats['success_rate']:.1f}%")
        print(f"Average Steps: {overall_stats['avg_steps']:.1f}")

        # Print performance statistics if available
        if self.performance_tracker:
            perf_stats = self.performance_tracker.get_statistics()
            print("\nPerformance Metrics:")
            print(f"Total Training Time: {perf_stats['total_training_time']:.2f} seconds")
            print(f"Total Testing Time: {perf_stats['total_testing_time']:.2f} seconds")
            if perf_stats.get('episodes_timed', 0) > 0:
                print(f"Average Episode Time: {perf_stats['avg_episode_time']:.4f} seconds")
                print(f"Min Episode Time: {perf_stats['min_episode_time']:.4f} seconds")
                print(f"Max Episode Time: {perf_stats['max_episode_time']:.4f} seconds")
                if 'avg_q_update_time' in perf_stats:
                    print(f"Avg Q-Update Time: {perf_stats['avg_q_update_time']:.6f} seconds")
                if 'avg_action_selection_time' in perf_stats:
                    print(f"Avg Action Selection Time: {perf_stats['avg_action_selection_time']:.6f} seconds")

        print("=" * 60)

