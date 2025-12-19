"""Persistence layer for Q-learning agent using SQLite."""
import sqlite3
import json
import pickle
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple, List, Optional
from ..core.q_learning import QLearningAgent
from ..config.config import Config
from .statistics import StatisticsTracker
from .performance import PerformanceTracker, EpisodeTiming


class QTablePersistence:
    """Handles saving and loading Q-tables and training data."""

    def __init__(self, db_path: str = "data/qlearning_data.db"):
        """
        Initialize persistence layer.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self._init_database()

    def _init_database(self):
        """Initialize database schema."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            # Training runs table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS training_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    maze_width INTEGER,
                    maze_height INTEGER,
                    learning_rate REAL,
                    discount_factor REAL,
                    epsilon_start REAL,
                    epsilon_decay REAL,
                    epsilon_min REAL,
                    episodes INTEGER,
                    success_rate REAL,
                    avg_steps REAL,
                    notes TEXT
                )
            """)

            # Episode statistics table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS episode_stats (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER,
                    episode INTEGER,
                    success INTEGER,
                    steps INTEGER,
                    epsilon REAL,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (run_id) REFERENCES training_runs(id)
                )
            """)

            # Q-tables table (stores serialized Q-tables)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS q_tables (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER,
                    episode INTEGER,
                    q_table_data BLOB,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (run_id) REFERENCES training_runs(id)
                )
            """)

            # Performance metrics table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS performance_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER,
                    total_training_time REAL,
                    total_testing_time REAL,
                    episodes_timed INTEGER,
                    avg_episode_time REAL,
                    min_episode_time REAL,
                    max_episode_time REAL,
                    total_episode_time REAL,
                    avg_q_update_time REAL,
                    total_q_update_time REAL,
                    avg_action_selection_time REAL,
                    total_action_selection_time REAL,
                    avg_reward_calc_time REAL,
                    total_reward_calc_time REAL,
                    avg_rendering_time REAL,
                    total_rendering_time REAL,
                    platform TEXT,
                    processor TEXT,
                    cpu_count INTEGER,
                    cpu_freq_mhz REAL,
                    total_memory_gb REAL,
                    python_version TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (run_id) REFERENCES training_runs(id)
                )
            """)

            # Episode performance timings table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS episode_performance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER,
                    episode INTEGER,
                    total_time REAL,
                    training_time REAL,
                    q_update_time REAL,
                    action_selection_time REAL,
                    reward_calculation_time REAL,
                    rendering_time REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (run_id) REFERENCES training_runs(id)
                )
            """)

            conn.commit()

    def save_training_run(self, config: Config, stats: StatisticsTracker,
                         notes: Optional[str] = None) -> int:
        """
        Save a training run to the database.

        Args:
            config: Configuration used for training
            stats: Statistics tracker with final stats
            notes: Optional notes about this run

        Returns:
            Run ID
        """
        overall_stats = stats.get_overall_stats()

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO training_runs
                (maze_width, maze_height, learning_rate, discount_factor,
                 epsilon_start, epsilon_decay, epsilon_min, episodes,
                 success_rate, avg_steps, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                config.maze.width,
                config.maze.height,
                config.q_learning.learning_rate,
                config.q_learning.discount_factor,
                config.q_learning.epsilon_start,
                config.q_learning.epsilon_decay,
                config.q_learning.epsilon_min,
                overall_stats['total_episodes'],
                overall_stats['success_rate'],
                overall_stats['avg_steps'],
                notes
            ))
            run_id = cursor.lastrowid
            conn.commit()
            return run_id

    def save_episode_stats(self, run_id: int, episode: int, success: bool,
                           steps: int, epsilon: float):
        """Save statistics for a single episode."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO episode_stats (run_id, episode, success, steps, epsilon)
                VALUES (?, ?, ?, ?, ?)
            """, (run_id, episode, 1 if success else 0, steps, epsilon))
            conn.commit()

    def save_q_table(self, run_id: int, episode: int, agent: QLearningAgent):
        """
        Save Q-table for a specific episode.

        Args:
            run_id: Training run ID
            episode: Episode number
            agent: Q-learning agent with Q-table to save
        """
        # Serialize Q-table (convert tuples to strings for JSON)
        q_table_data = {
            f"{x},{y}": actions
            for (x, y), actions in agent.q_table.items()
        }
        serialized = json.dumps(q_table_data)

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO q_tables (run_id, episode, q_table_data)
                VALUES (?, ?, ?)
            """, (run_id, episode, serialized))
            conn.commit()

    def load_q_table(self, run_id: int, episode: Optional[int] = None) -> Optional[Dict]:
        """
        Load Q-table from database.

        Args:
            run_id: Training run ID
            episode: Episode number (None for latest)

        Returns:
            Q-table dictionary or None if not found
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            if episode is None:
                # Get latest Q-table for this run
                cursor.execute("""
                    SELECT q_table_data FROM q_tables
                    WHERE run_id = ?
                    ORDER BY episode DESC
                    LIMIT 1
                """, (run_id,))
            else:
                cursor.execute("""
                    SELECT q_table_data FROM q_tables
                    WHERE run_id = ? AND episode = ?
                """, (run_id, episode))

            result = cursor.fetchone()
            if result:
                q_table_data = json.loads(result[0])
                # Convert back to tuple keys
                q_table = {
                    tuple(map(int, k.split(','))): v
                    for k, v in q_table_data.items()
                }
                return q_table
            return None

    def get_training_runs(self, limit: int = 10) -> List[Dict]:
        """
        Get recent training runs.

        Args:
            limit: Maximum number of runs to return

        Returns:
            List of training run dictionaries
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM training_runs
                ORDER BY created_at DESC
                LIMIT ?
            """, (limit,))
            return [dict(row) for row in cursor.fetchall()]

    def get_episode_history(self, run_id: int) -> List[Dict]:
        """Get episode history for a training run."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM episode_stats
                WHERE run_id = ?
                ORDER BY episode
            """, (run_id,))
            return [dict(row) for row in cursor.fetchall()]

    def save_performance_metrics(self, run_id: int, performance_tracker: PerformanceTracker):
        """Save performance metrics to database."""
        stats = performance_tracker.get_statistics()
        system_info = performance_tracker.get_system_info()

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO performance_metrics
                (run_id, total_training_time, total_testing_time, episodes_timed,
                 avg_episode_time, min_episode_time, max_episode_time, total_episode_time,
                 avg_q_update_time, total_q_update_time,
                 avg_action_selection_time, total_action_selection_time,
                 avg_reward_calc_time, total_reward_calc_time,
                 avg_rendering_time, total_rendering_time,
                 platform, processor, cpu_count, cpu_freq_mhz, total_memory_gb, python_version)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                run_id,
                stats.get('total_training_time', 0.0),
                stats.get('total_testing_time', 0.0),
                stats.get('episodes_timed', 0),
                stats.get('avg_episode_time', 0.0),
                stats.get('min_episode_time', 0.0),
                stats.get('max_episode_time', 0.0),
                stats.get('total_episode_time', 0.0),
                stats.get('avg_q_update_time', 0.0),
                stats.get('total_q_update_time', 0.0),
                stats.get('avg_action_selection_time', 0.0),
                stats.get('total_action_selection_time', 0.0),
                stats.get('avg_reward_calc_time', 0.0),
                stats.get('total_reward_calc_time', 0.0),
                stats.get('avg_rendering_time', 0.0),
                stats.get('total_rendering_time', 0.0),
                system_info.get('platform', ''),
                system_info.get('processor', ''),
                system_info.get('cpu_count', 0),
                system_info.get('cpu_freq_mhz', 0.0),
                system_info.get('total_memory_gb', 0.0),
                system_info.get('python_version', '')
            ))
            conn.commit()

    def save_episode_performance(self, run_id: int, episode: int, timing: EpisodeTiming):
        """Save episode performance timing to database."""
        timing_dict = timing.to_dict()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO episode_performance
                (run_id, episode, total_time, training_time, q_update_time,
                 action_selection_time, reward_calculation_time, rendering_time)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                run_id,
                episode,
                timing_dict['total_time'],
                timing_dict['training_time'],
                timing_dict['q_update_time'],
                timing_dict['action_selection_time'],
                timing_dict['reward_calculation_time'],
                timing_dict['rendering_time']
            ))
            conn.commit()

    def export_q_table_json(self, run_id: int, output_path: str):
        """Export Q-table to JSON file."""
        q_table = self.load_q_table(run_id)
        if q_table:
            # Convert tuples to strings for JSON
            export_data = {
                f"{x},{y}": actions
                for (x, y), actions in q_table.items()
            }
            with open(output_path, 'w') as f:
                json.dump(export_data, f, indent=2)

    def import_q_table_json(self, input_path: str) -> Dict:
        """Import Q-table from JSON file."""
        with open(input_path, 'r') as f:
            data = json.load(f)
        # Convert back to tuple keys
        return {
            tuple(map(int, k.split(','))): v
            for k, v in data.items()
        }


class SimplePersistence:
    """Simpler file-based persistence (no database)."""

    @staticmethod
    def save_q_table(agent: QLearningAgent, filepath: str = "data/q_table.json"):
        """Save Q-table to JSON file."""
        # Convert tuples to strings for JSON
        q_table_data = {
            f"{x},{y}": actions
            for (x, y), actions in agent.q_table.items()
        }
        with open(filepath, 'w') as f:
            json.dump(q_table_data, f, indent=2)

    @staticmethod
    def load_q_table(agent: QLearningAgent, filepath: str = "data/q_table.json"):
        """Load Q-table from JSON file into agent."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        # Convert back to tuple keys
        agent.q_table = {
            tuple(map(int, k.split(','))): v
            for k, v in data.items()
        }

    @staticmethod
    def save_stats(stats: StatisticsTracker, filepath: str = "data/stats.json"):
        """Save statistics to JSON file."""
        data = {
            'overall': stats.get_overall_stats(),
            'rolling': stats.get_rolling_stats()
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

    @staticmethod
    def save_performance_metrics(performance_tracker, filepath: str = "data/performance.json"):
        """Save performance metrics to JSON file."""
        from .performance import PerformanceTracker
        if isinstance(performance_tracker, PerformanceTracker):
            data = {
                'system_info': performance_tracker.get_system_info(),
                'statistics': performance_tracker.get_statistics(),
                'episode_timings': performance_tracker.get_episode_timings()
            }
            with open(filepath, 'w') as f:
                json.dump(data, f, indent=2)

