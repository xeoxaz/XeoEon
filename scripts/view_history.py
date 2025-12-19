"""Utility script to view training history from database."""
import sqlite3
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.persistence import QTablePersistence


def view_training_runs(db_path: str = "qlearning_data.db", limit: int = 10):
    """View recent training runs."""
    persistence = QTablePersistence(db_path)
    runs = persistence.get_training_runs(limit)

    if not runs:
        print("No training runs found in database.")
        return

    print(f"\n{'='*80}")
    print(f"Recent Training Runs (showing {len(runs)} of {limit})")
    print(f"{'='*80}\n")

    for run in runs:
        print(f"Run ID: {run['id']}")
        print(f"  Created: {run['created_at']}")
        print(f"  Maze: {run['maze_width']}x{run['maze_height']}")
        print(f"  Learning Rate: {run['learning_rate']}")
        print(f"  Episodes: {run['episodes']}")
        print(f"  Success Rate: {run['success_rate']:.1f}%")
        print(f"  Avg Steps: {run['avg_steps']:.1f}")
        if run['notes']:
            print(f"  Notes: {run['notes']}")
        print()

    # Ask user if they want to see episode history
    if len(runs) > 0:
        try:
            run_id = input("Enter run ID to view episode history (or press Enter to skip): ")
            if run_id.strip():
                view_episode_history(int(run_id), db_path)
        except (ValueError, KeyboardInterrupt):
            print("\nSkipping episode history.")


def view_episode_history(run_id: int, db_path: str = "qlearning_data.db"):
    """View episode history for a specific run."""
    persistence = QTablePersistence(db_path)
    episodes = persistence.get_episode_history(run_id)

    if not episodes:
        print(f"No episode history found for run ID {run_id}.")
        return

    print(f"\n{'='*80}")
    print(f"Episode History for Run ID {run_id}")
    print(f"{'='*80}\n")
    print(f"{'Episode':<10} {'Success':<10} {'Steps':<10} {'Epsilon':<10}")
    print("-" * 50)

    for ep in episodes[:50]:  # Show first 50 episodes
        success = "✓" if ep['success'] else "✗"
        print(f"{ep['episode']:<10} {success:<10} {ep['steps']:<10} {ep['epsilon']:<10.3f}")

    if len(episodes) > 50:
        print(f"\n... and {len(episodes) - 50} more episodes")


def main():
    """Main entry point."""
    db_path = sys.argv[1] if len(sys.argv) > 1 else "qlearning_data.db"
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 10

    try:
        view_training_runs(db_path, limit)
    except FileNotFoundError:
        print(f"Database file '{db_path}' not found.")
        print("Run training with use_database=True to create the database.")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

