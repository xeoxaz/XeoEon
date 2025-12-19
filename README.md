# XeoEon - Q-Learning Maze Solver

A reinforcement learning project that uses Q-learning to solve mazes with keys and doors in real-time.

![Preview](preview.png)

## Project Structure

```
XeoEon/
├── src/                          # Main source code package
│   ├── core/                     # Core functionality
│   │   ├── maze.py              # Maze generation (Prim's Algorithm)
│   │   ├── q_learning.py        # Q-learning agent implementation
│   │   └── key_tracker.py       # Key possession tracking
│   ├── rendering/                # Terminal rendering modules
│   │   ├── renderer.py          # Single agent renderer
│   │   ├── multi_maze_renderer.py
│   │   └── single_maze_multi_agent_renderer.py
│   ├── training/                 # Training modules
│   │   ├── trainer.py           # Sequential training
│   │   └── parallel_trainer.py  # Parallel training support
│   ├── config/                   # Configuration
│   │   ├── config.py            # Configuration dataclasses
│   │   ├── constants.py         # Constants and rewards
│   │   └── menu.py              # Interactive configuration menu
│   └── utils/                    # Utilities
│       ├── maze_helpers.py      # Maze helper functions
│       ├── utils.py             # General utilities
│       ├── statistics.py        # Statistics tracking
│       ├── performance.py       # Performance metrics
│       └── persistence.py       # Data persistence (SQLite/JSON)
├── scripts/                       # Executable scripts
│   ├── main.py                  # Main entry point
│   └── view_history.py          # View training history
├── data/                          # Data files (JSON, SQLite)
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Features

- **Q-Learning Algorithm**: Reinforcement learning agent that learns optimal maze-solving policies
- **Prim's Algorithm Maze Generation**: Perfect mazes with straight-line walls
- **Key and Door Mechanics**: Agent must find a key to unlock a door to reach the goal
- **Vision System**: Agent can "see" a configurable range to plan moves
- **Thinking Mode**: Agent can pause to "think" based on uncertainty, with penalties for overthinking
- **Parallel Training**: Multiple agents can train simultaneously for faster learning
- **Real-time Visualization**: Terminal-based rendering with smooth updates
- **Performance Tracking**: System metrics and timing information
- **Persistence**: Save/load Q-tables and training history (SQLite or JSON)

## Installation

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the main script:
```bash
python scripts/main.py
```

The interactive menu will guide you through:
- Configuring training parameters
- Selecting number of workers for parallel training
- Setting number of episodes
- Enabling/disabling visualization

## Configuration

The project uses a dataclass-based configuration system. Key parameters include:

- **Maze**: Width, height
- **Q-Learning**: Learning rate, discount factor, epsilon (exploration), vision range
- **Training**: Episodes, max steps, parallel training settings
- **Rendering**: Clear interval, enabled/disabled
- **Testing**: Number of test runs

## Data Persistence

Training data can be saved to:
- **SQLite Database**: Full training history, Q-tables, performance metrics
- **JSON Files**: Simple Q-table and statistics export

View training history:
```bash
python scripts/view_history.py
```

## License

MIT License
