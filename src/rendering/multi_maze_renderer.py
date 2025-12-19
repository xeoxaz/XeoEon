"""Multi-maze renderer for visualizing parallel training runs."""
import sys
import time
import io
from typing import List, Tuple, Dict, Optional
from ..core.maze import Maze, Cell
from .renderer import TerminalRenderer

# Set UTF-8 encoding for Windows compatibility
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except (AttributeError, ValueError):
        # Fallback for older Python versions
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')


class MultiMazeRenderer:
    """Renders multiple mazes side-by-side for parallel training visualization."""

    def __init__(self, mazes: List[Maze], num_columns: int = 2):
        """
        Initialize multi-maze renderer.

        Args:
            mazes: List of mazes to render
            num_columns: Number of columns to arrange mazes in
        """
        self.mazes = mazes
        self.num_columns = num_columns
        self.num_mazes = len(mazes)
        self.agent_positions: List[Tuple[int, int]] = [maze.start_pos for maze in mazes]
        self.visited_positions: List[set] = [set() for _ in mazes]
        self.has_keys: List[bool] = [False] * len(mazes)
        self.episodes: List[int] = [0] * len(mazes)
        self.steps: List[int] = [0] * len(mazes)
        self.success_rates: List[float] = [0.0] * len(mazes)
        self.avg_steps: List[float] = [0.0] * len(mazes)
        self.frame_count = 0
        self._hide_cursor()
        self._clear_screen()

    def _hide_cursor(self):
        """Hide the cursor."""
        sys.stdout.write('\033[?25l')
        sys.stdout.flush()

    def _show_cursor(self):
        """Show the cursor."""
        sys.stdout.write('\033[?25h')
        sys.stdout.flush()

    def _move_cursor_home(self):
        """Move cursor to home position."""
        sys.stdout.write('\033[H')
        sys.stdout.flush()

    def _clear_screen(self):
        """Clear the screen."""
        sys.stdout.write('\033[2J')
        sys.stdout.flush()

    def _colorize(self, text: str, color: str, bold: bool = False) -> str:
        """Colorize text using ANSI escape codes."""
        colors = {
            'black': '30',
            'red': '31',
            'green': '32',
            'yellow': '33',
            'blue': '34',
            'magenta': '35',
            'cyan': '36',
            'white': '37'
        }
        code = colors.get(color, '37')
        bold_code = '1;' if bold else ''
        return f'\033[{bold_code}{code}m{text}\033[0m'

    def update_agent_state(self, maze_index: int, pos: Tuple[int, int],
                          has_key: bool, episode: int, step: int,
                          success_rate: float, avg_steps: float):
        """Update state for a specific maze's agent."""
        if 0 <= maze_index < len(self.mazes):
            self.agent_positions[maze_index] = pos
            self.has_keys[maze_index] = has_key
            self.visited_positions[maze_index].add(pos)
            self.episodes[maze_index] = episode
            self.steps[maze_index] = step
            self.success_rates[maze_index] = success_rate
            self.avg_steps[maze_index] = avg_steps

    def render(self):
        """Render all mazes side-by-side."""
        self._move_cursor_home()

        # Calculate layout
        num_rows = (self.num_mazes + self.num_columns - 1) // self.num_columns

        # Get maze dimensions
        maze_height = max(maze.height for maze in self.mazes)
        maze_width = max(maze.width for maze in self.mazes)

        # Calculate spacing
        spacing = 4  # Space between mazes
        maze_display_width = maze_width + 30  # Extra space for status

        # Build header
        header = "=" * (maze_display_width * self.num_columns + spacing * (self.num_columns - 1))
        header += "\n"
        header += "PARALLEL TRAINING - Multiple Agents Learning Simultaneously"
        header += "\n"
        header += "=" * (maze_display_width * self.num_columns + spacing * (self.num_columns - 1))
        print(header)
        print()

        # Render mazes in grid
        for row in range(num_rows):
            maze_lines = []
            status_lines = []

            for col in range(self.num_columns):
                maze_idx = row * self.num_columns + col

                if maze_idx < self.num_mazes:
                    maze = self.mazes[maze_idx]
                    agent_pos = self.agent_positions[maze_idx]
                    has_key = self.has_keys[maze_idx]
                    visited = self.visited_positions[maze_idx]

                    # Build maze lines
                    maze_repr = []
                    for i in range(maze.height):
                        line = []
                        for j in range(maze.width):
                            pos = (i, j)
                            char = self._get_cell_char(maze, pos, agent_pos, has_key, visited)
                            line.append(char)
                        maze_repr.append(''.join(line))

                    # Build status lines
                    status = [
                        f"Worker {maze_idx + 1}",
                        f"Episode: {self.episodes[maze_idx]}",
                        f"Step: {self.steps[maze_idx]}",
                        f"Success: {self.success_rates[maze_idx]:.1f}%",
                        f"Avg Steps: {self.avg_steps[maze_idx]:.1f}",
                        f"Key: {'✓' if has_key else '✗'}"
                    ]

                    maze_lines.append(maze_repr)
                    status_lines.append(status)
                else:
                    # Empty slot
                    maze_lines.append([''] * maze_height)
                    status_lines.append([''] * 6)

            # Print mazes side-by-side
            for line_idx in range(maze_height):
                line_parts = []
                for col in range(self.num_columns):
                    if col < len(maze_lines) and line_idx < len(maze_lines[col]):
                        maze_line = maze_lines[col][line_idx]
                        # Pad to consistent width
                        padded = maze_line.ljust(maze_display_width - 30)
                        line_parts.append(padded)
                    else:
                        line_parts.append(' ' * (maze_display_width - 30))
                print((' ' * spacing).join(line_parts))

            # Print status for this row
            for status_line_idx in range(6):
                status_parts = []
                for col in range(self.num_columns):
                    maze_idx = row * self.num_columns + col
                    if maze_idx < self.num_mazes and status_line_idx < len(status_lines[col]):
                        status_text = status_lines[col][status_line_idx]
                        padded = status_text.ljust(maze_display_width - 30)
                        status_parts.append(padded)
                    else:
                        status_parts.append(' ' * (maze_display_width - 30))
                print((' ' * spacing).join(status_parts))

            print()  # Space between rows

        self.frame_count += 1
        sys.stdout.flush()

    def _get_cell_char(self, maze: Maze, pos: Tuple[int, int],
                       agent_pos: Tuple[int, int], has_key: bool,
                       visited: set) -> str:
        """Get character for a cell."""
        i, j = pos

        if pos == agent_pos:
            return self._colorize('A', 'green', bold=True)
        elif pos == maze.start_pos:
            return self._colorize('S', 'blue', bold=True)
        elif pos == maze.goal_pos:
            return self._colorize('G', 'red', bold=True)
        elif pos == maze.key_pos:
            if not has_key:
                return self._colorize('K', 'yellow', bold=True)
            else:
                return ' '
        elif pos == maze.door_pos:
            return self._colorize('D', 'magenta', bold=True)
        elif pos in visited and pos != agent_pos:
            return self._colorize('.', 'yellow')
        elif maze.grid[i][j] == Cell.WALL:
            wall_char = maze._get_wall_char(i, j)
            return self._colorize(wall_char, 'white')
        else:
            return ' '

    def cleanup(self):
        """Cleanup renderer."""
        self._show_cursor()
        self._move_cursor_home()
        self._clear_screen()

