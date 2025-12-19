"""Single maze renderer with multiple agents (ghosts) learning simultaneously."""
import sys
import time
import io
from typing import List, Tuple, Dict, Optional
from ..core.maze import Maze, Cell


# Set UTF-8 encoding for Windows compatibility
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except (AttributeError, ValueError):
        # Fallback for older Python versions
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')


class SingleMazeMultiAgentRenderer:
    """Renders a single maze with multiple agents (ghosts) learning simultaneously."""

    # Agent colors and symbols for different agents
    AGENT_COLORS = ['green', 'cyan', 'yellow', 'magenta', 'blue', 'red']
    AGENT_SYMBOLS = ['A', 'B', 'C', 'D', 'E', 'F']

    def __init__(self, maze: Maze, num_agents: int):
        """
        Initialize single-maze multi-agent renderer.

        Args:
            maze: The shared maze
            num_agents: Number of agents (ghosts) learning simultaneously
        """
        self.maze = maze
        self.num_agents = num_agents
        self.agent_positions: List[Tuple[int, int]] = [maze.start_pos] * num_agents
        self.agent_visited: List[set] = [set() for _ in range(num_agents)]
        self.agent_has_keys: List[bool] = [False] * num_agents
        self.agent_episodes: List[int] = [0] * num_agents
        self.agent_steps: List[int] = [0] * num_agents
        self.agent_max_episodes: List[int] = [0] * num_agents
        self.agent_max_steps: List[int] = [0] * num_agents
        self.agent_success_rates: List[float] = [0.0] * num_agents
        self.agent_avg_steps: List[float] = [0.0] * num_agents
        self.total_episodes_completed: int = 0
        self.total_episodes_target: int = 0
        self.start_time: Optional[float] = None
        self.frame_count = 0
        # Hide cursor and clear screen in single operation
        sys.stdout.write('\033[?25l\033[2J\033[H')
        sys.stdout.flush()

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

    def _clear_from_cursor(self):
        """Clear from cursor position to end of screen."""
        sys.stdout.write('\033[J')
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

    def update_agent_state(self, agent_id: int, pos: Tuple[int, int],
                          has_key: bool, episode: int, step: int,
                          success_rate: float, avg_steps: float,
                          max_episodes: int = 0, max_steps: int = 0):
        """Update state for a specific agent."""
        if 0 <= agent_id < self.num_agents:
            self.agent_positions[agent_id] = pos
            self.agent_has_keys[agent_id] = has_key
            self.agent_visited[agent_id].add(pos)
            self.agent_episodes[agent_id] = episode
            self.agent_steps[agent_id] = step
            self.agent_success_rates[agent_id] = success_rate
            self.agent_avg_steps[agent_id] = avg_steps
            if max_episodes > 0:
                self.agent_max_episodes[agent_id] = max_episodes
            if max_steps > 0:
                self.agent_max_steps[agent_id] = max_steps

    def set_total_progress(self, completed: int, target: int):
        """Set overall training progress."""
        self.total_episodes_completed = completed
        self.total_episodes_target = target
        # Start timer on first progress update
        if self.start_time is None and completed > 0:
            self.start_time = time.time()

    def get_elapsed_time(self) -> str:
        """Get formatted elapsed time string."""
        if self.start_time is None:
            return "0s"

        elapsed = time.time() - self.start_time
        hours = int(elapsed // 3600)
        minutes = int((elapsed % 3600) // 60)
        seconds = int(elapsed % 60)

        if hours > 0:
            return f"{hours}h {minutes}m {seconds}s"
        elif minutes > 0:
            return f"{minutes}m {seconds}s"
        else:
            return f"{seconds}s"

    def _build_progress_bar(self, current: int, total: int, width: int = 40) -> str:
        """Build a text-based progress bar."""
        if total == 0:
            return "[" + " " * width + "] 0%"

        percentage = min(100, int((current / total) * 100))
        filled = int((current / total) * width)
        empty = width - filled

        bar = "[" + "=" * filled + "-" * empty + "]"
        return f"{bar} {percentage}%"

    def render(self):
        """Render the single maze with all agents."""
        # Build entire frame in memory first
        frame_lines = []

        # Build header
        frame_lines.append("=" * 80)
        frame_lines.append("PARALLEL TRAINING - Multiple Agents Learning in Same Maze")
        frame_lines.append("=" * 80)
        frame_lines.append("")

        # Build maze with all agents
        for i in range(self.maze.height):
            line = []
            for j in range(self.maze.width):
                pos = (i, j)
                char = self._get_cell_char(pos)
                line.append(char)
            frame_lines.append(''.join(line))

        frame_lines.append("")

        # Build agent status panel
        frame_lines.append("=" * 80)
        frame_lines.append("AGENT STATUS")

        # Add overall progress bar and elapsed time
        if self.total_episodes_target > 0:
            progress_bar = self._build_progress_bar(
                self.total_episodes_completed,
                self.total_episodes_target
            )
            elapsed_time = self.get_elapsed_time()
            # Combine progress bar and elapsed time
            progress_line = f"{progress_bar} | Elapsed: {elapsed_time}"
            frame_lines.append(progress_line)
        else:
            frame_lines.append("")

        frame_lines.append("=" * 80)

        # Build agents in columns (2 columns)
        num_cols = 2
        num_rows = (self.num_agents + num_cols - 1) // num_cols

        for row in range(num_rows):
            status_lines = []
            for col in range(num_cols):
                agent_id = row * num_cols + col
                if agent_id < self.num_agents:
                    color = self.AGENT_COLORS[agent_id % len(self.AGENT_COLORS)]
                    symbol = self.AGENT_SYMBOLS[agent_id % len(self.AGENT_SYMBOLS)]
                    # Format episode and step with max values if available
                    max_ep = self.agent_max_episodes[agent_id]
                    max_step = self.agent_max_steps[agent_id]
                    episode_str = f"{self.agent_episodes[agent_id]}/{max_ep}" if max_ep > 0 else str(self.agent_episodes[agent_id])
                    step_str = f"{self.agent_steps[agent_id]}/{max_step}" if max_step > 0 else str(self.agent_steps[agent_id])

                    status = [
                        f"Agent {symbol} ({self._colorize(symbol, color, bold=True)}):",
                        f"  Episode: {episode_str}",
                        f"  Step: {step_str}",
                        f"  Success: {self.agent_success_rates[agent_id]:.1f}%",
                        f"  Avg Steps: {self.agent_avg_steps[agent_id]:.1f}",
                        f"  Key: {'✓' if self.agent_has_keys[agent_id] else '✗'}"
                    ]
                    status_lines.append(status)
                else:
                    status_lines.append([''] * 6)

            # Build status side-by-side
            for line_idx in range(6):
                parts = []
                for col in range(num_cols):
                    agent_id = row * num_cols + col
                    if agent_id < self.num_agents and line_idx < len(status_lines[col]):
                        parts.append(status_lines[col][line_idx].ljust(40))
                    else:
                        parts.append(' ' * 40)
                frame_lines.append('  '.join(parts))
            frame_lines.append("")

        frame_lines.append("=" * 80)
        frame_lines.append(f"Legend: S=Start, G=Goal, K=Key, D=Door, Agents=A-F (colored)")
        frame_lines.append("=" * 80)

        # Build complete output string with all ANSI codes in one go
        # Include cursor positioning and clearing in the same string
        output = '\033[H'  # Move cursor to home
        output += '\033[J'  # Clear from cursor to end
        output += '\n'.join(frame_lines)
        output += '\033[J'  # Clear any remaining content below

        # Single write operation
        sys.stdout.write(output)
        sys.stdout.flush()

        self.frame_count += 1

    def _get_cell_char(self, pos: Tuple[int, int]) -> str:
        """Get character for a cell, handling multiple agents."""
        i, j = pos

        # Check if multiple agents are at this position
        agents_at_pos = [idx for idx, agent_pos in enumerate(self.agent_positions) if agent_pos == pos]

        if len(agents_at_pos) > 1:
            # Multiple agents at same position - show count
            return self._colorize(str(len(agents_at_pos)), 'yellow', bold=True)
        elif len(agents_at_pos) == 1:
            # Single agent at this position
            agent_id = agents_at_pos[0]
            color = self.AGENT_COLORS[agent_id % len(self.AGENT_COLORS)]
            symbol = self.AGENT_SYMBOLS[agent_id % len(self.AGENT_SYMBOLS)]
            return self._colorize(symbol, color, bold=True)
        elif pos == self.maze.start_pos:
            return self._colorize('S', 'blue', bold=True)
        elif pos == self.maze.goal_pos:
            return self._colorize('G', 'red', bold=True)
        elif pos == self.maze.key_pos:
            # Check if any agent has the key
            if any(self.agent_has_keys):
                return ' '  # Key collected
            else:
                return self._colorize('K', 'yellow', bold=True)
        elif pos == self.maze.door_pos:
            return self._colorize('D', 'magenta', bold=True)
        else:
            # Check if any agent has visited this position
            visited_by_any = any(pos in visited for visited in self.agent_visited)
            if visited_by_any:
                # Show which agents visited (use dots with different colors)
                visiting_agents = [idx for idx, visited in enumerate(self.agent_visited) if pos in visited]
                if len(visiting_agents) > 0:
                    # Use the first agent's color for the dot
                    agent_id = visiting_agents[0]
                    color = self.AGENT_COLORS[agent_id % len(self.AGENT_COLORS)]
                    return self._colorize('.', color)

            # Wall or empty space
            if self.maze.grid[i][j] == Cell.WALL:
                wall_char = self.maze._get_wall_char(i, j)
                return self._colorize(wall_char, 'white')
            else:
                return ' '

    def cleanup(self):
        """Cleanup renderer."""
        # Single cleanup operation
        sys.stdout.write('\033[?25h\033[H\033[2J')
        sys.stdout.flush()

