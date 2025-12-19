import os
import sys
import time
from typing import List, Tuple, Optional
from ..core.maze import Maze, Cell


class TerminalRenderer:
    """Terminal-based renderer for the maze and agent with smooth rendering."""

    def __init__(self, maze: Maze, clear_interval: int = 50):
        """
        Initialize renderer.

        Args:
            maze: The maze to render
            clear_interval: Clear terminal every N frames (0 to disable)
        """
        self.maze = maze
        self.visited_positions = set()
        self.last_frame: Optional[List[str]] = None
        self.use_alt_buffer = False  # Disable alt buffer for better compatibility
        self.clear_interval = clear_interval
        self.frame_count = 0
        if self.use_alt_buffer:
            self._setup_terminal()
        self._hide_cursor()

    def _setup_terminal(self):
        """Setup terminal for smooth rendering."""
        # Enable alternative screen buffer if available
        if sys.stdout.isatty():
            sys.stdout.write('\033[?1049h')  # Enable alternative buffer
            sys.stdout.flush()

    def _cleanup_terminal(self):
        """Cleanup terminal settings."""
        self._show_cursor()
        if self.use_alt_buffer and sys.stdout.isatty():
            sys.stdout.write('\033[?1049l')  # Disable alternative buffer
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
        """Move cursor to home position (top-left)."""
        sys.stdout.write('\033[H')
        sys.stdout.flush()

    def _clear_from_cursor(self):
        """Clear from cursor position to end of screen."""
        sys.stdout.write('\033[J')
        sys.stdout.flush()

    def clear_screen(self):
        """Clear the terminal screen smoothly."""
        self._move_cursor_home()
        self._clear_from_cursor()
        self.frame_count = 0  # Reset frame counter after clear

    def reset_frame_counter(self):
        """Reset the frame counter (useful for new episodes)."""
        self.frame_count = 0

    def render(self, agent_pos: Tuple[int, int], episode: int = 0,
               step: int = 0, success: bool = False, stats: dict = None,
               has_key: bool = False, thinking: bool = False,
               action_q_values: dict = None, best_action: int = None):
        """
        Render the maze with agent position using smooth updates.

        Args:
            agent_pos: Current agent position
            episode: Current episode number
            step: Current step in episode
            success: Whether goal was reached
            stats: Dictionary with statistics
            has_key: Whether agent has collected the key
            thinking: Whether agent is currently thinking
            action_q_values: Dictionary of action -> Q-value for display
            best_action: Best action index for display
        """
        self.visited_positions.add(agent_pos)

        # Action names for display
        action_names = {0: "→", 1: "↓", 2: "←", 3: "↑"}

        # Determine discovered items and current objective
        found_key = has_key or self.maze.key_pos in self.visited_positions
        found_door = self.maze.door_pos in self.visited_positions

        # Determine what agent is looking for
        if success:
            looking_for = "Goal reached!"
        elif has_key and found_door:
            looking_for = "Goal"
        elif has_key:
            looking_for = "Door"
        elif found_key:
            looking_for = "Key (collect it)"
        else:
            looking_for = "Key"

        # Build frame in memory
        frame_lines = []

        # Header
        frame_lines.append("=" * 80)
        header_line = f"Q-Learning Maze Solver - Episode {episode} | Step {step}"
        frame_lines.append(header_line)
        if stats:
            frame_lines.append(f"Success Rate: {stats.get('success_rate', 0):.1f}% | "
                             f"Avg Steps: {stats.get('avg_steps', 0):.1f} | "
                             f"Epsilon: {stats.get('epsilon', 0):.3f}")
        frame_lines.append("=" * 80)
        frame_lines.append("")

        # Render maze with status panel on the right
        status_panel_width = 30
        maze_width = self.maze.width

        for i in range(self.maze.height):
            maze_line = self._build_maze_line(i, agent_pos, has_key)
            maze_str = ''.join(maze_line)

            # Add status panel on the right
            status_str = self._build_status_line(
                i, found_key, found_door, looking_for, success, has_key,
                thinking, action_q_values, best_action, action_names, status_panel_width
            )

            # Pad status string to ensure consistent width
            status_str = status_str.ljust(status_panel_width - 1) + "│"

            # Combine maze and status
            combined_line = maze_str + "  " + status_str
            frame_lines.append(combined_line)

        # Fill remaining status panel lines if maze is shorter than status panel
        status_lines_needed = 14  # Updated for thinking section
        if self.maze.height < status_lines_needed:
            for i in range(self.maze.height, status_lines_needed):
                status_str = self._build_status_line(
                    i, found_key, found_door, looking_for, success, has_key,
                    thinking, action_q_values, best_action, action_names, status_panel_width
                )
                status_str = status_str.ljust(status_panel_width - 1) + "│"
                empty_maze = " " * maze_width
                combined_line = empty_maze + "  " + status_str
                frame_lines.append(combined_line)

        frame_lines.append("")
        if success:
            frame_lines.append(self._colorize("✓ GOAL REACHED!", 'green', bold=True))
        footer_line = "=" * (maze_width + status_panel_width + 2)
        frame_lines.append(footer_line)
        frame_lines.append("Legend: S=Start, G=Goal, K=Key, D=Door, A=Agent, .=Visited, █/━/┃=Wall")
        frame_lines.append(footer_line)

        # Render frame smoothly
        self._render_frame(frame_lines)
        self.last_frame = frame_lines

    def render_path(self, path: List[Tuple[int, int]], episode: int,
                   steps: int, success: bool, stats: dict = None):
        """Render the complete path taken."""
        frame_lines = self._build_path_header(episode, success, stats)

        # Create path set for visualization
        path_set = set(path)

        # Build maze with path highlighted
        for i in range(self.maze.height):
            line = self._build_path_line(i, path_set)
            frame_lines.append(''.join(line))

        frame_lines.extend(self._build_path_footer(len(path)))

        # Render frame smoothly
        self._render_frame(frame_lines)
        self.last_frame = frame_lines

    def _render_frame(self, frame_lines: List[str]):
        """Render a frame smoothly by updating only what changed."""
        self.frame_count += 1

        # Periodically clear the terminal for clean restarts
        if self.clear_interval > 0 and self.frame_count % self.clear_interval == 0:
            self.clear_screen()
            self.frame_count = 0  # Reset counter after clear

        # Move cursor to home position
        self._move_cursor_home()

        # Print all lines at once to reduce flicker
        frame_text = '\n'.join(frame_lines)

        # If we have a last frame, we could do diff-based updates, but for simplicity
        # we'll just overwrite everything (still faster than clear + print)
        sys.stdout.write(frame_text)

        # Clear any remaining lines from previous frame if new frame is shorter
        if self.last_frame and len(frame_lines) < len(self.last_frame):
            remaining_lines = len(self.last_frame) - len(frame_lines)
            for _ in range(remaining_lines):
                sys.stdout.write('\033[K')  # Clear line
                sys.stdout.write('\n')

        sys.stdout.flush()

    def _build_maze_line(self, row: int, agent_pos: Tuple[int, int], has_key: bool) -> List[str]:
        """Build a single line of the maze for rendering."""
        line = []
        for j in range(self.maze.width):
            pos = (row, j)
            char = self._get_cell_char(pos, agent_pos, has_key)
            line.append(char)
        return line

    def _get_cell_char(self, pos: Tuple[int, int], agent_pos: Tuple[int, int],
                       has_key: bool) -> str:
        """Get the character to display for a cell position."""
        i, j = pos

        if pos == agent_pos:
            return self._colorize('A', 'green', bold=True)
        elif pos == self.maze.start_pos:
            return self._colorize('S', 'blue', bold=True)
        elif pos == self.maze.goal_pos:
            return self._colorize('G', 'red', bold=True)
        elif pos == self.maze.key_pos:
            # Only show key if not collected
            if not has_key:
                return self._colorize('K', 'yellow', bold=True)
            else:
                return ' '  # Key collected, show as path
        elif pos == self.maze.door_pos:
            return self._colorize('D', 'magenta', bold=True)
        elif pos in self.visited_positions and pos != agent_pos:
            return self._colorize('.', 'yellow')
        elif self.maze.grid[i][j] == Cell.WALL:
            wall_char = self.maze._get_wall_char(i, j)
            return self._colorize(wall_char, 'white')
        else:
            return ' '

    def _build_status_line(self, line_index: int, found_key: bool, found_door: bool,
                          looking_for: str, success: bool, has_key: bool,
                          thinking: bool, action_q_values: dict, best_action: int,
                          action_names: dict, status_panel_width: int) -> str:
        """Build a single line of the status panel."""
        if line_index == 0:
            return "│ STATUS"
        elif line_index == 1:
            return "│" + "─" * (status_panel_width - 2)
        elif line_index == 2:
            icon = "✓" if found_key else "✗"
            color = 'green' if found_key else 'red'
            return f"│ Found Key: {self._colorize(icon, color, bold=True)}"
        elif line_index == 3:
            icon = "✓" if found_door else "✗"
            color = 'green' if found_door else 'red'
            return f"│ Found Door: {self._colorize(icon, color, bold=True)}"
        elif line_index == 4:
            return "│" + "─" * (status_panel_width - 2)
        elif line_index == 5:
            return f"│ Looking for:"
        elif line_index == 6:
            color = 'green' if success else 'cyan'
            return f"│ {self._colorize(looking_for, color, bold=True)}"
        elif line_index == 7:
            return "│"
        elif line_index == 8:
            key_status = self._colorize("HAS KEY", 'yellow', bold=True) if has_key else "No key"
            return f"│ Key Status: {key_status}"
        elif line_index == 9:
            return "│" + "─" * (status_panel_width - 2)
        elif line_index == 10:
            if thinking:
                return f"│ {self._colorize('THINKING...', 'cyan', bold=True)}"
            return "│"
        elif line_index == 11 and thinking and action_q_values:
            if best_action is not None and best_action in action_names:
                best_q = action_q_values.get(best_action, 0.0)
                action_name = action_names[best_action]
                return f"│ Best: {action_name} (Q={best_q:.2f})"
            return "│"
        elif line_index == 12 and thinking and action_q_values:
            from utils import format_q_values_display
            q_vals_str = format_q_values_display(action_q_values, action_names, status_panel_width - 5)
            return f"│ Q: {q_vals_str}"
        else:
            return "│"

    def _colorize(self, text: str, color: str, bold: bool = False) -> str:
        """Add ANSI color codes to text."""
        colors = {
            'black': '\033[30m',
            'red': '\033[31m',
            'green': '\033[32m',
            'yellow': '\033[33m',
            'blue': '\033[34m',
            'magenta': '\033[35m',
            'cyan': '\033[36m',
            'white': '\033[37m',
            'reset': '\033[0m'
        }

        bold_code = '\033[1m' if bold else ''
        color_code = colors.get(color, '')
        reset_code = colors['reset']

        return f"{bold_code}{color_code}{text}{reset_code}"

    def _build_path_header(self, episode: int, success: bool, stats: dict) -> List[str]:
        """Build header for path rendering."""
        lines = []
        lines.append("=" * 60)
        lines.append(f"Episode {episode} Complete - {'SUCCESS' if success else 'FAILED'}")
        if stats:
            lines.append(f"Success Rate: {stats.get('success_rate', 0):.1f}% | "
                        f"Avg Steps: {stats.get('avg_steps', 0):.1f}")
        lines.append("=" * 60)
        lines.append("")
        return lines

    def _build_path_line(self, row: int, path_set: set) -> List[str]:
        """Build a single line for path rendering."""
        line = []
        for j in range(self.maze.width):
            pos = (row, j)
            if pos == self.maze.start_pos:
                line.append(self._colorize('S', 'blue', bold=True))
            elif pos == self.maze.goal_pos:
                line.append(self._colorize('G', 'red', bold=True))
            elif pos == self.maze.key_pos:
                line.append(self._colorize('K', 'yellow', bold=True))
            elif pos == self.maze.door_pos:
                line.append(self._colorize('D', 'magenta', bold=True))
            elif pos in path_set:
                line.append(self._colorize('*', 'green'))
            elif self.maze.grid[row][j] == Cell.WALL:
                wall_char = self.maze._get_wall_char(row, j)
                line.append(self._colorize(wall_char, 'white'))
            else:
                line.append(' ')
        return line

    def _build_path_footer(self, path_length: int) -> List[str]:
        """Build footer for path rendering."""
        return [
            "",
            f"Path length: {path_length} steps",
            "=" * 60
        ]

    def __del__(self):
        """Cleanup on destruction."""
        self._cleanup_terminal()
