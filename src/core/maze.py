import random
from typing import List, Tuple, Set, Dict
from enum import Enum
from ..config.constants import NEIGHBOR_OFFSETS
from ..utils.utils import ensure_odd, get_cell_type_string, extract_vision_feature
from ..utils.maze_helpers import (
    find_path_cells, place_item_at_position, carve_simple_path, check_wall_neighbors
)


class Cell(Enum):
    WALL = '█'
    PATH = ' '
    START = 'S'
    GOAL = 'G'
    AGENT = 'A'
    VISITED = '.'
    KEY = 'K'
    DOOR = 'D'


class Maze:
    """Represents a maze generated using Prim's Algorithm with straight-line walls."""

    def __init__(self, width: int = 15, height: int = 15):
        """
        Initialize a maze using Prim's Algorithm.

        Args:
            width: Width of the maze (must be odd)
            height: Height of the maze (must be odd)
        """
        # Ensure odd dimensions for proper maze structure
        self.width = ensure_odd(width)
        self.height = ensure_odd(height)

        # Initialize grid - all walls initially
        self.grid = [[Cell.WALL for _ in range(self.width)] for _ in range(self.height)]

        # Generate maze using Prim's Algorithm
        self._generate_prims_maze()

        # Set start and goal positions (ensure they're on path cells)
        # Use odd coordinates to ensure they're on paths
        self.start_pos = (1, 1)
        # Ensure goal is at odd coordinates
        goal_x = self.height - 2 if (self.height - 2) % 2 == 1 else self.height - 3
        goal_y = self.width - 2 if (self.width - 2) % 2 == 1 else self.width - 3
        self.goal_pos = (goal_x, goal_y)

        # Ensure start and goal are paths (carve them if needed)
        if self.grid[self.start_pos[0]][self.start_pos[1]] == Cell.WALL:
            self.grid[self.start_pos[0]][self.start_pos[1]] = Cell.PATH
        if self.grid[self.goal_pos[0]][self.goal_pos[1]] == Cell.WALL:
            self.grid[self.goal_pos[0]][self.goal_pos[1]] = Cell.PATH

        # Ensure there's a path from start to goal (carve one if needed)
        self._ensure_path_to_goal()

        # Place key and door (after ensuring path exists, so door blocks the path)
        self._place_key_and_door()

        # Mark start and goal with special markers
        self.grid[self.start_pos[0]][self.start_pos[1]] = Cell.START
        self.grid[self.goal_pos[0]][self.goal_pos[1]] = Cell.GOAL

    def _generate_prims_maze(self):
        """
        Generate a perfect maze using Prim's Algorithm.
        Creates a maze with exactly one path between any two points.
        Works with a grid where path cells are at odd coordinates.
        """
        # Start with a random cell at odd coordinates (path cells)
        start_x = random.randrange(1, self.height, 2)
        start_y = random.randrange(1, self.width, 2)

        # Mark starting cell as path
        self.grid[start_x][start_y] = Cell.PATH

        # List of walls that separate visited and unvisited cells
        # Each entry is (wall_x, wall_y, visited_cell_x, visited_cell_y)
        walls = []

        # Add walls adjacent to starting cell
        # Walls are at positions between path cells (even coordinates or adjacent to odd)
        for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            wall_x = start_x + dx
            wall_y = start_y + dy
            if 0 < wall_x < self.height and 0 < wall_y < self.width:
                walls.append((wall_x, wall_y, start_x, start_y))

        # Process walls
        while walls:
            # Pick a random wall
            wall_idx = random.randrange(len(walls))
            wall_x, wall_y, visited_x, visited_y = walls.pop(wall_idx)

            # Skip if wall is already a path
            if self.grid[wall_x][wall_y] == Cell.PATH:
                continue

            # Find the unvisited cell on the other side of the wall
            # The wall is between visited_cell and unvisited_cell
            unvisited_x = 2 * wall_x - visited_x
            unvisited_y = 2 * wall_y - visited_y

            # Check if unvisited cell is within bounds and is still a wall
            if (0 < unvisited_x < self.height and 0 < unvisited_y < self.width and
                self.grid[unvisited_x][unvisited_y] == Cell.WALL):

                # Make wall and unvisited cell into paths
                self.grid[wall_x][wall_y] = Cell.PATH
                self.grid[unvisited_x][unvisited_y] = Cell.PATH

                # Add new walls adjacent to the newly visited cell
                for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                    new_wall_x = unvisited_x + dx
                    new_wall_y = unvisited_y + dy
                    if (0 < new_wall_x < self.height and 0 < new_wall_y < self.width and
                        self.grid[new_wall_x][new_wall_y] == Cell.WALL):
                        walls.append((new_wall_x, new_wall_y, unvisited_x, unvisited_y))

    def _place_key_and_door(self):
        """Place key and door in the maze at strategic positions.
        Door is always placed on the path from start to goal to block progress.
        Key is placed before the door on the path."""
        # Find a path from start to goal using BFS
        path_to_goal = self._find_path_to_goal()

        if not path_to_goal or len(path_to_goal) < 3:
            # Fallback: place them near start/goal if path is too short
            self.key_pos = (self.start_pos[0] + 2, self.start_pos[1] + 2)
            self.door_pos = (self.goal_pos[0] - 2, self.goal_pos[1] - 2)
        else:
            # Path includes start and goal, so we have at least 2 intermediate positions
            # Place door at 2/3 of the way to goal (closer to goal, but not at goal)
            door_index = len(path_to_goal) * 2 // 3
            # Ensure door is not at the goal position
            door_index = min(door_index, len(path_to_goal) - 2)
            self.door_pos = path_to_goal[door_index]

            # Place key before the door (at 1/3 of the way, or at least 2 steps before door)
            key_index = min(len(path_to_goal) // 3, door_index - 2)
            key_index = max(1, key_index)  # At least 1 step from start
            # Ensure key is not at the start position
            if key_index == 0:
                key_index = 1
            self.key_pos = path_to_goal[key_index]

            # Verify key comes before door
            if key_index >= door_index:
                # Adjust key to be at least 2 steps before door
                key_index = max(1, door_index - 2)
                self.key_pos = path_to_goal[key_index]

        # Place items at positions
        place_item_at_position(self, self.key_pos, Cell.KEY)
        place_item_at_position(self, self.door_pos, Cell.DOOR)

    def _find_path_to_goal(self) -> List[Tuple[int, int]]:
        """
        Find a path from start to goal using BFS.

        Returns:
            List of positions from start to goal (inclusive), or empty list if no path exists.
        """
        from collections import deque

        # BFS to find path
        visited = {self.start_pos: None}  # parent map
        queue = deque([self.start_pos])

        while queue:
            current = queue.popleft()

            if current == self.goal_pos:
                # Reconstruct path
                path = []
                node = current
                while node is not None:
                    path.append(node)
                    node = visited[node]
                path.reverse()
                return path

            # Check neighbors (without key requirement for pathfinding)
            for neighbor in self.get_neighbors(current, has_key=True):
                if neighbor not in visited:
                    visited[neighbor] = current
                    queue.append(neighbor)

        # No path found
        return []

    def _ensure_path_to_goal(self):
        """Ensure there's a path from start to goal using BFS."""
        # Check if path exists
        visited = set()
        queue = [self.start_pos]
        visited.add(self.start_pos)

        while queue:
            current = queue.pop(0)
            if current == self.goal_pos:
                return  # Path exists

            for neighbor in self.get_neighbors(current):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

        # If no path found, carve a simple path
        # This should rarely happen with Prim's, but just in case
        carve_simple_path(self, self.start_pos, self.goal_pos)

    def is_valid_position(self, pos: Tuple[int, int], has_key: bool = False) -> bool:
        """
        Check if a position is valid (within bounds and not a wall).

        Args:
            pos: Position to check
            has_key: Whether the agent has the key (required to pass through door)
        """
        x, y = pos
        if not (0 <= x < self.height and 0 <= y < self.width):
            return False
        cell = self.grid[x][y]

        # Wall is never valid
        if cell == Cell.WALL:
            return False

        # Door requires key
        if cell == Cell.DOOR:
            return has_key

        # All other cells (PATH, START, GOAL, KEY) are valid
        return True

    def is_key_position(self, pos: Tuple[int, int]) -> bool:
        """Check if position contains the key."""
        return pos == self.key_pos

    def is_door_position(self, pos: Tuple[int, int]) -> bool:
        """Check if position contains the door."""
        return pos == self.door_pos

    def is_goal(self, pos: Tuple[int, int]) -> bool:
        """Check if position is the goal."""
        return pos == self.goal_pos

    def get_neighbors(self, pos: Tuple[int, int], has_key: bool = False) -> List[Tuple[int, int]]:
        """Get valid neighboring positions."""
        x, y = pos
        neighbors = []
        for dx, dy in NEIGHBOR_OFFSETS:
            new_pos = (x + dx, y + dy)
            if self.is_valid_position(new_pos, has_key=has_key):
                neighbors.append(new_pos)
        return neighbors

    def get_state(self, pos: Tuple[int, int]) -> int:
        """Convert position to a unique state ID."""
        return pos[0] * self.width + pos[1]

    def get_position(self, state: int) -> Tuple[int, int]:
        """Convert state ID back to position."""
        return (state // self.width, state % self.width)

    def get_vision(self, pos: Tuple[int, int], vision_range: int, has_key: bool = False) -> Dict[str, List[str]]:
        """
        Get what the agent can see in each direction.

        Args:
            pos: Agent position
            vision_range: How many cells to look ahead
            has_key: Whether agent has key (affects door visibility)

        Returns:
            Dictionary with 'up', 'down', 'left', 'right' lists of cell types seen
        """
        x, y = pos
        vision = {
            'up': [],
            'down': [],
            'left': [],
            'right': []
        }

        # Look in each direction
        directions = {
            'up': (-1, 0),
            'down': (1, 0),
            'left': (0, -1),
            'right': (0, 1)
        }

        for direction, (dx, dy) in directions.items():
            for i in range(1, vision_range + 1):
                check_x = x + dx * i
                check_y = y + dy * i

                if not (0 <= check_x < self.height and 0 <= check_y < self.width):
                    vision[direction].append('wall')  # Out of bounds = wall
                    break

                cell = self.grid[check_x][check_y]
                cell_type = get_cell_type_string(cell)
                vision[direction].append(cell_type)

                # Stop vision if blocked
                if cell == Cell.WALL:
                    break  # Can't see through walls
                elif cell == Cell.DOOR and not has_key:
                    break  # Can't see through locked door

        return vision

    def get_vision_hash(self, pos: Tuple[int, int], vision_range: int, has_key: bool = False) -> str:
        """
        Get a hash of the vision for state representation.
        Simplified representation for Q-learning state.

        Returns:
            String representation of visible features
        """
        vision = self.get_vision(pos, vision_range, has_key)

        # Create a simplified hash: direction -> first interesting thing seen
        features = [extract_vision_feature(vision[direction])
                   for direction in ['up', 'down', 'left', 'right']]
        return '_'.join(features)

    def render(self, agent_pos: Tuple[int, int] = None) -> str:
        """Render the maze as a string with box-drawing characters."""
        lines = []
        for i in range(self.height):
            line = []
            for j in range(self.width):
                if agent_pos and (i, j) == agent_pos:
                    line.append(Cell.AGENT.value)
                elif (i, j) == self.start_pos:
                    line.append(Cell.START.value)
                elif (i, j) == self.goal_pos:
                    line.append(Cell.GOAL.value)
                else:
                    cell = self.grid[i][j]
                    # Use box-drawing characters for walls
                    if cell == Cell.WALL:
                        line.append(self._get_wall_char(i, j))
                    else:
                        line.append(cell.value)
            lines.append(''.join(line))
        return '\n'.join(lines)

    def _get_wall_char(self, x: int, y: int) -> str:
        """
        Get appropriate box-drawing character for wall at position.
        Creates straight lines by using appropriate characters based on neighbors.
        """
        neighbors = check_wall_neighbors(self, x, y)
        horizontal = neighbors['left'] or neighbors['right']
        vertical = neighbors['up'] or neighbors['down']

        # Use box-drawing characters for straight lines
        if horizontal and vertical:
            return '█'  # Intersection
        elif horizontal:
            return '━'  # Horizontal line
        elif vertical:
            return '┃'  # Vertical line
        else:
            return '█'  # Isolated wall cell
