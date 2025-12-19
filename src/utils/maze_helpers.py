"""Helper functions for maze generation and operations."""
from typing import List, Tuple, Dict, TYPE_CHECKING

if TYPE_CHECKING:
    from ..core.maze import Cell, Maze


def find_path_cells(maze, exclude_positions: List[Tuple[int, int]] = None) -> List[Tuple[int, int]]:
    """Find all path cells in the maze, excluding specified positions."""
    # Import here to avoid circular dependency
    from ..core.maze import Cell

    path_cells = []
    exclude = set(exclude_positions) if exclude_positions else set()

    for i in range(1, maze.height - 1, 2):
        for j in range(1, maze.width - 1, 2):
            pos = (i, j)
            if maze.grid[i][j] == Cell.PATH and pos not in exclude:
                path_cells.append(pos)

    return path_cells


def place_item_at_position(maze, pos: Tuple[int, int], cell_type):
    """Place an item at a position, ensuring it's on a path."""
    # Import here to avoid circular dependency
    from ..core.maze import Cell

    if maze.grid[pos[0]][pos[1]] == Cell.WALL:
        maze.grid[pos[0]][pos[1]] = Cell.PATH
    maze.grid[pos[0]][pos[1]] = cell_type


def carve_simple_path(maze, start: Tuple[int, int], end: Tuple[int, int]):
    """Carve a simple L-shaped path from start to end."""
    # Import here to avoid circular dependency
    from ..core.maze import Cell

    x, y = start
    gx, gy = end

    # Carve horizontal path
    for j in range(min(y, gy), max(y, gy) + 1):
        if maze.grid[x][j] == Cell.WALL:
            maze.grid[x][j] = Cell.PATH

    # Carve vertical path
    for i in range(min(x, gx), max(x, gx) + 1):
        if maze.grid[i][gy] == Cell.WALL:
            maze.grid[i][gy] = Cell.PATH


def check_wall_neighbors(maze, x: int, y: int) -> Dict[str, bool]:
    """Check if neighbors are walls."""
    # Import here to avoid circular dependency
    from ..core.maze import Cell

    return {
        'up': x > 0 and maze.grid[x - 1][y] == Cell.WALL,
        'down': x < maze.height - 1 and maze.grid[x + 1][y] == Cell.WALL,
        'left': y > 0 and maze.grid[x][y - 1] == Cell.WALL,
        'right': y < maze.width - 1 and maze.grid[x][y + 1] == Cell.WALL
    }

