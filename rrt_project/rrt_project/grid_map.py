"""
grid_map.py
-----------
Stores the 2-D obstacle map (grid) and provides
collision-checking helpers used by all planners.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches


class GridMap:
    """
    A 2-D occupancy grid.

    Attributes
    ----------
    width, height : int
        Map dimensions in pixels / continuous units.
    cell_size : int
        Side length of one grid cell.
    grid : np.ndarray (rows x cols), dtype uint8
        0 = free, 1 = obstacle.
    """

    def __init__(self, width: int = 800, height: int = 600, cell_size: int = 20):
        self.width = width
        self.height = height
        self.cell_size = cell_size
        self.cols = width // cell_size
        self.rows = height // cell_size
        self.grid = np.zeros((self.rows, self.cols), dtype=np.uint8)

    # ------------------------------------------------------------------
    # Map builders
    # ------------------------------------------------------------------

    def clear(self):
        """Remove all obstacles."""
        self.grid[:] = 0

    def add_rect_obstacle(self, x: float, y: float, w: float, h: float):
        """
        Mark a rectangle as obstacle.
        (x, y) is the top-left corner in continuous coords.
        """
        c0 = int(x // self.cell_size)
        r0 = int(y // self.cell_size)
        c1 = int((x + w) // self.cell_size) + 1
        r1 = int((y + h) // self.cell_size) + 1
        c0, r0 = max(c0, 0), max(r0, 0)
        c1, r1 = min(c1, self.cols), min(r1, self.rows)
        self.grid[r0:r1, c0:c1] = 1

    def generate_random_map(self, n_rects: int = 8, seed: int = None):
        """
        Randomly place rectangular obstacles, plus two narrow-passage walls.
        Leaves a clear corridor near the map borders so start/goal are reachable.
        """
        rng = np.random.default_rng(seed)
        self.clear()

        # Random rectangles
        for _ in range(n_rects):
            cw = rng.integers(2, 6)
            rh = rng.integers(2, 5)
            c0 = int(rng.integers(2, self.cols - cw - 2))
            r0 = int(rng.integers(1, self.rows - rh - 1))
            self.grid[r0: r0 + rh, c0: c0 + cw] = 1

        # Two narrow-passage vertical walls
        mid_row = self.rows // 2
        for col_frac in (0.35, 0.65):
            cp = int(self.cols * col_frac)
            for r in range(self.rows):
                if r not in (mid_row - 1, mid_row):
                    self.grid[r, cp] = 1

    def generate_maze_map(self):
        """A hand-crafted maze with corridors."""
        self.clear()
        obstacles = [
            # (x, y, w, h)
            (100, 0,   20, 300),
            (100, 400, 20, 200),
            (250, 100, 20, 500),
            (400, 0,   20, 400),
            (400, 500, 20, 100),
            (550, 100, 20, 500),
            (650, 0,   20, 350),
            (650, 450, 20, 150),
        ]
        for (x, y, w, h) in obstacles:
            self.add_rect_obstacle(x, y, w, h)

    # ------------------------------------------------------------------
    # Collision checks
    # ------------------------------------------------------------------

    def is_point_free(self, x: float, y: float) -> bool:
        """Return True if (x, y) is inside the map and not an obstacle."""
        if x < 0 or x >= self.width or y < 0 or y >= self.height:
            return False
        col = int(x // self.cell_size)
        row = int(y // self.cell_size)
        col = min(col, self.cols - 1)
        row = min(row, self.rows - 1)
        return self.grid[row, col] == 0

    def is_edge_free(self, x1: float, y1: float,
                     x2: float, y2: float,
                     check_steps: int = None) -> bool:
        """
        Discrete ray-march collision check between two points.
        Uses ~5-unit steps along the segment by default.
        """
        dist = np.hypot(x2 - x1, y2 - y1)
        if dist < 1e-6:
            return self.is_point_free(x1, y1)
        steps = check_steps if check_steps else max(2, int(dist / 5))
        for i in range(steps + 1):
            t = i / steps
            x = x1 + (x2 - x1) * t
            y = y1 + (y2 - y1) * t
            if not self.is_point_free(x, y):
                return False
        return True

    # ------------------------------------------------------------------
    # Visualisation helpers
    # ------------------------------------------------------------------

    def draw(self, ax: plt.Axes):
        """Draw the grid onto a Matplotlib axes."""
        cs = self.cell_size
        for r in range(self.rows):
            for c in range(self.cols):
                if self.grid[r, c] == 1:
                    rect = patches.Rectangle(
                        (c * cs, r * cs), cs, cs,
                        linewidth=0, facecolor='#2c2c2a'
                    )
                    ax.add_patch(rect)

        # Light grid lines
        for c in range(self.cols + 1):
            ax.axvline(c * cs, color='#e0e0e0', linewidth=0.3, zorder=0)
        for r in range(self.rows + 1):
            ax.axhline(r * cs, color='#e0e0e0', linewidth=0.3, zorder=0)

        ax.set_xlim(0, self.width)
        ax.set_ylim(0, self.height)
        ax.set_aspect('equal')
        ax.invert_yaxis()
