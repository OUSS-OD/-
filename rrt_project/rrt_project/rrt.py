"""
rrt.py
------
Classic Rapidly-exploring Random Tree (RRT).

Reference
---------
LaValle, S.M. (1998). Rapidly-Exploring Random Trees: A New Tool for Path Planning.
"""

import time
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Tuple

from grid_map import GridMap


@dataclass
class Node:
    x: float
    y: float
    parent: Optional["Node"] = field(default=None, repr=False)

    # For RRT* cost tracking
    cost: float = 0.0


def _dist(a: Node, b: Node) -> float:
    return np.hypot(a.x - b.x, a.y - b.y)


class RRT:
    """
    Basic RRT planner.

    Parameters
    ----------
    grid_map   : GridMap
    start      : (x, y)
    goal       : (x, y)
    step_size  : float  — maximum extension length per iteration
    goal_radius: float  — distance threshold to consider goal reached
    max_iter   : int    — iteration budget
    goal_bias  : float  — probability of sampling the goal directly
    """

    NAME = "RRT"

    def __init__(
        self,
        grid_map: GridMap,
        start: Tuple[float, float],
        goal: Tuple[float, float],
        step_size: float = 25.0,
        goal_radius: float = 20.0,
        max_iter: int = 3000,
        goal_bias: float = 0.05,
        seed: int = None,
    ):
        self.map = grid_map
        self.start = Node(*start)
        self.goal = Node(*goal)
        self.step_size = step_size
        self.goal_radius = goal_radius
        self.max_iter = max_iter
        self.goal_bias = goal_bias
        self.rng = np.random.default_rng(seed)

        # Results populated after plan()
        self.nodes: List[Node] = []
        self.edges: List[Tuple[Node, Node]] = []
        self.path: List[Node] = []
        self.iterations: int = 0
        self.elapsed_ms: float = 0.0

    # ------------------------------------------------------------------
    # Core helpers (can be overridden by sub-classes)
    # ------------------------------------------------------------------

    def _sample(self) -> Node:
        """Uniform random sample with optional goal bias."""
        if self.rng.random() < self.goal_bias:
            return Node(self.goal.x, self.goal.y)
        x = self.rng.uniform(0, self.map.width)
        y = self.rng.uniform(0, self.map.height)
        return Node(x, y)

    def _nearest(self, sample: Node) -> Node:
        """Find nearest node in the tree to `sample`."""
        best = min(self.nodes, key=lambda n: _dist(n, sample))
        return best

    def _steer(self, from_node: Node, to_node: Node) -> Node:
        """Move from `from_node` toward `to_node` by at most step_size."""
        d = _dist(from_node, to_node)
        if d <= self.step_size:
            return Node(to_node.x, to_node.y)
        ratio = self.step_size / d
        nx = from_node.x + (to_node.x - from_node.x) * ratio
        ny = from_node.y + (to_node.y - from_node.y) * ratio
        return Node(nx, ny)

    def _near_goal(self, node: Node) -> bool:
        return _dist(node, self.goal) <= self.goal_radius

    def _extract_path(self, node: Node) -> List[Node]:
        path = []
        n = node
        while n is not None:
            path.append(n)
            n = n.parent
        path.reverse()
        return path

    def _path_length(self, path: List[Node]) -> float:
        if len(path) < 2:
            return 0.0
        return sum(_dist(path[i], path[i + 1]) for i in range(len(path) - 1))

    # ------------------------------------------------------------------
    # One iteration (overridable)
    # ------------------------------------------------------------------

    def _iterate(self) -> bool:
        """
        Perform one RRT iteration.
        Returns True if the goal was reached this step.
        """
        xrand = self._sample()
        xnear = self._nearest(xrand)
        xnew = self._steer(xnear, xrand)

        if not self.map.is_point_free(xnew.x, xnew.y):
            return False
        if not self.map.is_edge_free(xnear.x, xnear.y, xnew.x, xnew.y):
            return False

        xnew.parent = xnear
        self.nodes.append(xnew)
        self.edges.append((xnear, xnew))

        if self._near_goal(xnew):
            self.path = self._extract_path(xnew)
            return True

        return False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def plan(self) -> bool:
        """
        Run the planner.
        Returns True if a path was found.
        """
        self.nodes = [self.start]
        self.edges = []
        self.path = []
        self.iterations = 0

        t0 = time.perf_counter()

        for i in range(self.max_iter):
            self.iterations = i + 1
            if self._iterate():
                break

        self.elapsed_ms = (time.perf_counter() - t0) * 1000
        return len(self.path) > 0

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def stats(self) -> dict:
        return {
            "algorithm": self.NAME,
            "path_found": len(self.path) > 0,
            "nodes": len(self.nodes),
            "iterations": self.iterations,
            "path_length": round(self._path_length(self.path), 2),
            "time_ms": round(self.elapsed_ms, 2),
        }
