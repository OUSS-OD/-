"""
rrt_star.py
-----------
RRT* — asymptotically optimal extension of RRT.

Key additions over RRT
----------------------
1. ChooseParent  : pick the minimum-cost parent among near neighbours.
2. Rewire        : offer the new node as a better parent to neighbours.

Reference
---------
Karaman & Frazzoli (2011). Sampling-based algorithms for optimal motion planning.
Int. J. Robot. Res., 30, 846–894.
"""

import numpy as np
from typing import List, Tuple

from grid_map import GridMap
from rrt import RRT, Node, _dist


class RRTStar(RRT):
    """
    RRT* planner.

    Extra parameter
    ---------------
    rewire_radius : float
        Ball radius used for neighbour search and rewiring.
        Rule of thumb: 2 * step_size.
    """

    NAME = "RRT*"

    def __init__(
        self,
        grid_map: GridMap,
        start: Tuple[float, float],
        goal: Tuple[float, float],
        step_size: float = 25.0,
        goal_radius: float = 20.0,
        max_iter: int = 3000,
        goal_bias: float = 0.05,
        rewire_radius: float = 60.0,
        seed: int = None,
    ):
        super().__init__(
            grid_map, start, goal,
            step_size=step_size,
            goal_radius=goal_radius,
            max_iter=max_iter,
            goal_bias=goal_bias,
            seed=seed,
        )
        self.rewire_radius = rewire_radius
        self._best_cost = float("inf")
        self._best_goal_node: Node = None

    # ------------------------------------------------------------------
    # RRT* specific helpers
    # ------------------------------------------------------------------

    def _near_nodes(self, node: Node) -> List[Node]:
        """Return all nodes within rewire_radius of `node`."""
        return [
            n for n in self.nodes
            if _dist(n, node) <= self.rewire_radius
        ]

    def _choose_parent(
        self,
        xnew: Node,
        xnear_default: Node,
        neighbors: List[Node],
    ) -> Node:
        """
        Select the parent that minimises total cost to xnew.
        """
        best_parent = xnear_default
        best_cost = xnear_default.cost + _dist(xnear_default, xnew)

        for n in neighbors:
            if n is xnear_default:
                continue
            candidate_cost = n.cost + _dist(n, xnew)
            if candidate_cost < best_cost:
                if self.map.is_edge_free(n.x, n.y, xnew.x, xnew.y):
                    best_cost = candidate_cost
                    best_parent = n

        xnew.cost = best_cost
        return best_parent

    def _rewire(self, xnew: Node, neighbors: List[Node]):
        """
        Check if routing through xnew gives a cheaper path
        to any neighbour; if so, update that neighbour's parent.
        """
        for n in neighbors:
            if n is xnew.parent:
                continue
            candidate_cost = xnew.cost + _dist(xnew, n)
            if candidate_cost < n.cost:
                if self.map.is_edge_free(xnew.x, xnew.y, n.x, n.y):
                    # Re-parent
                    old_edge_idx = next(
                        (i for i, (a, b) in enumerate(self.edges) if b is n),
                        None,
                    )
                    if old_edge_idx is not None:
                        self.edges.pop(old_edge_idx)
                    n.parent = xnew
                    n.cost = candidate_cost
                    self.edges.append((xnew, n))
                    self._propagate_cost(n)

    def _propagate_cost(self, node: Node):
        """Recursively update costs of descendants after a rewire."""
        for n in self.nodes:
            if n.parent is node:
                n.cost = node.cost + _dist(node, n)
                self._propagate_cost(n)

    # ------------------------------------------------------------------
    # Override one iteration
    # ------------------------------------------------------------------

    def _iterate(self) -> bool:
        xrand = self._sample()
        xnear = self._nearest(xrand)
        xnew = self._steer(xnear, xrand)

        if not self.map.is_point_free(xnew.x, xnew.y):
            return False
        if not self.map.is_edge_free(xnear.x, xnear.y, xnew.x, xnew.y):
            return False

        # Choose best parent
        neighbors = self._near_nodes(xnew)
        best_parent = self._choose_parent(xnew, xnear, neighbors)
        xnew.parent = best_parent

        self.nodes.append(xnew)
        self.edges.append((best_parent, xnew))

        # Rewire
        self._rewire(xnew, neighbors)

        # Check goal
        if self._near_goal(xnew):
            candidate_cost = xnew.cost + _dist(xnew, self.goal)
            if candidate_cost < self._best_cost:
                self._best_cost = candidate_cost
                self._best_goal_node = xnew
                self.path = self._extract_path(xnew)

        return False  # keep iterating to optimise

    def plan(self) -> bool:
        self._best_cost = float("inf")
        self._best_goal_node = None
        result = super().plan()
        return len(self.path) > 0
