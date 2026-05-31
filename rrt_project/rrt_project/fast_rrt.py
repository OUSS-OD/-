"""
fast_rrt.py
-----------
Fast-RRT — near-optimal path planner from:

  Wu et al. (2021). "Fast-RRT: A RRT-Based Optimal Path Finding Method."
  Applied Sciences, 11, 11777.

Two modules
-----------
1. Improved-RRT   (Fast-Sampling + Random-Steering)
2. Fast-Optimal   (Path-Fusion + Path-Fine-Tuning)

Complexity notes
----------------
Time  : O(n log n) per iteration if a kd-tree is used for nearest;
        here O(n) plain scan, same as RRT/RRT*.
Space : O(n) nodes + O(P) per path stored for fusion.
"""

import numpy as np
from typing import List, Optional, Tuple, Set

from grid_map import GridMap
from rrt import RRT, Node, _dist


# ======================================================================
# Module 1 – Improved RRT
# ======================================================================

class ImprovedRRT(RRT):
    """
    RRT with Fast-Sampling and Random-Steering.
    """

    NAME = "Improved-RRT"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Track explored cells (row * cols + col)
        self._explored: Set[int] = set()

    # ------------------------------------------------------------------
    # Fast-Sampling (Algorithm 5 in paper)
    # ------------------------------------------------------------------

    def _cell_key(self, x: float, y: float) -> int:
        col = min(int(x // self.map.cell_size), self.map.cols - 1)
        row = min(int(y // self.map.cell_size), self.map.rows - 1)
        return row * self.map.cols + col

    def _mark_explored(self, x: float, y: float):
        self._explored.add(self._cell_key(x, y))

    def _is_explored(self, x: float, y: float) -> bool:
        return self._cell_key(x, y) in self._explored

    def _sample(self) -> Node:
        """
        Fast-Sampling: keep re-sampling until we land in an unexplored cell.
        Fall back to a regular sample after 30 attempts to avoid infinite loops.
        """
        if self.rng.random() < self.goal_bias:
            return Node(self.goal.x, self.goal.y)

        for _ in range(30):
            x = self.rng.uniform(0, self.map.width)
            y = self.rng.uniform(0, self.map.height)
            if not self._is_explored(x, y):
                return Node(x, y)

        # Fallback: uniform
        x = self.rng.uniform(0, self.map.width)
        y = self.rng.uniform(0, self.map.height)
        return Node(x, y)

    # ------------------------------------------------------------------
    # Random-Steering / Fast-Expand (Algorithm 6 in paper)
    # ------------------------------------------------------------------

    def _steer_random(self, from_node: Node, to_node: Node) -> Optional[Node]:
        """
        Try the direct direction first; if blocked, try a random angle.
        Returns None if both attempts fail.
        """
        # Primary direction
        candidate = self._steer(from_node, to_node)
        if (self.map.is_point_free(candidate.x, candidate.y) and
                self.map.is_edge_free(from_node.x, from_node.y,
                                      candidate.x, candidate.y)):
            return candidate

        # Random direction fallback
        theta = self.rng.uniform(0, 2 * np.pi)
        nx = from_node.x + np.cos(theta) * self.step_size
        ny = from_node.y + np.sin(theta) * self.step_size
        nx = np.clip(nx, 0, self.map.width - 1)
        ny = np.clip(ny, 0, self.map.height - 1)
        if (self.map.is_point_free(nx, ny) and
                self.map.is_edge_free(from_node.x, from_node.y, nx, ny)):
            return Node(nx, ny)

        return None

    # ------------------------------------------------------------------
    # Iteration override
    # ------------------------------------------------------------------

    def _iterate(self) -> bool:
        xrand = self._sample()
        xnear = self._nearest(xrand)
        xnew = self._steer_random(xnear, xrand)

        if xnew is None:
            return False

        xnew.parent = xnear
        self.nodes.append(xnew)
        self.edges.append((xnear, xnew))
        self._mark_explored(xnew.x, xnew.y)

        if self._near_goal(xnew):
            self.path = self._extract_path(xnew)
            return True

        return False

    def plan(self) -> bool:
        self._explored.clear()
        return super().plan()


# ======================================================================
# Module 2 – Fast-Optimal (path fusion + fine-tuning)
# ======================================================================

def _path_len(path: List[Node]) -> float:
    if len(path) < 2:
        return float("inf")
    return sum(_dist(path[i], path[i + 1]) for i in range(len(path) - 1))


def path_fusion(p_best: List[Node], p_new: List[Node],
                threshold: float = 30.0) -> List[Node]:
    """
    Algorithm 7 – Path Fusion.

    Find intersection points between the two paths, then stitch
    together the cheaper sub-segments.

    Parameters
    ----------
    p_best    : current best path (list of Node)
    p_new     : newly found path  (list of Node)
    threshold : distance below which two waypoints are 'intersecting'

    Returns
    -------
    A fused path that is no worse than either input.
    """
    if not p_best:
        return p_new
    if not p_new:
        return p_best

    # Collect intersection index pairs
    intersections = [(0, 0), (len(p_best) - 1, len(p_new) - 1)]
    for i, nb in enumerate(p_best):
        for j, nn in enumerate(p_new):
            if _dist(nb, nn) < threshold:
                # Use midpoint as overlap point (simplified)
                mid = Node((nb.x + nn.x) / 2, (nb.y + nn.y) / 2)
                intersections.append((i, j))

    # Sort by index in p_best
    intersections = sorted(set(intersections), key=lambda t: t[0])
    if len(intersections) < 2:
        return p_best if _path_len(p_best) <= _path_len(p_new) else p_new

    fused: List[Node] = []
    for k in range(len(intersections) - 1):
        s_b, s_n = intersections[k]
        e_b, e_n = intersections[k + 1]

        sub_best = p_best[s_b: e_b + 1]
        sub_new = p_new[s_n: e_n + 1]

        l_best = _path_len(sub_best)
        l_new = _path_len(sub_new)

        chosen = sub_best if l_best <= l_new else sub_new
        # Avoid duplicating the junction node
        if fused and chosen and _dist(fused[-1], chosen[0]) < 1:
            chosen = chosen[1:]
        fused.extend(chosen)

    return fused if fused else p_best


def path_fine_tuning(path: List[Node],
                     grid_map: GridMap) -> List[Node]:
    """
    Algorithm 8 – Path Fine-Tuning.

    Walk through intersection / waypoints and shortcut any pair of
    non-adjacent nodes that have a direct obstacle-free line between them.
    This reduces unnecessary turns and shortens the path.
    """
    if len(path) < 3:
        return path

    tuned = [path[0]]
    i = 0
    while i < len(path) - 1:
        # Look ahead as far as possible for a free direct edge
        j = len(path) - 1
        while j > i + 1:
            if grid_map.is_edge_free(path[i].x, path[i].y,
                                     path[j].x, path[j].y):
                tuned.append(path[j])
                i = j
                break
            j -= 1
        else:
            tuned.append(path[i + 1])
            i += 1

    return tuned


# ======================================================================
# Full Fast-RRT planner
# ======================================================================

class FastRRT(ImprovedRRT):
    """
    Full Fast-RRT: Improved-RRT for initial path search,
    then iterative path fusion + fine-tuning for near-optimal result.

    Extra parameter
    ---------------
    extra_iter_after_goal : int
        How many more iterations to run after first path is found,
        generating new paths to fuse with. Analogous to RRT*'s
        continued sampling for optimisation.
    fusion_threshold : float
        Proximity distance for path-fusion intersection detection.
    """

    NAME = "Fast-RRT"

    def __init__(
        self,
        grid_map: GridMap,
        start: Tuple[float, float],
        goal: Tuple[float, float],
        step_size: float = 25.0,
        goal_radius: float = 20.0,
        max_iter: int = 3000,
        goal_bias: float = 0.05,
        extra_iter_after_goal: int = 500,
        fusion_threshold: float = 30.0,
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
        self.extra_iter_after_goal = extra_iter_after_goal
        self.fusion_threshold = fusion_threshold

        self._best_cost: float = float("inf")
        self._collected_paths: List[List[Node]] = []

    # ------------------------------------------------------------------

    def _iterate(self) -> bool:
        """
        One Fast-RRT iteration.
        When goal is reached, fuse and fine-tune; keep running.
        """
        xrand = self._sample()
        xnear = self._nearest(xrand)
        xnew = self._steer_random(xnear, xrand)

        if xnew is None:
            return False

        xnew.parent = xnear
        self.nodes.append(xnew)
        self.edges.append((xnear, xnew))
        self._mark_explored(xnew.x, xnew.y)

        if self._near_goal(xnew):
            raw_path = self._extract_path(xnew)
            raw_cost = _path_len(raw_path)

            # Path fusion with current best
            if self._collected_paths:
                fused = path_fusion(
                    self.path, raw_path, self.fusion_threshold
                )
                tuned = path_fine_tuning(fused, self.map)
                candidate = tuned
            else:
                candidate = path_fine_tuning(raw_path, self.map)

            candidate_cost = _path_len(candidate)
            if candidate_cost < self._best_cost:
                self._best_cost = candidate_cost
                self.path = candidate

            self._collected_paths.append(raw_path)
            return True   # signal "goal reached at least once"

        return False

    def plan(self) -> bool:
        self._best_cost = float("inf")
        self._collected_paths = []
        self._explored.clear()

        import time
        self.nodes = [self.start]
        self.edges = []
        self.path = []
        self.iterations = 0

        t0 = time.perf_counter()
        goal_found_iter = None

        for i in range(self.max_iter):
            self.iterations = i + 1
            reached = self._iterate()
            if reached and goal_found_iter is None:
                goal_found_iter = i + 1

            # After first goal, run extra_iter_after_goal more rounds
            if goal_found_iter is not None:
                if (i - goal_found_iter) >= self.extra_iter_after_goal:
                    break

        self.elapsed_ms = (time.perf_counter() - t0) * 1000
        return len(self.path) > 0
