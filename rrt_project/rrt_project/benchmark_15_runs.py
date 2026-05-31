"""
benchmark_15_runs.py
--------------------
Generates Figure 10: path length over 15 runs with seeds 0-14
for RRT, RRT*, and Fast-RRT.

Run from the project folder containing grid_map.py, rrt.py, rrt_star.py,
fast_rrt.py:
    python benchmark_15_runs.py

Output:
    path_quality_runs.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from grid_map import GridMap
from rrt import RRT
from rrt_star import RRTStar
from fast_rrt import FastRRT


START = (30, 300)
GOAL = (770, 300)
STEP_SIZE = 25.0
MAX_ITER = 3000
GOAL_RADIUS = 20.0
MAP_SEED = 7
SEEDS = list(range(15))
PLANNERS = [RRT, RRTStar, FastRRT]


def make_map():
    gm = GridMap(800, 600, cell_size=20)
    gm.generate_random_map(n_rects=8, seed=MAP_SEED)
    return gm


def main():
    lengths = {cls.NAME: [] for cls in PLANNERS}

    for cls in PLANNERS:
        print(f"\nRunning {cls.NAME}")
        for seed in SEEDS:
            gm = make_map()
            planner = cls(
                gm, START, GOAL,
                step_size=STEP_SIZE,
                goal_radius=GOAL_RADIUS,
                max_iter=MAX_ITER,
                seed=seed,
            )
            planner.plan()
            stats = planner.stats()
            # Use 0 when the path is not found, matching the report-style line plot.
            length = stats["path_length"] if stats["path_found"] else 0
            lengths[cls.NAME].append(length)
            print(f"  seed={seed:2d} | length={length:7.1f} | found={stats['path_found']}")

    plt.figure(figsize=(10, 5))
    for cls in PLANNERS:
        plt.plot(SEEDS, lengths[cls.NAME], marker="o", label=cls.NAME)

    plt.title("Path Length Over 15 Runs (seed 0–14)", fontsize=13, fontweight="bold")
    plt.xlabel("Run number / seed")
    plt.ylabel("Path length")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("path_quality_runs.png", dpi=130, bbox_inches="tight")
    print("\nSaved: path_quality_runs.png")


if __name__ == "__main__":
    main()
