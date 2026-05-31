"""
step_size_experiment.py
-----------------------
Generates Figure 9: number of nodes and runtime depending on step_size
for RRT, RRT*, and Fast-RRT.

Run from the project folder containing grid_map.py, rrt.py, rrt_star.py,
fast_rrt.py:
    python step_size_experiment.py

Output:
    stepsize_effect.png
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
MAX_ITER = 3000
GOAL_RADIUS = 20.0
MAP_SEED = 7
RUN_SEED = 42
STEP_SIZES = [10, 15, 20, 25, 30, 40, 50]
PLANNERS = [RRT, RRTStar, FastRRT]


def make_map():
    gm = GridMap(800, 600, cell_size=20)
    gm.generate_random_map(n_rects=8, seed=MAP_SEED)
    return gm


def main():
    results = {cls.NAME: {"nodes": [], "time_ms": []} for cls in PLANNERS}

    for step in STEP_SIZES:
        print(f"\nStep size = {step}")
        for cls in PLANNERS:
            # Fresh identical map for each run
            gm = make_map()
            planner = cls(
                gm, START, GOAL,
                step_size=step,
                goal_radius=GOAL_RADIUS,
                max_iter=MAX_ITER,
                seed=RUN_SEED,
            )
            planner.plan()
            stats = planner.stats()
            results[cls.NAME]["nodes"].append(stats["nodes"])
            results[cls.NAME]["time_ms"].append(stats["time_ms"])
            print(
                f"  {cls.NAME:8s} | nodes={stats['nodes']:5d} | "
                f"time={stats['time_ms']:8.1f} ms | found={stats['path_found']}"
            )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Effect of Step Size on Efficiency", fontsize=13, fontweight="bold")

    ax = axes[0]
    for cls in PLANNERS:
        ax.plot(STEP_SIZES, results[cls.NAME]["nodes"], marker="o", label=cls.NAME)
    ax.set_title("Number of Tree Nodes")
    ax.set_xlabel("Step size")
    ax.set_ylabel("Nodes")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1]
    for cls in PLANNERS:
        ax.plot(STEP_SIZES, results[cls.NAME]["time_ms"], marker="o", label=cls.NAME)
    ax.set_title("Runtime")
    ax.set_xlabel("Step size")
    ax.set_ylabel("Time, ms")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig("stepsize_effect.png", dpi=130, bbox_inches="tight")
    print("\nSaved: stepsize_effect.png")


if __name__ == "__main__":
    main()
