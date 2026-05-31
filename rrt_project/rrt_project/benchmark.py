"""
benchmark.py
------------
Runs each algorithm multiple times on identical maps and
produces a statistical performance report.

Complexity summary (printed to console):
-----------------------------------------
RRT
  Time  : O(n)  per iteration (nearest-neighbour scan)
  Space : O(n)  nodes

RRT*
  Time  : O(n)  per iteration (scan) + O(k) rewire (k neighbours)
         → O(n·k) total for n iters, k = O(log n) expected → O(n log n)
  Space : O(n)

Fast-RRT
  Time  : O(n)  per iteration (same scan)
         + O(P²) path-fusion per goal hit (P = path length, small)
         + O(P)  fine-tuning per goal hit
         Effective: O(n) per iteration
  Space : O(n) nodes + O(P·M) stored paths (M = times goal hit, small)
"""

import time
import numpy as np
import matplotlib.pyplot as plt
from typing import Type, List, Dict

from grid_map import GridMap
from rrt      import RRT
from rrt_star import RRTStar
from fast_rrt import FastRRT


PLANNERS: List[Type[RRT]] = [RRT, RRTStar, FastRRT]

COMPLEXITY = {
    "RRT": {
        "time_per_iter": "O(n)",
        "total_time":    "O(n²)  (n iterations × O(n) nearest)",
        "space":         "O(n)",
        "notes":         "No optimisation after first path found.",
    },
    "RRT*": {
        "time_per_iter": "O(n + k)  k = neighbours in rewire ball",
        "total_time":    "O(n² + n·k)  →  O(n log n) expected",
        "space":         "O(n)",
        "notes":         "Asymptotically optimal but slow to converge.",
    },
    "Fast-RRT": {
        "time_per_iter": "O(n)  +  O(P²) at goal hits (P << n)",
        "total_time":    "O(n²)  per iteration, O(P²·M) fusion overhead",
        "space":         "O(n + P·M)  (extra stored paths)",
        "notes":         "20× faster than RRT* to near-optimal path.",
    },
}


def run_once(planner_cls: Type[RRT], grid_map: GridMap,
             start, goal, step_size=25, max_iter=3000, seed=None) -> dict:
    p = planner_cls(grid_map, start, goal,
                    step_size=step_size, max_iter=max_iter, seed=seed)
    p.plan()
    return p.stats()


def benchmark(
    n_runs: int = 10,
    step_size: float = 25.0,
    max_iter: int = 3000,
    map_seed: int = 7,
    base_seed: int = 0,
) -> Dict[str, list]:
    """
    Run each algorithm `n_runs` times on the same random map.
    Returns dict mapping algorithm name → list of stat dicts.
    """
    gm = GridMap(800, 600, cell_size=20)
    gm.generate_random_map(n_rects=8, seed=map_seed)

    start = (30, 300)
    goal  = (770, 300)

    results = {cls.NAME: [] for cls in PLANNERS}

    for cls in PLANNERS:
        print(f"  Benchmarking {cls.NAME} ({n_runs} runs)…")
        for run_i in range(n_runs):
            s = run_once(cls, gm, start, goal,
                         step_size=step_size,
                         max_iter=max_iter,
                         seed=base_seed + run_i)
            results[cls.NAME].append(s)
        found = sum(1 for s in results[cls.NAME] if s["path_found"])
        avg_t = np.mean([s["time_ms"] for s in results[cls.NAME]])
        avg_l = np.mean([s["path_length"] for s in results[cls.NAME] if s["path_found"]] or [0])
        print(f"    Found: {found}/{n_runs} | "
              f"Avg time: {avg_t:.1f} ms | "
              f"Avg path length: {avg_l:.1f}")

    return results


def plot_benchmark_results(results: Dict[str, list]):
    """
    Box-plots and bar-charts for benchmark results.
    """
    names = list(results.keys())
    colors = ["#378ADD", "#E24B4A", "#1D9E75"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle("Benchmark Results (multiple runs)", fontsize=13, fontweight='bold')

    # 1. Planning time
    ax = axes[0]
    data_t = [[s["time_ms"] for s in results[n]] for n in names]
    bp = ax.boxplot(data_t, labels=names, patch_artist=True, widths=0.4)
    for patch, c in zip(bp['boxes'], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.7)
    ax.set_ylabel("ms")
    ax.set_title("Planning time")
    ax.set_yscale("log")
    ax.spines[['top','right']].set_visible(False)

    # 2. Path length (only successful runs)
    ax = axes[1]
    data_l = [[s["path_length"] for s in results[n] if s["path_found"]]
              for n in names]
    bp2 = ax.boxplot(data_l, labels=names, patch_artist=True, widths=0.4)
    for patch, c in zip(bp2['boxes'], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.7)
    ax.set_ylabel("path units")
    ax.set_title("Path length (successes)")
    ax.spines[['top','right']].set_visible(False)

    # 3. Node count
    ax = axes[2]
    data_n = [[s["nodes"] for s in results[n]] for n in names]
    bp3 = ax.boxplot(data_n, labels=names, patch_artist=True, widths=0.4)
    for patch, c in zip(bp3['boxes'], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.7)
    ax.set_ylabel("nodes")
    ax.set_title("Tree size (nodes)")
    ax.spines[['top','right']].set_visible(False)

    plt.tight_layout()
    plt.savefig("benchmark_results.png", dpi=130, bbox_inches='tight')
    print("Saved: benchmark_results.png")
    plt.show()


def print_complexity_table():
    print("\n" + "═" * 72)
    print("  ALGORITHMIC COMPLEXITY SUMMARY")
    print("═" * 72)
    for name, info in COMPLEXITY.items():
        print(f"\n  {name}")
        print(f"    Time / iteration : {info['time_per_iter']}")
        print(f"    Total time       : {info['total_time']}")
        print(f"    Space            : {info['space']}")
        print(f"    Notes            : {info['notes']}")
    print("\n" + "═" * 72 + "\n")
