"""
main.py
-------
Entry point for the RRT / RRT* / Fast-RRT project.

Usage
-----
    python main.py

A text menu lets you choose:
  1. Run all three algorithms on a random map (side-by-side plot)
  2. Run on a maze map
  3. Run benchmark (multi-run statistics + box-plots)
  4. Animate RRT
  5. Animate RRT*
  6. Animate Fast-RRT
  7. Print complexity table
  0. Exit
"""

import sys
import matplotlib
matplotlib.use("TkAgg")          # change to "Qt5Agg" or "Agg" if TkAgg fails

from grid_map  import GridMap
from rrt       import RRT
from rrt_star  import RRTStar
from fast_rrt  import FastRRT
from visualizer import (
    plot_single,
    plot_comparison,
    plot_stats_chart,
    animate_planner,
)
from benchmark import benchmark, plot_benchmark_results, print_complexity_table


# ── shared configuration ──────────────────────────────────────────────
START       = (30, 300)
GOAL        = (770, 300)
STEP_SIZE   = 25.0
MAX_ITER    = 3000
GOAL_RADIUS = 20.0
SEED        = 42


def _make_map(kind: str = "random", seed: int = 7) -> GridMap:
    gm = GridMap(800, 600, cell_size=20)
    if kind == "random":
        gm.generate_random_map(n_rects=8, seed=seed)
    elif kind == "maze":
        gm.generate_maze_map()
    return gm


def run_all(map_kind: str = "random"):
    print(f"\n  Building map ({map_kind}) …")
    gm = _make_map(map_kind)

    planners = []
    for cls in (RRT, RRTStar, FastRRT):
        print(f"  Running {cls.NAME} …")
        p = cls(
            gm, START, GOAL,
            step_size=STEP_SIZE,
            goal_radius=GOAL_RADIUS,
            max_iter=MAX_ITER,
            seed=SEED,
        )
        found = p.plan()
        s = p.stats()
        print(
            f"    {'✓' if found else '✗'}  "
            f"nodes={s['nodes']:4d}  "
            f"length={s['path_length']:6.1f}  "
            f"time={s['time_ms']:7.1f} ms"
        )
        planners.append(p)

    plot_comparison(planners, suptitle=f"RRT vs RRT* vs Fast-RRT  [{map_kind} map]")
    plot_stats_chart([p.stats() for p in planners],
                     title=f"Performance Metrics – {map_kind} map")


def run_benchmark():
    print("\n  Starting benchmark (10 runs per algorithm) …")
    results = benchmark(n_runs=10, step_size=STEP_SIZE,
                        max_iter=MAX_ITER, map_seed=7)
    print_complexity_table()
    plot_benchmark_results(results)


def run_animation(alg: str):
    gm = _make_map("random")
    cls_map = {"rrt": RRT, "rrtstar": RRTStar, "fastrrt": FastRRT}
    cls = cls_map.get(alg, RRT)
    print(f"\n  Animating {cls.NAME} …  (close window to continue)")
    animate_planner(cls, gm, START, GOAL,
                    step_size=STEP_SIZE,
                    goal_radius=GOAL_RADIUS,
                    max_iter=MAX_ITER,
                    seed=SEED)


MENU = """
╔══════════════════════════════════════════════╗
║        RRT Algorithm Comparison Suite        ║
╠══════════════════════════════════════════════╣
║  1. Run all  –  random map                   ║
║  2. Run all  –  maze map                     ║
║  3. Benchmark (10 runs, statistics)          ║
║  4. Animate RRT                              ║
║  5. Animate RRT*                             ║
║  6. Animate Fast-RRT                         ║
║  7. Print complexity table                   ║
║  0. Exit                                     ║
╚══════════════════════════════════════════════╝
"""

def main():
    while True:
        print(MENU)
        choice = input("  Choose option: ").strip()

        if   choice == "1":  run_all("random")
        elif choice == "2":  run_all("maze")
        elif choice == "3":  run_benchmark()
        elif choice == "4":  run_animation("rrt")
        elif choice == "5":  run_animation("rrtstar")
        elif choice == "6":  run_animation("fastrrt")
        elif choice == "7":  print_complexity_table()
        elif choice == "0":
            print("  Goodbye!")
            sys.exit(0)
        else:
            print("  Invalid choice, try again.")


if __name__ == "__main__":
    main()
