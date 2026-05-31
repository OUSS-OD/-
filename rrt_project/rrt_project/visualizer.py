"""
visualizer.py
-------------
Matplotlib-based visualisation for RRT / RRT* / Fast-RRT.

Provides
--------
plot_single(planner, title, ax)  – draw one planner result on an axes.
plot_comparison(planners)        – side-by-side comparison figure.
plot_stats_chart(stats_list)     – bar charts comparing key metrics.
animate_planner(planner, ...)    – step-by-step animation (optional).
"""

import time
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import numpy as np
from typing import List

from rrt import RRT

# ── colour palette ────────────────────────────────────────────────────
C_TREE   = "#378ADD"   # blue  – tree edges
C_PATH   = "#EF9F27"   # amber – final path
C_START  = "#1D9E75"   # teal  – start node
C_GOAL   = "#E24B4A"   # red   – goal  node
C_NODE   = "#B5D4F4"   # light blue – tree nodes (small dots)
C_BG     = "#F8F8F6"   # off-white background
C_OBS    = "#2C2C2A"   # dark  – obstacles
C_GRID   = "#E0E0DC"   # light grid lines


def _draw_planner(ax, planner: RRT, show_nodes: bool = True):
    """
    Render tree edges, optional node dots, final path,
    start and goal markers on `ax`.
    """
    gm = planner.map

    # Background
    ax.set_facecolor(C_BG)

    # Grid map (obstacles + grid lines)
    gm.draw(ax)

    # Tree edges
    for (a, b) in planner.edges:
        ax.plot([a.x, b.x], [a.y, b.y],
                color=C_TREE, linewidth=0.6, alpha=0.7, zorder=2)

    # Node dots (optional – can slow rendering for large trees)
    if show_nodes and len(planner.nodes) <= 2000:
        xs = [n.x for n in planner.nodes]
        ys = [n.y for n in planner.nodes]
        ax.scatter(xs, ys, s=2, color=C_NODE, zorder=3, alpha=0.6)

    # Final path
    if planner.path:
        px = [n.x for n in planner.path]
        py = [n.y for n in planner.path]
        ax.plot(px, py, color=C_PATH, linewidth=2.5, zorder=5,
                solid_capstyle='round', solid_joinstyle='round')

    # Start marker
    ax.plot(planner.start.x, planner.start.y, 'o',
            color=C_START, markersize=10, zorder=6)
    ax.text(planner.start.x + 4, planner.start.y + 14,
            'S', color=C_START, fontsize=9, fontweight='bold', zorder=7)

    # Goal marker
    ax.plot(planner.goal.x, planner.goal.y, 'o',
            color=C_GOAL, markersize=10, zorder=6)
    ax.text(planner.goal.x + 4, planner.goal.y + 14,
            'G', color=C_GOAL, fontsize=9, fontweight='bold', zorder=7)

    # Goal radius circle (dashed)
    circle = plt.Circle(
        (planner.goal.x, planner.goal.y),
        planner.goal_radius,
        color=C_GOAL, fill=False, linestyle='--', linewidth=1, alpha=0.5, zorder=4
    )
    ax.add_patch(circle)

    ax.set_xlim(0, gm.width)
    ax.set_ylim(gm.height, 0)   # y-axis inverted (screen coords)
    ax.set_aspect('equal')
    ax.axis('off')


def _stats_text(planner: RRT) -> str:
    s = planner.stats()
    found = "✓" if s["path_found"] else "✗"
    return (
        f"Path: {found}   "
        f"Nodes: {s['nodes']}   "
        f"Length: {s['path_length']:.0f}   "
        f"Time: {s['time_ms']:.1f} ms"
    )


def plot_single(planner: RRT, title: str = None, ax=None,
                show_nodes: bool = True):
    """
    Draw a single planner result.
    If `ax` is None a new figure is created and shown.
    """
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(9, 7))

    _draw_planner(ax, planner, show_nodes=show_nodes)

    display_title = title or planner.NAME
    ax.set_title(
        f"{display_title}\n{_stats_text(planner)}",
        fontsize=10, pad=8
    )

    # Legend
    handles = [
        mlines.Line2D([], [], color=C_TREE, linewidth=1.5, label='Tree edges'),
        mlines.Line2D([], [], color=C_PATH, linewidth=2.5, label='Path'),
        mlines.Line2D([], [], color=C_START, marker='o', linestyle='None',
                      markersize=8, label='Start'),
        mlines.Line2D([], [], color=C_GOAL, marker='o', linestyle='None',
                      markersize=8, label='Goal'),
        mpatches.Patch(color=C_OBS, label='Obstacle'),
    ]
    ax.legend(handles=handles, loc='lower right', fontsize=7,
              framealpha=0.85, edgecolor='#cccccc')

    if standalone:
        plt.tight_layout()
        plt.show()


def plot_comparison(planners: List[RRT], suptitle: str = "Algorithm Comparison"):
    """
    Side-by-side figure showing all planners.
    """
    n = len(planners)
    fig, axes = plt.subplots(1, n, figsize=(9 * n, 7))
    if n == 1:
        axes = [axes]

    fig.patch.set_facecolor('#ffffff')
    fig.suptitle(suptitle, fontsize=14, fontweight='bold', y=1.01)

    for ax, planner in zip(axes, planners):
        _draw_planner(ax, planner)
        ax.set_title(
            f"{planner.NAME}\n{_stats_text(planner)}",
            fontsize=10, pad=8
        )

    plt.tight_layout()
    plt.savefig("comparison.png", dpi=130, bbox_inches='tight')
    print("Saved: comparison.png")
    plt.show()


def plot_stats_chart(stats_list: List[dict],
                     title: str = "Performance Comparison"):
    """
    Bar charts comparing nodes, path length, and time across algorithms.
    """
    algorithms = [s["algorithm"] for s in stats_list]
    n = len(algorithms)
    x = np.arange(n)
    colors = ["#378ADD", "#E24B4A", "#1D9E75"][:n]

    metrics = [
        ("nodes",       "Nodes in tree",    "Nodes",         False),
        ("path_length", "Path length",       "Units",         False),
        ("time_ms",     "Planning time",     "ms (log scale)",True),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    fig.suptitle(title, fontsize=13, fontweight='bold')

    for ax, (key, label, ylabel, use_log) in zip(axes, metrics):
        vals = [s.get(key, 0) for s in stats_list]
        bars = ax.bar(x, vals, color=colors, edgecolor='white',
                      linewidth=0.8, width=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(algorithms, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(label, fontsize=11, pad=6)
        if use_log and max(vals) > 0:
            ax.set_yscale('log')
        ax.spines[['top', 'right']].set_visible(False)

        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.02,
                f"{val:.1f}" if isinstance(val, float) else str(val),
                ha='center', va='bottom', fontsize=9
            )

    plt.tight_layout()
    plt.savefig("stats_comparison.png", dpi=130, bbox_inches='tight')
    print("Saved: stats_comparison.png")
    plt.show()


def animate_planner(planner_cls, grid_map, start, goal,
                    step_size=25, goal_radius=20,
                    max_iter=3000, interval_ms=20, seed=42):
    """
    Step-by-step animation of a planner building its tree.
    Runs the planner one iteration at a time and redraws.

    Note: This re-instantiates the planner internally for animation.
    """
    import matplotlib.animation as animation

    # Build the planner but collect snapshots
    planner = planner_cls(
        grid_map, start, goal,
        step_size=step_size,
        goal_radius=goal_radius,
        max_iter=max_iter,
        seed=seed
    )

    # Run to collect all edges / path
    planner.plan()
    all_edges = list(planner.edges)
    final_path = list(planner.path)

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.set_facecolor(C_BG)
    grid_map.draw(ax)
    ax.set_xlim(0, grid_map.width)
    ax.set_ylim(grid_map.height, 0)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(f"{planner.NAME} – Animation")

    edge_lines = []
    path_line, = ax.plot([], [], color=C_PATH, linewidth=2.5, zorder=5)
    ax.plot(start[0], start[1], 'o', color=C_START, markersize=10, zorder=6)
    ax.plot(goal[0],  goal[1],  'o', color=C_GOAL,  markersize=10, zorder=6)
    circle = plt.Circle(goal, goal_radius, color=C_GOAL,
                        fill=False, linestyle='--', linewidth=1, alpha=0.5)
    ax.add_patch(circle)

    batch = max(1, len(all_edges) // 300)  # show N edges per frame

    def _init():
        return []

    def _update(frame):
        start_idx = frame * batch
        end_idx = min(start_idx + batch, len(all_edges))
        for a, b in all_edges[start_idx:end_idx]:
            line, = ax.plot([a.x, b.x], [a.y, b.y],
                            color=C_TREE, linewidth=0.6, alpha=0.7, zorder=2)
            edge_lines.append(line)

        if end_idx >= len(all_edges) and final_path:
            px = [n.x for n in final_path]
            py = [n.y for n in final_path]
            path_line.set_data(px, py)

        return edge_lines + [path_line]

    frames = (len(all_edges) + batch - 1) // batch + 10
    ani = animation.FuncAnimation(
        fig, _update, frames=frames,
        init_func=_init, interval=interval_ms,
        blit=True, repeat=False
    )

    plt.tight_layout()
    plt.show()
    return ani
