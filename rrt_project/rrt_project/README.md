# RRT Algorithm Comparison Suite

Implementation of RRT, RRT*, and Fast-RRT path-planning algorithms
with visualisation and benchmarking tools.

## Files

```
rrt_project/
├── grid_map.py       ← 2-D obstacle grid data structure
├── rrt.py            ← Classic RRT
├── rrt_star.py       ← RRT* (asymptotically optimal)
├── fast_rrt.py       ← Fast-RRT (Fast-Sampling + Random-Steering
│                          + Path-Fusion + Path-Fine-Tuning)
├── visualizer.py     ← Matplotlib plots & animation
├── benchmark.py      ← Multi-run statistics & complexity table
├── main.py           ← Interactive menu entry point
└── requirements.txt
```

## Quick Start

```bash

pip install -r requirements.txt

# 2. Run
python main.py
```

## Menu Options

| # | Description |
|---|-------------|
| 1 | Run all 3 algorithms on a random map → side-by-side figure + stats bar charts |
| 2 | Same on a maze map (narrow passages) |
| 3 | Benchmark: 10 runs each → box-plots for time / path length / nodes |
| 4-6 | Step-by-step animations (RRT / RRT* / Fast-RRT) |
| 7 | Print algorithmic complexity table |

## Data Structure: GridMap

```
GridMap(width, height, cell_size)
  .grid  : np.ndarray (rows × cols), 0=free / 1=obstacle
  .is_point_free(x, y)        → bool
  .is_edge_free(x1,y1,x2,y2) → bool  (ray-march collision check)
  .generate_random_map()
  .generate_maze_map()
```

## Algorithm Summaries

### RRT
- Uniform random sampling in free space
- Nearest-neighbour + steer + collision check
- Stops at first feasible path
- **Time**: O(n²) | **Space**: O(n)

### RRT*
- Same as RRT plus:
  1. **ChooseParent** – pick lowest-cost parent from neighbours
  2. **Rewire** – update neighbours if cheaper path found through new node
- Continues after first path to keep optimising
- **Time**: O(n² + n·k) → O(n log n) expected | **Space**: O(n)

### Fast-RRT  (Wu et al. 2021)
**Module 1 – Improved RRT**
- *Fast-Sampling*: samples only in unexplored cells (set of visited cells),
  avoiding redundant expansions and reducing variance.
- *Random-Steering*: when primary expansion collides, tries a random angle θ
  to escape narrow passages.

**Module 2 – Fast-Optimal**
- *Path Fusion*: finds intersection points between current best and new path,
  stitches together cheaper sub-segments.
- *Path Fine-Tuning*: shortcut pass — directly connects non-adjacent waypoints
  if the line is obstacle-free, reducing turns.

**Time**: O(n²) per iter + O(P²·M) fusion | **Space**: O(n + P·M)
Empirically ~20× faster than RRT* to reach near-optimal.

## Complexity Comparison Table

| Algorithm | Time per iter | Total time    | Space    |
|-----------|---------------|---------------|----------|
| RRT       | O(n)          | O(n²)         | O(n)     |
| RRT*      | O(n + k)      | O(n log n)*   | O(n)     |
| Fast-RRT  | O(n)          | O(n²)+small   | O(n+P·M) |

*k = neighbours in rewire ball = O(log n) expected
 P = path length (small),  M = number of goal hits (small)

## Output Files

After running options 1-3, these PNG files are saved in the project folder:
- `comparison.png`        – side-by-side tree visualisation
- `stats_comparison.png`  – bar charts (nodes / length / time)
- `benchmark_results.png` – box-plots from multi-run benchmark

## Matplotlib Backend

If the default `TkAgg` backend fails, edit the top of `main.py`:
```python
matplotlib.use("TkAgg")   # try: "Qt5Agg", "MacOSX", "Agg"
```
Using `"Agg"` disables interactive windows but still saves PNG files.
