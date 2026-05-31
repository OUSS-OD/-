"""
complexity_chart.py
-------------------
Generates Figure 1: theoretical time and space complexity curves for
RRT, RRT*, and Fast-RRT.

Run:
    python complexity_chart.py

Output:
    complexity_chart.png
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    # Iteration counts for the x-axis
    n = np.linspace(100, 3000, 200)

    # Scaled curves for readable visualization, not measured runtime.
    # They represent the theoretical growth rates shown in the report.
    rrt_time = (n ** 2) / 1_000_000              # O(n^2)
    rrtstar_time = (n * np.log(n)) / 1_800       # O(n log n)
    fastrrt_time = n / 1_300                     # effective O(n)

    rrt_space = n                                # O(n)
    rrtstar_space = n                            # O(n)
    fastrrt_space = n * 1.05                     # O(n + P*M), close to O(n)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Theoretical Complexity of Algorithms", fontsize=13, fontweight="bold")

    # Time complexity
    ax = axes[0]
    ax.plot(n, rrt_time, label="RRT — O(n²)", linewidth=2)
    ax.plot(n, rrtstar_time, label="RRT* — O(n log n)", linewidth=2, linestyle="--")
    ax.plot(n, fastrrt_time, label="Fast-RRT — O(n)", linewidth=2)
    ax.set_title("Time Complexity")
    ax.set_xlabel("Number of iterations n")
    ax.set_ylabel("Relative operations")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Space complexity
    ax = axes[1]
    ax.plot(n, rrt_space, label="RRT — O(n)", linewidth=2)
    ax.plot(n, rrtstar_space, label="RRT* — O(n)", linewidth=2, linestyle="--")
    ax.plot(n, fastrrt_space, label="Fast-RRT — O(n+P·M)", linewidth=2, linestyle=":")
    ax.set_title("Space Complexity")
    ax.set_xlabel("Number of iterations n")
    ax.set_ylabel("Memory units")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig("complexity_chart.png", dpi=130, bbox_inches="tight")
    print("Saved: complexity_chart.png")


if __name__ == "__main__":
    main()
