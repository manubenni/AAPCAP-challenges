"""Plot Google Benchmark results for Challenge 2.

Usage: python3 plot_challenge2.py results/benchmark.json results/

Plots time per element (ns / n). For an O(n) algorithm this curve is flat;
for O(n log n) it grows linearly on a log-scaled x axis.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load(path):
    data = json.loads(Path(path).read_text())
    to_ns = {"ns": 1.0, "us": 1e3, "ms": 1e6, "s": 1e9}
    series = defaultdict(list)
    for b in data["benchmarks"]:
        if b.get("aggregate_name") != "mean" or b.get("run_type") != "aggregate":
            continue
        name, n = b["run_name"].rsplit("/", 1)
        n = int(n)
        t = b["real_time"] * to_ns[b["time_unit"]]
        series[name].append((n, t / n))
    return {k: sorted(v) for k, v in series.items()}


def style(ax, title, subtitle):
    ax.set_xscale("log", base=2)
    ax.set_xlabel("input size n", color=INK2)
    ax.set_ylabel("time per element (ns)", color=INK2)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2)
    ax.set_title(title, loc="left", color=INK, fontsize=13, fontweight="bold", pad=22)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK2, fontsize=9.5)


def draw(ax, series, names, labels):
    for color, name, label in zip(SERIES, names, labels):
        pts = series[name]
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=1.5, label=label)
        ax.annotate(label, (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")


def main():
    series = load(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=150)
    draw(ax, series,
         ["Select/random/k=median", "Baseline/std::nth_element", "Baseline/std::sort"],
         ["median of medians", "std::nth_element", "std::sort"])
    style(ax, "Median of medians vs. standard library",
          "Random input, k = median. Flat line = linear time.")
    ax.set_xlim(right=ax.get_xlim()[1] * 4)  # room for end labels
    fig.tight_layout()
    fig.savefig(out / "select_vs_baselines.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=150)
    draw(ax, series,
         ["Select/random/k=median", "Select/few-distinct/k=median",
          "Select/sorted/k=median", "Select/reverse/k=median",
          "Select/all-equal/k=median"],
         ["random", "10 distinct values", "sorted", "reverse sorted", "all equal"])
    style(ax, "Median of medians across input distributions",
          "k = median. Every distribution stays at or below the random case.")
    ax.set_xlim(right=ax.get_xlim()[1] * 4)
    fig.tight_layout()
    fig.savefig(out / "select_by_input.png")


if __name__ == "__main__":
    main()
