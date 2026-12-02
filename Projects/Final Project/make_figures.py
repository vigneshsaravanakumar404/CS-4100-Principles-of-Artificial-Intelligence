"""Draws the figures for the final report from the saved results.

Reads data/ga_log.json, ablation_results.txt, and puzzle_results.txt, and writes PDFs to
figures/. Run it after the other scripts. Needs matplotlib.
"""
import json
import os
import re

import matplotlib
matplotlib.use("Agg")  # draw to files only, no window
import matplotlib.pyplot as plt

from engine import WEIGHTS

BLUE, ORANGE, AQUA, GRAY, TEXT = "#257de0", "#f47230", "#00b894", "#8c8c8c", "#191919"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT,
    "xtick.color": "#666666", "ytick.color": "#666666", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6, "legend.frameon": False,
})


def ga_fitness():
    """Best and mean training fitness and best held-out fitness for each generation."""
    with open("data/ga_log.json") as f:
        log = json.load(f)
    gens = [g["generation"] for g in log["generations"]]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(gens, [100 * g["best_train"] for g in log["generations"]], color=BLUE, lw=2,
            marker="o", ms=4, label="Best candidate, training positions")
    ax.plot(gens, [100 * g["mean_train"] for g in log["generations"]], color=AQUA, lw=2,
            marker="o", ms=4, label="Population mean, training positions")
    ax.plot(gens, [100 * g["best_test"] for g in log["generations"]], color=ORANGE, lw=2,
            marker="o", ms=4, label="Best candidate, held-out positions")
    ax.axhline(100 * log["hand_picked_test"], color=GRAY, lw=1.5, ls="--",
               label="Hand-picked weights, held-out positions")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Matches Carlsen's move (%)")
    ax.set_xticks(range(0, len(gens), 2))
    ax.legend(fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.2))
    fig.set_size_inches(6, 3.9)
    fig.tight_layout()
    fig.savefig("figures/ga_fitness.pdf")


def ga_weights():
    """Each evolved weight as a multiple of its hand-picked value."""
    with open("data/ga_log.json") as f:
        log = json.load(f)
    best = log.get("final_weights", log["generations"][-1]["best_weights"])
    names = list(WEIGHTS)
    ratios = [best[n] / WEIGHTS[n] for n in names]
    labels = [n.replace("_", " ").capitalize() for n in names]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh(labels[::-1], ratios[::-1], color=BLUE, height=0.6)
    ax.axvline(1, color=GRAY, lw=1.5, ls="--")
    ax.axvline(0, color="#bbbbbb", lw=0.8)
    for y, r in enumerate(ratios[::-1]):
        ax.text(r + (0.05 if r >= 1 or r < 0 else 0.25) * (1 if r >= 0 else -1), y, f"{r:.2f}", va="center",
                ha="left" if r >= 0 else "right", fontsize=8, color=TEXT)
    ax.set_xlabel("Evolved value / hand-picked value (1 = unchanged, below 0 = sign flipped)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig("figures/ga_weights.pdf")


def ablation_nodes():
    """Positions searched to depth 4 by each version, from ablation_results.txt."""
    rows = []
    with open("ablation_results.txt") as f:
        for line in f:
            m = re.match(r"\s+(.+?)\s{2,}([\d,]+) positions", line)
            if m:
                rows.append((m.group(1), int(m.group(2).replace(",", ""))))
    fig, ax = plt.subplots(figsize=(6, 3))
    names, nodes = zip(*rows[::-1])
    ax.barh(names, nodes, color=[ORANGE if n == "Full engine" else BLUE for n in names], height=0.6)
    ax.set_xscale("log")
    for y, n in enumerate(nodes):
        ax.text(n * 1.08, y, f"{n:,}", va="center", fontsize=8, color=TEXT)
    ax.set_xlim(right=max(nodes) * 4)
    ax.set_xlabel("Positions searched to reach depth 4 on 4 test positions (log scale)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig("figures/ablation_nodes.pdf")


def puzzles_by_kind():
    """Share of puzzles solved by kind of solution move, for each version at 1 second."""
    with open("puzzle_results.txt") as f:
        text = f.read()
    totals = {k: int(n) for n, k in re.findall(r"(\d+) (capture|check|quiet)", text.splitlines()[0])}
    versions = []
    for line in text.splitlines()[1:]:
        m = re.match(r"(.+?): solved .* at 1\.0 s .*\[(.*)\]", line)
        if m:
            counts = dict((k, int(a)) for k, a, _ in re.findall(r"(\w+) (\d+)/(\d+)", m.group(2)))
            versions.append((m.group(1), counts))
    kinds = ["capture", "check", "quiet"]
    labels = ["Capture", "Quiet check", "Quiet move"]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    width = 0.8 / len(versions)
    for i, ((name, counts), color) in enumerate(zip(versions, (BLUE, ORANGE, AQUA))):
        xs = [k + (i - (len(versions) - 1) / 2) * width for k in range(len(kinds))]
        ys = [100 * counts[k] / totals[k] for k in kinds]
        ax.bar(xs, ys, width=width - 0.03, color=color, label=name)
        for x, y in zip(xs, ys):
            ax.text(x, y + 1, f"{y:.0f}", ha="center", fontsize=7, color=TEXT)
    ax.set_xticks(range(len(kinds)), [f"{l} ({totals[k]})" for l, k in zip(labels, kinds)])
    ax.set_ylabel("Puzzles solved at 1 s (%)")
    ax.set_ylim(0, 70)
    ax.legend(fontsize=8, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.12))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig("figures/puzzles_by_kind.pdf")


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    for draw in (ga_fitness, ga_weights, ablation_nodes, puzzles_by_kind):
        try:
            draw()
            print("drew", draw.__name__)
        except (FileNotFoundError, ValueError, KeyError, IndexError, ZeroDivisionError) as error:
            print(f"skipped {draw.__name__}: {error}")  # its results are not ready yet
