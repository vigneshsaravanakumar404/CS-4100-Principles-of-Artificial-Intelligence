"""Draws the figure for the final report (genetic algorithm fitness over generations) from
data/ga_log.json and writes it to figures/ga_fitness.pdf. Run it after ga.py. Needs matplotlib.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")  # draw to files only, no window
import matplotlib.pyplot as plt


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


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    ga_fitness()
    print("drew figures/ga_fitness.pdf")
