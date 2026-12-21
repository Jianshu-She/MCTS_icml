"""Plot the six mismatch checkpoint pairs from mismatch_counts.json.
python3 plot_mismatch.py [counts.json] [out.png]   (defaults: next to this script)
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "mismatch_counts.json")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "mismatch_checkpoints.png")
panels = [
    (p["title"], {s["label"]: (s["n"], {"stored": s["stored"], "strict_revote": s["strict"]}) for s in p["sets"]})
    for p in json.load(open(SRC))["panels"]
]
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"
fig, axes = plt.subplots(2, 3, figsize=(16, 9.2), sharey=True)
for ax, (title, sets) in zip(axes.flat, panels):
    labs = list(sets)
    bw = 0.34
    for i, lab in enumerate(labs):
        n, g = sets[lab]
        for j, (col, idx) in enumerate(((BLUE, 0), (ORANGE, 1))):
            (a, b) = g["stored"][0][idx], g["stored"][1][idx]
            d = 100 * (b - a) / n
            x = i + (j - 0.5) * bw
            ax.bar(x, d, bw * 0.92, color=col, zorder=2)
            sa, sb = g["strict_revote"][0][idx], g["strict_revote"][1][idx]
            ds = 100 * (sb - sa) / n
            ax.plot(x, ds, "o", ms=8, mfc="white", mec=INK, mew=1.5, zorder=3)
            y = max(d, ds) if d >= 0 else min(d, ds)
            ax.annotate(
                f"{b - a:+d}",
                (x, y),
                xytext=(0, 7 if d >= 0 else -15),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color=INK,
            )
    ax.axhline(0, color=INK2, lw=1, zorder=1)
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.set_xticks(range(len(labs)))
    ax.set_xticklabels(labs, fontsize=9, color=INK)
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2)
axes[0, 0].set_ylim(-5, 3)
for ax in axes[:, 0]:
    ax.set_ylabel("change in accuracy, later − earlier (pp)", color=INK)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

fig.legend(
    [Patch(color=BLUE), Patch(color=ORANGE), Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=8)],
    [
        "greedy (flat deployment), stored grader",
        "Tree30 majority vote (tree deployment), stored grader",
        "strict grader",
    ],
    loc="upper center",
    bbox_to_anchor=(0.5, 0.955),
    ncol=3,
    frameon=False,
    fontsize=10,
)
fig.suptitle(
    "Mismatch checkpoints: greedy drops while tree-vote does not   (bar labels = change in # questions)",
    y=0.99,
    fontsize=13,
    color=INK,
)
fig.text(
    0.01,
    0.005,
    "Row 1: Qwen2.5-Math-1.5B-Instruct, trained on minimal_1600 (train_30k mix). Row 2: Qwen2.5-7B-Instruct + Math system prompt, trained on MATH train 1600; evaluated only on MATH test splits.\n"
    '"vs chain" = tree-trained minus chain-trained at the same update; otherwise later minus earlier checkpoint of the same run. #4 and #5 do not replicate on the 1,704-question set; #6 replicates in direction (p = 0.16 / 0.08 alone).',
    fontsize=9,
    color=INK2,
)
fig.tight_layout(rect=(0, 0.045, 1, 0.92))
fig.savefig(OUT, dpi=150)
print(OUT)
