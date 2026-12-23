"""Plot TreeRL seed 45 split-token log probabilities from the saved traces.

From the repository root, run
    methods/treerl/.venv/bin/python methods/treerl/analysis/plot_branch_token_logprob_quantiles.py

Requires calibration/rank-{0,1}.jsonl and wandb-traces/verified.json under
outputs/treerl/seed45_tree. Writes three CSVs, a PNG and a PDF under
outputs/treerl/visuals. If the earlier per-update CSV is present, check
the new statistics against it before writing any files.
"""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("outputs/treerl")
RUN = ROOT / "seed45_tree"
BASE = ROOT / "visuals" / "treerl-branch-token-logprob"
PREFIX = BASE.with_name(BASE.name + "-quantiles")
PCTS = [1, 5, 10, 25, 50, 75, 90, 95, 99]
GROUPS = ["both", "least_likely", "second_least_likely"]


def load_forks():
    receipt = json.loads((RUN / "wandb-traces/verified.json").read_text())["files"]
    steps = defaultdict(list)
    prompts = set()
    for rank in (0, 1):
        name = f"calibration/rank-{rank}.jsonl"
        path = RUN / name
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == receipt[name]["sha256"]
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                i = row["policy_step"] + 1
                assert (i, row["prompt_id"]) not in prompts and len(row["trees"]) == 6
                prompts.add((i, row["prompt_id"]))
                for tree in row["trees"]:
                    lp = tree["root_logprobs"]
                    mask = tree["root_mask"]
                    positions = Counter(child["split"] for child in tree["nodes"][1:])
                    assert sorted(positions.values()) == [2, 2]
                    forks = sorted(positions, key=lp.__getitem__)
                    eligible = (k for k in range(len(lp)) if not mask[k])
                    assert set(forks) == set(sorted(eligible, key=lp.__getitem__)[:2])
                    steps[i].append([lp[k] for k in forks])
    assert sorted(steps) == list(range(1, 101))
    assert len(prompts) == 1600
    data = np.array([steps[i] for i in sorted(steps)])
    assert data.shape == (100, 96, 2) and np.isfinite(data).all()
    reference = BASE.with_suffix(".csv")
    if not reference.exists():
        return data
    with reference.open() as f:
        old = list(csv.DictReader(f))
    assert len(old) == 100
    for i, row in enumerate(old):
        assert int(row["optimizer_update"]) == i + 1
        for k, v in [
            ("mean_logp_nats", data[i].mean()),
            ("median_logp_nats", np.median(data[i])),
            ("least_likely_mean_logp_nats", data[i, :, 0].mean()),
            ("second_least_likely_mean_logp_nats", data[i, :, 1].mean()),
            ("window_mean_logp_nats", data[i // 10 * 10 : i // 10 * 10 + 10].mean()),
        ]:
            assert abs(float(row[k]) - v) < 1e-10, (i, k, row[k], v)
    return data


def stats(values, first, last, group):
    v = values.ravel()
    q = np.percentile(v, PCTS, method="linear")
    return {
        "first_update": first,
        "last_update": last,
        "fork_group": group,
        "positions": len(v),
        "mean_nats": v.mean(),
        **{f"p{p:02}_nats": x for p, x in zip(PCTS, q, strict=True)},
    }


def stats_table(data, size):
    rows = []
    for start in range(0, 100, size):
        a = data[start : start + size]
        for label, block in zip(GROUPS, (a, a[:, :, 0], a[:, :, 1]), strict=True):
            rows.append(stats(block, start + 1, start + size, label))
    return rows


def figure(rows, data):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.unicode_minus": True,
            "font.size": 11,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.axisbelow": True,
        }
    )
    ink, text, grid = "#142f46", "#435e75", "#dbe5eb"
    blue, green, orange, slate = "#124fb6", "#00796e", "#b75509", "#536c83"
    fig = plt.figure(figsize=(13.6, 10.1), facecolor="white")
    label = fig.text
    label(0.064, 0.953, "TreeRL 1.5B     /     TRAINING     /     SEED 45", fontsize=11.5, color=green, weight="bold")
    label(0.948, 0.953, "19,200 fork positions   ·   9,600 roots", ha="right", color=text, fontsize=11.5)
    label(0.064, 0.895, "Token log probability at TreeRL fork positions", color=ink, fontsize=24, weight="bold")
    label(
        0.064,
        0.853,
        "Each point pools both fork positions from 960 roots over ten optimizer updates.",
        color=text,
        fontsize=13,
    )
    ax = fig.add_axes([0.105, 0.447, 0.702, 0.37])

    def style(a):
        a.tick_params(axis="both", which="both", length=0, pad=8, colors=text, labelsize=10.5)
        a.grid(axis="y", color=grid, linewidth=0.86)

    style(ax)
    x = np.arange(10)
    ax.set(xlim=(-0.26, 9.26), ylim=(-14.4, -1.55))
    ax.set_xticks(x, [f"{r['first_update']}–{r['last_update']}" for r in rows])
    ax.set_yticks(range(-14, -1, 2))
    ax.set_ylabel("Log probability (nats)", color=text, labelpad=10, fontsize=12)
    ax.set_xlabel("Optimizer updates", color=text, labelpad=10, fontsize=12)

    def series(k):
        return np.array([r[k + "_nats"] for r in rows])

    ax.fill_between(x, series("p25"), series("p75"), color="#eaf6f4", zorder=0)
    for key, name, color, marker, lw, dy in [
        ("p90", "P90", slate, None, 1.35, 0.18),
        ("p10", "P10", slate, None, 1.35, -0.20),
        ("p75", "P75", green, "s", 1.85, -0.16),
        ("p25", "P25", green, "s", 1.85, 0.05),
        ("mean", "Mean", ink, None, 1.95, 0),
        ("p50", "Median", blue, "o", 3, 0),
    ]:
        y = series(key)
        ax.plot(
            x,
            y,
            color=color,
            lw=lw,
            marker=marker,
            markersize=8.5 if key == "p50" else 5.8,
            linestyle=(0, (4, 3)) if key == "mean" else "-",
            markeredgecolor="white",
            markeredgewidth=1.2,
            solid_capstyle="round",
            zorder=4,
        )
        y1 = y[-1] + dy
        ax.plot([9.04, 9.31], [y[-1], y1], color=color, lw=0.9, clip_on=False)
        ax.text(9.39, y1, name, fontsize=11, color=color, weight="bold", va="center", clip_on=False)
        ax.text(
            11.08,
            y1,
            f"{y[-1]:.2f}".replace("-", "−"),
            fontsize=11,
            color=color,
            ha="right",
            va="center",
            weight="bold" if key == "p50" else "normal",
            clip_on=False,
        )
    for i in [0, 2, 5, 8]:
        y = series("p50")[i]
        ax.annotate(
            f"{y:.2f}".replace("-", "−"),
            (i, y),
            (0, -18 if i != 0 else 10),
            textcoords="offset points",
            ha="center",
            color=blue,
            weight="bold",
            fontsize=11,
        )
    fig.add_artist(plt.Line2D([0.064, 0.948], [0.351, 0.351], color=grid, lw=1, transform=fig.transFigure))
    label(0.064, 0.307, "Distribution at the start and end of training", color=ink, fontsize=16, weight="bold")
    h = fig.add_axes([0.105, 0.115, 0.833, 0.156])
    style(h)
    bins = np.arange(-15, 1, 1)
    for values, name, color, offset in [
        (data[:10], "Updates 1–10", orange, -0.19),
        (data[-10:], "Updates 91–100", blue, 0.19),
    ]:
        counts, edges = np.histogram(values.ravel(), bins=bins)
        assert sum(counts) == values.size
        h.bar(edges[:-1] + 0.5 + offset, counts / values.size, width=0.36, color=color, label=name, zorder=3)
    h.set_xlim(-15, 0)
    h.set_ylim(0, 0.40)
    h.set_yticks(np.arange(0, 0.41, 0.1))
    h.set_xticks(np.arange(-15, 1))
    h.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    h.set_xlabel("Log probability (nats)", color=text, labelpad=8, fontsize=11.5)
    h.set_ylabel("Share of forks", color=text, labelpad=10, fontsize=11.5)
    h.legend(
        ncol=2,
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1.016, 1.122),
        handlelength=1.15,
        handletextpad=0.5,
        columnspacing=1.3,
        fontsize=11,
        labelcolor=ink,
        borderpad=0,
    )
    label(0.064, 0.017, "Each bar spans a one-nat bin. Prompts vary across updates.", color=text, fontsize=10.5)
    for ext in ["png", "pdf"]:
        fig.savefig(PREFIX.with_suffix("." + ext), dpi=180)
    plt.close(fig)


def main():
    data = load_forks()
    PREFIX.parent.mkdir(parents=True, exist_ok=True)
    for size, suffix in [(1, "-by-update"), (100, "-overall"), (10, "")]:
        table = stats_table(data, size)
        with PREFIX.with_name(PREFIX.name + suffix + ".csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        if size == 10:
            figure([r for r in table if r["fork_group"] == "both"], data)


if __name__ == "__main__":
    main()
