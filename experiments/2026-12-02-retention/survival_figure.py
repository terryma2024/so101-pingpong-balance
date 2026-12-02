"""Draw empirical survival curves from complete paired 300-second rollouts."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def draw(source, output):
    with gzip.open(source, "rt") if source.suffix == ".gz" else source.open() as stream:
        rows = [json.loads(line) for line in stream]
    fig, axes = plt.subplots(
        1, 3, figsize=(11, 3.7), constrained_layout=True, sharey=True
    )
    palette = {"fixed": "#626875", "rule": "#09706b", "ppo-s1": "#b94619"}
    titles = [
        ("All releases", None),
        ("Low friction, moving", "slippery"),
        ("Combined difficulties, moving", "combined"),
    ]
    for ax, (title, group) in zip(axes, titles, strict=True):
        for policy, color in palette.items():
            g = [
                r
                for r in rows
                if r["policy"] == policy
                and (group is None or r["moving"] and r["group"] == group)
            ]
            expected = 2000 if group is None else 200
            if len(g) != expected or len({r["id"] for r in g}) != expected:
                raise ValueError("incomplete evaluation")
            times, counts = np.unique(
                [r["time_s"] for r in g if not r["censored"]], return_counts=True
            )
            y = np.r_[1.0, 1.0 - np.cumsum(counts) / len(g)]
            ax.step(
                np.r_[0, times, 300],
                np.r_[y, y[-1]],
                where="post",
                color=color,
                label={
                    "fixed": "Fixed hold",
                    "rule": "Speed brake",
                    "ppo-s1": "Frozen PPO",
                }[policy],
                lw=1.9,
            )
        ax.set_xscale("symlog", linthresh=1)
        ticks = [0, 1, 3, 10, 30, 60, 300]
        ax.set_xticks(ticks, ticks)
        ax.set(
            xlim=(0, 300), ylim=(0, 1.03), xlabel="Time since release (s)", title=title
        )
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Fraction retained")
    axes[-1].legend(loc="lower right", frameon=False)
    fig.savefig(output, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    draw(args.source, args.output)
