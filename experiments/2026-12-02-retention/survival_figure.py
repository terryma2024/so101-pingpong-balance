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


def draw_paths(directory):
    meta = json.loads((directory / "trajectories.json").read_text())
    cases = meta["cases"]
    titles = {
        "warp-loss": "Warp, earliest PPO loss",
        "slippery-loss": "Low friction, earliest PPO loss",
        "combined-loss": "Combined, earliest PPO loss",
        "rescue": "PPO retains, fixed hold loses",
        "hold-wins": "Fixed hold retains, PPO loses",
    }
    rim = np.array(meta["rim_xy_mm"])
    fig, axes = plt.subplots(
        2, 3, figsize=(10, 7.2), constrained_layout=True, sharex=True, sharey=True
    )
    with np.load(directory / "trajectories.npz") as trajectories:
        for ax, (key, cid) in zip(axes.flat, cases.items()):
            ax.fill(*rim.T, facecolor="#f4f5f1", edgecolor="#586069", lw=0.9)
            ax.add_patch(
                plt.Circle(
                    (0, 0),
                    meta["stop_radius_mm"],
                    fill=False,
                    ls=":",
                    edgecolor="#a9aaa4",
                    lw=1,
                )
            )
            start = meta["releases"][cid]
            for policy, color, style in (
                ("fixed", "#626875", "--"),
                ("rule", "#09706b", "-."),
                ("ppo-s1", "#b94619", "-"),
            ):
                row = meta["outcomes"][cid][policy]
                t = trajectories[f"{key}_{policy}"]
                xy = np.vstack(
                    (
                        start,
                        t[t[:, 0] <= row["time_s"], 1:3],
                        row["last_supported_xy_mm"],
                    )
                )
                ax.plot(*xy.T, color=color, ls=style, lw=1.55)
                ax.plot(
                    *xy[-1], marker="o" if row["censored"] else "x", color=color, ms=5
                )
            ax.plot(*start, marker="+", color="black", ms=6)
            ax.set(
                xlim=(-120, 120), ylim=(-120, 120), aspect="equal", title=titles[key]
            )
            ax.set_xlabel("Right (mm)")
            ax.set_ylabel("Tip (mm)")
    for ax in list(axes.flat)[len(cases) :]:
        ax.axis("off")
    legend = axes.flat[-1]
    legend.text(
        0.05,
        0.8,
        "Initial position  +\nRetained to 300 s  ○\nLast support before loss  ×\nDotted circle  40 mm command stop",
        va="top",
        transform=legend.transAxes,
        linespacing=1.6,
    )
    for y, word, color in (
        (0.26, "Fixed hold", "#626875"),
        (0.18, "Speed brake", "#09706b"),
        (0.10, "Frozen PPO", "#b94619"),
    ):
        legend.text(0.05, y, word, color=color, transform=legend.transAxes)
    fig.savefig(directory / "ball-paths.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    draw(args.source, args.output)
    if (args.output.parent / "trajectories.npz").is_file():
        draw_paths(args.output.parent)
