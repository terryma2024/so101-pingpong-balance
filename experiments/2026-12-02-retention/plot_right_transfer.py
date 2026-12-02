"""Compare observed ball paths with the single surface passing all nine timing checks."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from right_side_paths import EARLY, GRADE
from rolling_video import LIFTED, PRIOR, RIGHT


def main(out):
    fit = json.loads((out / "three-fit.json").read_bytes())
    i = fit["accepted"][0]
    with gzip.open(out / "three-paths.jsonl.gz") as f:
        rows = [r for r in map(json.loads, f) if r["id"] == i]
    extra = json.loads((out / "independent-physics.json").read_bytes())["records"]
    orig = json.loads((PRIOR / "interior-tilt6/records.json").read_bytes())
    tracks = json.loads((out / "side-paths.json").read_bytes())["records"]
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.6))
    for ax, (n, title) in zip(
        axes.flat,
        [
            (RIGHT, "Hand push"),
            (LIFTED, "After pitch motion"),
            (EARLY, "After roll motion"),
            (GRADE, "Tilted release"),
        ],
        strict=True,
    ):
        rec = (extra | orig)[n]
        truth = np.array([rec["pos"], *rec["xy"]])
        ax.plot(*truth.T, c="#171717", lw=1.8, marker=".", ms=4, label="Recorded path")
        if n in (EARLY, GRADE):
            ss = tracks[n]
            xy = np.array(ss["wrist_mm"])
            ax.scatter(
                *xy.T, c="#bd7b22", s=12, marker="+", label="Overlapping wrist views"
            )
        for b, color in (("cpu", "#9a4273"), ("gpu", "#187c86")):
            r = next(r[b] for r in rows if r["record"] == n and r["spin"] != 0)
            valid = np.r_[0, rec["times"]] <= r["duration"]
            a = np.array(r["prediction"])[valid]
            ax.plot(*a.T, c=color, lw=1.5, label=b.upper() + " forecast")
        ax.scatter(
            *truth[0], marker="o", s=28, facecolor="white", edgecolor="black", zorder=4
        )
        ax.grid(alpha=0.2)
        ax.set(xlabel="Right (mm)", ylabel="Toward tip (mm)")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_aspect("equal", adjustable="datalim")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.subplots_adjust(
        bottom=0.155, top=0.94, left=0.09, right=0.99, hspace=0.38, wspace=0.25
    )
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.savefig(out / "nine-record-paths.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
