"""Plot the side-camera reconstructions with the physical edge and passive simulation tracks."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fit_fan_outline import RIM
from right_side_paths import EARLY, GRADE, RIGHT


def main(out, prior):
    outline = json.loads((out / "outline-fit.json").read_bytes())
    relative = json.loads((out / "relative-grade.json").read_bytes())
    fit = json.loads((out / "observed-grade-fit.json").read_bytes())
    side = json.loads((prior / "side-paths.json").read_bytes())["records"]
    rec = json.loads((out / "observed-grade-records.json").read_bytes())

    def rank(i):
        misses = sum(not v for v in fit["passed"][i].values())
        rms = [
            fit["metrics"][i][n + "/" + b][1]
            for n in (RIGHT, EARLY)
            for b in ("cpu", "gpu")
        ]
        return misses, max(rms) + 0.5 * np.mean(rms)

    i = min(fit["check"], key=rank)
    with gzip.open(out / "observed-grade-paths.jsonl.gz") as f:
        rows = [r for r in map(json.loads, f) if r["id"] == i and r["spin"] == 1]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 4.2), sharex=True, sharey=True)
    for ax, (name, title) in zip(
        axes,
        [(RIGHT, "Hand push"), (EARLY, "After roll motion"), (GRADE, "Tilted release")],
        strict=True,
    ):
        r = rec[name]
        xy = np.array(
            relative[name]["fits"][0]["xy_mm"]
            if name in relative
            else outline["records"][name][str(outline["focal_px"])]["xy_mm"]
        )
        wrist = np.array([r["xy_mm"] for r in side[name]["rows"]])
        ax.fill(
            RIM[:, 0],
            RIM[:, 1],
            color="#f7f4eb",
            ec="#8c8471",
            label="Measured rim model",
        )
        ax.add_patch(plt.Circle((0, 0), 40, fc="none", ec="#988d75", ls=":", lw=1))
        ax.plot(*wrist.T, "--", color="#8b827c", lw=1.5, label="Prior coordinates")
        ax.plot(
            *xy.T, color="#222222", lw=2, marker=".", ms=3, label="Outline coordinates"
        )
        peak = xy[np.argmax(xy[:, 0])]
        ax.scatter(*peak, s=24, color="#222222")
        row = next(r for r in rows if r["record"] == name)
        for k, col in (("cpu", "#a45475"), ("gpu", "#167d84")):
            points = np.array(row[k]["prediction"])[
                np.r_[0, r["times"]] <= row[k]["duration"]
            ]
            ax.plot(*points.T, c=col, lw=1.5, label=k.upper() + " forecast")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set(xlim=(-22, 104), ylim=(-18, 104), aspect="equal", xlabel="Right (mm)")
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("Toward tip (mm)")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False
    )
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.16, top=0.94, wspace=0.12)
    fig.savefig(out / "calibrated-paths.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prior", type=Path, required=True)
    a = p.parse_args()
    main(a.out, a.prior)
