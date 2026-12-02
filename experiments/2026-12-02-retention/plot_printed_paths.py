"""Compare fixed-wrist forecasts to measured ball centres without mixing solver or spin conditions."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rolling_video import LIFTED, PRIOR, RIGHT


def read(out, name):
    with gzip.open(out / (name + ".jsonl.gz")) as f:
        return list(map(json.loads, f))


def main(out):
    previous = json.loads((PRIOR / "interior-tilt6" / "records.json").read_bytes())
    refined = json.loads((out / "refinement.json").read_bytes())
    fallback = json.loads((out / "breakaway-fit.json").read_bytes())
    key = (refined["accepted"] or fallback["accepted"])[0]
    rows = read(out, "relief-paths") + read(
        out, "refine-paths" if refined["accepted"] else "breakaway-paths"
    )
    closest = json.loads((out / "closest-holdout.json").read_bytes())["model"]
    models = [
        ("151/0/0", "Prior surface", "#935779"),
        (key, "Two-track fit", "#3778a6"),
        (closest, "Wrist-track fit", "#267848"),
    ]
    fig, ax = plt.subplots(2, 2, figsize=(9.2, 6.7), sharex="col")
    for c, (name, title) in enumerate(
        ((LIFTED, "After wrist motion"), (RIGHT, "Rightward push"))
    ):
        rec = previous[name]
        times = np.r_[0, rec["times"]]
        xy = np.vstack([rec["pos"], rec["xy"]])
        for d, axis in enumerate(("Right (mm)", "Toward tip (mm)")):
            a = ax[d, c]
            a.plot(
                times,
                xy[:, d],
                "o-",
                c="#242426",
                markersize=3,
                linewidth=1.7,
                label="Recorded camera",
            )
            for i, desc, color in models:
                row = next(
                    r
                    for r in rows
                    if r["record"] == name
                    and r["id"] == i
                    and (
                        r["spin"] == 1 if name == RIGHT else isinstance(r["spin"], list)
                    )
                )
                sim = row["cpu"]
                valid = times <= sim["duration"]
                a.plot(
                    times[valid],
                    np.asarray(sim["prediction"])[valid, d],
                    c=color,
                    linewidth=1.7,
                    label=desc,
                )
            a.grid(alpha=0.18)
            if d == 0:
                a.set_title(title, loc="left", fontweight="bold")
            if d == 1:
                a.set_xlabel("Seconds from the replay start")
            if c == 0:
                a.set_ylabel(axis)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.16, top=0.94, hspace=0.15)
    fig.legend(
        *ax[0, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    fig.savefig(out / "fixed-wrist-paths.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args().out)
