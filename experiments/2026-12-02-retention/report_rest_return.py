"""Plot measured and simulated full excursions and count paired retention outcomes."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def rows(out, name):
    with gzip.open(out / (name + ".jsonl.gz")) as data:
        return [json.loads(line) for line in data]


def main(out):
    tracks = json.loads((out / "rest-tracks.json").read_bytes())
    fit = json.loads((out / "excursion-fit.json").read_bytes())
    paths = rows(out, "excursion-paths")
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.1), sharex=True)
    for col, (name, (_, record)) in enumerate(tracks.items()):
        time = np.array(record["times"]) + record["start_s"]
        obs = np.array(record["xy"])
        for dim in range(2):
            ax = axes[dim, col]
            ax.plot(
                time,
                obs[:, dim],
                ".-",
                color="#242627",
                ms=3,
                lw=1.6,
                label="Side camera",
            )
            for model, backend, color, style, label in [
                ("1", "cpu", "#958171", "-.", "Prior CPU"),
                (fit["selected"], "cpu", "#067770", "-", "Fit CPU"),
                (fit["selected"], "gpu", "#b14436", "--", "Fit GPU"),
            ]:
                r = next(
                    r[backend]
                    for r in paths
                    if r["model"] == model and r["name"] == name
                )
                use = time <= r["duration"] + record["start_s"]
                pred = np.array(r["prediction"][1:])[use, dim]
                ax.plot(time[use], pred, color=color, ls=style, lw=1.7, label=label)
                if r["fell"]:
                    ax.plot(time[use][-1], pred[-1], "x", color=color, ms=7)
            ax.axvline(0, color="#bbc3c5", lw=0.8)
            ax.grid(axis="y", alpha=0.2)
            if not dim:
                ax.set_title(
                    "Earlier return (EARLY)" if col == 0 else "Later return (STEP)"
                )
            else:
                ax.set_xlabel("Time from first wrist command (s)")
            if not col:
                ax.set_ylabel(["Rightward position (mm)", "Toward tip (mm)"][dim])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out / "from-rest-paths.png", dpi=150)
    plt.close(fig)
    pairs = rows(out, "approach-long")
    counts = {}
    for policy in ("fixed", "joint", "learned"):
        group = [r for r in pairs if r["cpu"]["policy"] == policy]
        counts[policy] = {}
        for model in ["all", *sorted({r["cpu"]["model"] for r in group})]:
            sub = [r for r in group if model == "all" or r["cpu"]["model"] == model]
            counts[policy][model] = {
                "n": len(sub),
                **{b: sum(r[b]["time_s"] >= 300 for r in sub) for b in ("cpu", "gpu")},
            }
    result = {"retention_300s": counts, "hard_60s": {}}
    for name in ("dev6", "fresh"):
        result["hard_60s"][name] = {}
        for k in ("joint", "learned"):
            group = [r for r in rows(out, "approach-" + name) if r["policy"] == k]
            result["hard_60s"][name][k] = {
                "n": len(group),
                "full": sum(r["censored"] for r in group),
                "low_latches": sum(r["latched_low"] for r in group),
            }
    (out / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
