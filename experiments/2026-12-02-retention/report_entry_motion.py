"""Summarize paired held releases and display both recorded paths with their simulated replays."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def rows(out, name):
    with gzip.open(out / (name + ".jsonl.gz"), "rt") as stream:
        return [json.loads(line) for line in stream]


def compare(out, name):
    groups = {}
    for row in rows(out, name):
        groups.setdefault(row["cpu"]["policy"], []).append(row)
    summary = {}
    for key, group in groups.items():
        summary[key] = {}
        for engine in ("cpu", "gpu"):
            baseline = groups["joint"]
            counts = []
            times = []
            flag = "held" if engine == "cpu" else "censored"
            for row, ref in zip(group, baseline, strict=True):
                for k in ("name", "model", "spin", "delay", "radius"):
                    if row["cpu"][k] != ref["cpu"][k]:
                        raise ValueError(f"Mismatched paired releases in {name}")
                counts.append((row[engine][flag], ref[engine][flag]))
                times.append(row[engine]["time_s"])
            summary[key][engine] = {
                "n": len(counts),
                "full": sum(a for a, _ in counts),
                "gained_vs_joint": sum(a and not b for a, b in counts),
                "lost_vs_joint": sum(b and not a for a, b in counts),
                "mean_capped_s": round(float(np.mean(times)), 3),
            }
    return summary


def report(out):
    results = {
        name: compare(out, name)
        for name in (
            "stroke-300",
            "entry-surface-control",
            "tail-long",
            "tail-surface",
            "region-original",
            "region-surface",
            "corridor-control",
            "corridor-long",
        )
    }
    for family in ("stroke", "tail", "region"):
        for split in ("dev6", "fresh"):
            key = family + "-" + split
            data = rows(out, key)
            results[key] = {}
            for label in sorted({r["policy"] for r in data}):
                part = [r for r in data if r["policy"] == label]
                results[key][label] = {
                    "n": len(part),
                    "full": sum(r["censored"] for r in part),
                    "latched_low": sum(r["latched_low"] for r in part),
                }
    (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    plot_paths(out)


def plot_paths(out):
    tracks = read(out.parent / "rest-roll6/rest-tracks.json")
    selected = read(out / "corridor-fit.json")["selected"]
    transfers = rows(out, "entry-transfer")
    corridors = rows(out, "corridor-paths")
    figure, axes = plt.subplots(
        2, 2, figsize=(10, 6.4), sharex=True, sharey=True, layout="constrained"
    )
    for axrow, (name, (_, record)) in zip(axes, tracks.items(), strict=True):
        t = np.r_[0, record["times"]] + record["start_s"]
        observed = np.array([record["pos"], *record["xy"]])
        series = [
            (
                "Flat outer lobe",
                "#8d8997",
                next(
                    r for r in transfers if r["name"] == name and r["setting"] == "flat"
                ),
            ),
            (
                "Fitted outer lobe",
                "#bd670e",
                next(
                    r
                    for r in transfers
                    if r["name"] == name and r["setting"] == "excursion"
                ),
            ),
            (
                "Two-path outer + central fit",
                "#166579",
                next(r for r in corridors if r["name"] == name and r["id"] == selected),
            ),
        ]
        for axis, j in zip(axrow, range(2), strict=True):
            axis.axvline(0, color="#bbbbbb", lw=0.8)
            if record["bounds"]:
                axis.axvspan(
                    *(np.array(record["bounds"]) + record["start_s"]),
                    color="#eecfc9",
                    alpha=0.65,
                )
            for label, color, row in series:
                for backend, style in (("cpu", "-"), ("gpu", "--")):
                    actual = row[backend]
                    visible = t <= record["start_s"] + actual["duration"]
                    axis.plot(
                        t[visible],
                        np.asarray(actual["prediction"])[visible, j],
                        style,
                        color=color,
                        lw=1.6,
                        label=label if backend == "cpu" else "_nolegend_",
                    )
            axis.plot(
                t, observed[:, j], ".", color="#202629", ms=2.9, label="Side camera"
            )
            axis.set_title(
                ("EARLY" if "early" in name else "STEP")
                + (" · rightward" if j == 0 else " · toward tip")
            )
            axis.grid(axis="y", alpha=0.18)
    for ax in axes[:, 0]:
        ax.set_ylabel("Ball centre (mm)")
    for ax in axes[-1, :]:
        ax.set_xlabel("Time from first wrist command (s)")
    figure.suptitle(
        "Recorded and simulated ball motion\nCPU solid  ·  GPU dashed  ·  shaded band = recorded loss interval",
        fontsize=13,
    )
    axes[1, 1].legend(loc="upper left", fontsize=8, frameon=False)
    figure.savefig(out / "entry-paths.png", dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    report(parser.parse_args().out)
