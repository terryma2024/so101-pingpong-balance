"""Summarize paired return experiments and plot the measured and predicted paths."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(out, name):
    return json.loads((out / (name + ".json")).read_bytes())


def rows(out, name):
    with gzip.open(out / (name + ".jsonl.gz")) as f:
        return [json.loads(line) for line in f]


def controls(data, by_model=False, horizon=300):
    groups = {}
    for r in data:
        a = r["cpu"]
        key = "/".join(
            [
                a["name"],
                *([r["phase"]] if "phase" in r else []),
                *([a["model"]] if by_model else []),
                a["policy"],
            ]
        )
        g = groups.setdefault(key, {"cpu": [], "gpu": []})
        for b in g:
            g[b].append(r[b]["time_s"])
    return {
        k: {
            b: {
                "n": len(v),
                "full": sum(t >= horizon for t in v),
                "capped_mean_s": float(np.mean(v)),
            }
            for b, v in g.items()
        }
        for k, g in groups.items()
    }


def summarize(out):
    side = load(out, "moving-side")
    fit = load(out, "lobe-fit")
    shots = load(out, "lobe-shots")
    lobe = rows(out, "lobe-check")
    spin_supported = load(out, "spin-contact").get("status") == "screened"
    result = {
        "control": {
            n: controls(
                rows(out, n), n in ("core-control", "blend-control", "spin-policy-long")
            )
            for n in (
                "long",
                "gated-long",
                "core-control",
                "blend-control",
                "joint-long",
                "spin-policy-long",
            )
            if n != "spin-policy-long" or spin_supported
        }
    }
    if spin_supported and (out / "local-control.jsonl.gz").exists():
        result["control"]["local-control-60s"] = controls(
            rows(out, "local-control"), horizon=60
        )
    result["surface"] = {}
    for k in ("legacy", "flat", fit["selected"]):
        stats = {}
        for label, selected in (
            ("fit_phases", fit["train_shots"]),
            (
                "step_holdout",
                [
                    n
                    for n in shots
                    if n.startswith("center-step") and n not in fit["train_shots"]
                ],
            ),
            ("park", ["center-step-real/3.0"]),
            ("early", [n for n in shots if n.startswith("center-early")]),
            ("push", [n for n in shots if "@" in n]),
        ):
            a = [r for r in lobe if r["shape"] == k and r["record"] in selected]
            stats[label] = {
                b: float(np.mean([r[b]["rmse"] for r in a])) for b in ("cpu", "gpu")
            }
        result["surface"][k] = stats
    result["hard"] = {}
    for name in [
        "gate-dev6",
        "gate-fresh",
        "gated-dev6",
        "gated-fresh",
        "dev",
        "joint-dev6",
        "joint-fresh",
        "joint-other",
        "spin-policy-dev6",
        "spin-policy-fresh",
    ]:
        if name.startswith("spin-policy") and not spin_supported:
            continue
        a = rows(out, name)
        result["hard"][name] = {
            k: {
                "full": sum(r["censored"] for r in a if r["policy"] == k),
                "n": sum(r["policy"] == k for r in a),
                "low_latches": sum(r["latched_low"] for r in a if r["policy"] == k),
                "capped_mean_s": float(
                    np.mean([r["time_s"] for r in a if r["policy"] == k])
                ),
            }
            for k in dict.fromkeys(r["policy"] for r in a)
        }
    result["camera"] = {}
    for n, rec in side.items():
        matches = [
            np.linalg.norm(np.array(r["xy"]) - r["side"])
            for r in rec["matches"]
            if 0.3 <= r["t"] <= 1.3
        ]
        result["camera"][n] = {
            "frames": len(rec["rows"]),
            "held_ink_median_px": float(
                np.median([r["held_ink_rmse_px"] for r in rec["rows"]])
            ),
            "camera_rmse_mm": float(np.mean(np.square(matches)) ** 0.5),
        }
    parked = np.array(
        [r["xy"] for r in side["center-step-real"]["rows"] if r["t"] >= 3]
    )
    result["parked"] = {
        "center_mm": np.mean(parked, axis=0).tolist(),
        "scatter_rms_mm": float(
            np.mean(np.sum((parked - np.mean(parked, axis=0)) ** 2, axis=1)) ** 0.5
        ),
        "n": len(parked),
    }
    (out / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result


def plot(out):
    actual = load(out, "historical-inputs")
    core = load(out, "core-fit")
    data = rows(out, "core-history")
    best = min(core["ranking"], key=core["ranking"].get)
    parent = min(
        (k for k in core["ranking"] if k.startswith("opt")), key=core["ranking"].get
    )
    palette = {"real": "#222c36", "old": "#2b62a7", "new": "#c35432"}
    fig, axes = plt.subplots(
        2, 2, figsize=(10, 6.5), sharex="col", constrained_layout=True
    )
    for col, (name, title) in enumerate(
        (
            ("center-early-real", "Earlier wrist return"),
            ("center-step-real", "Later wrist return"),
        )
    ):
        ref = actual[name + "/0/side"]
        t = np.array(ref["times"])
        xy = np.array(ref["xy"])
        for dim in (0, 1):
            ax = axes[dim, col]
            ax.plot(
                t,
                xy[:, dim],
                ".-",
                color=palette["real"],
                lw=1.8,
                ms=3,
                label="Archived side camera",
            )
            for k, color, label in (
                (parent, palette["old"], "Previous core"),
                (best, palette["new"], "Refitted core"),
            ):
                row = next(
                    r
                    for r in data
                    if r["model"] == k
                    and r["name"] == name
                    and r["launch"] == "centered"
                )
                for b, style in (("cpu", "-"), ("gpu", "--")):
                    sim = row[b]
                    v = np.asarray(sim["prediction"][1:])
                    mask = t <= sim["duration"]
                    ax.plot(
                        t[mask],
                        v[mask, dim],
                        style,
                        color=color,
                        linewidth=1.5,
                        label=label + " " + b.upper(),
                    )
            ax.grid(alpha=0.2)
            if dim == 0:
                ax.set_title(title, loc="left", fontweight="bold")
            if col == 0:
                ax.set_ylabel(("Rightward", "Tipward")[dim] + " position (mm)")
            if dim == 1:
                ax.set_xlabel("Time since first admissible wrist state (s)")
    axes[0, 1].legend(fontsize=8, loc="lower right")
    fig.savefig(out / "return-paths.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    out = p.parse_args().out
    summarize(out)
    plot(out)
