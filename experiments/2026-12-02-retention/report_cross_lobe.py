"""Summarize observed versus simulated XY trajectories and the paired wrist policy outcomes."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(out, name):
    return json.loads((out / (name + ".json")).read_bytes())


def rows(out, name):
    with gzip.open(out / (name + ".jsonl.gz"), "rt") as stream:
        return list(map(json.loads, stream))


def paired_counts(data):
    result = {}
    for label in dict.fromkeys(r["cpu"]["policy"] for r in data):
        subset = [r for r in data if r["cpu"]["policy"] == label]
        joint = [r for r in data if r["cpu"]["policy"] == "joint"]
        result[label] = {}
        for e, flag in (("cpu", "held"), ("gpu", "censored")):
            for r, j in zip(subset, joint, strict=True):
                for k in ("name", "model", "radius", "spin", "delay"):
                    if r["cpu"][k] != j["cpu"][k]:
                        raise ValueError("unpaired releases")
            result[label][e] = {
                "n": len(subset),
                "full": sum(r[e][flag] for r in subset),
                "full_after_stop": sum(
                    r[e][flag] and r[e]["stop"] is not None for r in subset
                ),
                "mean_capped_s": float(np.mean([r[e]["time_s"] for r in subset])),
                "gained_vs_joint": sum(
                    r[e][flag] and not j[e][flag]
                    for r, j in zip(subset, joint, strict=True)
                ),
                "lost_vs_joint": sum(
                    j[e][flag] and not r[e][flag]
                    for r, j in zip(subset, joint, strict=True)
                ),
            }
    return result


def compare_generic(data, candidate="axis"):
    lookup = {
        k: {r["id"]: r for r in data if r["policy"] == k} for k in ("joint", candidate)
    }
    old, new = lookup.values()
    if old.keys() != new.keys() or not old:
        raise ValueError("incompatible generic release IDs")
    return {
        k: {
            "n": len(items),
            "full": sum(r["censored"] for r in items.values()),
            "full_after_stop": sum(
                r["censored"] and r["stop"] is not None for r in items.values()
            ),
            "latched_low": sum(r["latched_low"] for r in items.values()),
            "gained_vs_joint": sum(
                r["censored"] and not old[i]["censored"] for i, r in items.items()
            ),
            "lost_vs_joint": sum(
                old[i]["censored"] and not r["censored"] for i, r in items.items()
            ),
        }
        for k, items in lookup.items()
    }


def draw(out, prefix):
    tracks = read(out.parent / "rest-roll6", "rest-tracks")
    final = read(out, "twist-fit")["selected"]
    tip = read(out, prefix + "-fit")["selected"]
    distal = rows(out, prefix + "-paths")
    baseline = rows(out, "from-rest")
    selected = rows(out, "twist-paths")
    plt.rcParams.update(
        {"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False}
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.7), sharey=True)
    results = {}
    for ax, (name, (c, r)) in zip(axes, tracks.items(), strict=True):
        theta = np.linspace(0, 2 * np.pi, 721)
        radius = 100 - 10 * ((1 - np.cos(4 * theta)) / 2) ** 2
        ax.fill(
            radius * np.cos(theta),
            radius * np.sin(theta),
            color="#F0F2EE",
            ec="#81877F",
            lw=1.0,
        )
        ax.plot(
            40 * np.cos(theta),
            40 * np.sin(theta),
            color="#878d90",
            lw=0.85,
            ls=":",
            label="40 毫米观测停机线",
        )
        t = np.r_[0, r["times"]] + r["start_s"]
        truth = np.array([c["position"], *r["xy"]])
        results[name] = {}
        for label, model, color in [
            (
                "细分对照",
                next(z for z in baseline if z["id"] == 0 and z["name"] == name),
                "#a0a19b",
            ),
            (
                "中央扭曲",
                next(z for z in selected if z["id"] == final and z["name"] == name),
                "#598e87",
            ),
            (
                "扇尖曲面与滚阻",
                next(z for z in distal if z["id"] == tip and z["name"] == name),
                "#22498A",
            ),
        ]:
            results[name][label] = {}
            for e, style in (("cpu", "-"), ("gpu", "--")):
                v = model[e]
                use = t <= r["start_s"] + v["duration"] + 1e-8
                xy = np.asarray(v["prediction"])[use]
                ax.plot(
                    xy[:, 0],
                    xy[:, 1],
                    style,
                    lw=2.2 if label == "扇尖曲面与滚阻" else 1.3,
                    color=color,
                    label=f"{label} {e.upper()}",
                )
                results[name][label][e] = {
                    "fell": v["fell"],
                    "after_command_s": v["duration"] + r["start_s"],
                    "late_rmse_mm": v["segments"]["late"],
                }
        ax.plot(
            truth[:, 0], truth[:, 1], ".", color="#c05a1e", ms=3.8, label="实录侧视球心"
        )
        ax.plot(*truth[-1], "o", mfc="none", mec="#a4400b", ms=8)
        ax.set(
            xlim=(-25, 110),
            ylim=(-22, 108),
            aspect="equal",
            xlabel="向右（毫米）",
            title="EARLY · 较早回程" if "early" in name else "STEP · 较晚回程",
        )
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("朝扇尖（毫米）")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.88, bottom=0.22, wspace=0.13)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=4,
        frameon=False,
    )
    fig.suptitle("从静止起滚，回放实测腕动")
    fig.savefig(out / "cross-lobe-paths.png", dpi=155)
    plt.close(fig)
    return results


def main(out):
    summary = {"from_rest": draw(out, "terminal")}
    for label in ("legacy", "corridor"):
        summary["axis-" + label] = paired_counts(rows(out, "axis-held-" + label))
    for label in ("dev", "fresh", "extra-825631", "extra-317249", "other"):
        data = rows(out, "axis-" + label)
        if label == "other":
            data += rows(out.parent / "moving-roll6", "joint-other")
        summary["axis-" + label] = compare_generic(data)
    summary["axis-stationary"] = paired_counts(rows(out, "axis-stationary"))
    for prefix in ("", "tip-", "contact-", "refined-contact-", "terminal-"):
        replay = rows(out, prefix + "handoff-" + ("300" if prefix == "tip-" else "60"))
        summary[prefix + "momentum"] = {
            m: paired_counts([r for r in replay if r["mode"] == m])
            for m in ("camera", "simulated")
        }
        crossed = rows(out, prefix + "crossed-releases")
        cells = {}
        for r in crossed:
            label = "/".join(r[k].split("-")[1] for k in ("origin", "motion", "grade"))
            cell = cells.setdefault(label, {"n": 0, "falls": [0, 0]})
            cell["n"] += 1
            for i, e in enumerate(("cpu", "gpu")):
                cell["falls"][i] += r[e]["fell"]
            if r["placement"] == "median":
                cell["median_placement"] = {
                    e: [r[e]["fell"], r[e]["after_command_s"]] for e in ("cpu", "gpu")
                }
        summary[prefix + "crossed"] = cells
    for label in ("dev", "new", "new2"):
        summary["settled-axis-" + label] = compare_generic(
            rows(out, "settled-axis-" + label), "settled"
        )
    summary["settled-axis-other"] = compare_generic(
        rows(out, "settled-axis-other")
        + rows(out.parent / "moving-roll6", "joint-other"),
        "settled",
    )
    summary["settled-axis-recheck"] = paired_counts(rows(out, "settled-axis-recheck"))
    summary["settled-axis-handoff"] = paired_counts(rows(out, "settled-axis-handoff"))
    same = rows(out, "settled-axis-same-batch")
    summary["settled-axis-same-batch"] = paired_counts(same)
    previous = rows(out, "handoff-60")
    summary["same-batch-repeat"] = {
        engine: sum(
            a[engine][flag] != b[engine][flag]
            for a, b in zip(previous, same, strict=True)
            if a["cpu"]["policy"] in ("fixed", "joint")
        )
        for engine, flag in (("cpu", "held"), ("gpu", "censored"))
    }
    summary["terminal-policy-dev"] = compare_generic(
        rows(out, "terminal-policy-dev"), "trained"
    )
    summary["terminal-policy-300"] = paired_counts(rows(out, "terminal-policy-300"))
    summary["terminal-policy-legacy"] = paired_counts(
        rows(out, "terminal-policy-legacy")
    )
    for seed in (799433, 242293):
        key = f"terminal-policy-{seed}"
        summary[key] = compare_generic(rows(out, key), "trained")
    shadow = read(out, "settled-axis-shadow")
    summary["gpu-shadow"] = {
        slot: {
            "observations": sum(r["observations"] for r in shadow if r["slot"] == slot),
            "different_commands": sum(
                r["writes_differ"] for r in shadow if r["slot"] == slot
            ),
            "full": sum(r["censored"] for r in shadow if r["slot"] == slot),
        }
        for slot in (1, 2)
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
