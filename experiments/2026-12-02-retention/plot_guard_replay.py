"""Plot the recorded loss interval and simulated loss/censor times under optical and time-step changes."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def rows(path):
    with gzip.open(path, "rt") as f:
        return list(map(json.loads, f))


def main(out):
    fit = json.loads((out / "uncertainty-fit.json").read_bytes())
    paths = [
        r
        for r in rows(out / "uncertainty-paths.jsonl.gz")
        if r["id"] == fit["selected"] and r["name"] == "center-early-real"
    ]
    selected = json.loads((out / "compliance-fit.json").read_bytes())["selected"]
    rates = []
    rate_labels = []
    results = rows(out / "compliance-paired.jsonl.gz")
    for label, setting in (("原参数", [0, 0.004]), ("跨频拟合", selected)):
        for r in results:
            if [r["model"], r["tau_s"]] != setting:
                continue
            (cell,) = (
                v
                for v in r["rows"]
                if v["cpu"]["name"] == "center-early-real"
                and v["cpu"]["method"] == "old-early"
            )
            rates.append(cell)
            rate_labels.append(f"{label} · {r['hz']} Hz")
    plt.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6))
    labels = {
        "old": "侧视色块",
        "limb": "侧视上缘",
        "physical": "侧视已知球径",
        "wrist": "腕视",
    }
    colors = {"cpu": "#00758a", "gpu": "#a64b16"}
    for ax, data, names in (
        (
            axes[0],
            paths,
            [
                labels[r["method"].split("-")[0]]
                + (" · 前段" if r["method"].endswith("early") else " · 后段")
                for r in paths
            ],
        ),
        (axes[1], rates, rate_labels),
    ):
        ax.axvspan(4.64, 4.94, color="#dce9cf", label="实录掉球区间")
        for k, r in enumerate(data):
            for b, dy in (("cpu", -0.13), ("gpu", 0.13)):
                v = r[b]
                ax.scatter(
                    v["duration"] + r.get("start_s", -0.4),
                    k + dy,
                    marker="o" if v["fell"] else ">",
                    color=colors[b],
                    s=45,
                    zorder=3,
                )
        ax.set_yticks(np.arange(len(names)), names)
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.set_xlabel("距腕部动作开始（秒）")
        ax.grid(axis="x", alpha=0.18)
    axes[0].set_title("改变静止球心估计 · 重拟合参数")
    axes[1].set_title("改变物理积分频率 · 原侧视球位")
    fig.subplots_adjust(left=0.16, right=0.98, top=0.82, bottom=0.22, wspace=0.56)
    handles = [
        Line2D([], [], marker="o", ls="", color=c, label=n.upper())
        for n, c in colors.items()
    ]
    handles += [
        Line2D([], [], marker=">", ls="", color="#474747", label="观察结束时仍在扇面"),
        Line2D([], [], lw=7, color="#dce9cf", label="实录掉球区间"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("同一段 EARLY 真机腕动的离面时间", fontsize=15)
    fig.savefig(out / "replay-sensitivity.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
