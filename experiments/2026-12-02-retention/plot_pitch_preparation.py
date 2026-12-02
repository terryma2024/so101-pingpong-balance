"""Plot the measured closing of pitch backlash and its two simulated release tradeoffs."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main(out):
    old = json.loads((out.parent / "wrist-response6/pitch-response.json").read_bytes())
    rec = old["records"]["nov30-paired-hold-real"]
    t = np.array(rec["seconds"])
    mask = (t >= -0.12) & (t <= 1.05)
    with gzip.open(out / "rise-time.jsonl.gz") as f:
        rise = list(map(json.loads, f))
    checks = json.loads((out / "check.json").read_bytes())
    p = json.loads((out / "training.json").read_bytes())["challenger"]
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    ax = axes[0]
    for key, name, color in (
        ("goal", "目标寄存器", "#c16a32"),
        ("encoder", "编码器", "#1a7168"),
    ):
        ax.step(
            t[mask],
            np.array(rec[key])[mask],
            where="post",
            label=name,
            color=color,
            lw=1.8,
        )
    ax.set(
        xlabel="距腕部动作开始（秒）", ylabel="俯仰计数", title="带球实录中的上行指令"
    )
    ax.legend(frameon=False, fontsize=9)
    ax = axes[1]
    keys = ["base", "10", "4", "0"]
    for i, k in enumerate(keys):
        y = np.array([r["travel"][k]["rise_tick"] / 30 for r in rise])
        a, b = np.min(y), np.max(y)
        ax.plot([i, i], [a, b], color="#87b9b2", lw=4, solid_capstyle="round")
        ax.scatter(i, np.median(y), color="#1a7168", s=52, zorder=3)
    ax.set(
        xticks=range(4),
        xticklabels=["原持位", "差 10", "差 4", "差 0"],
        ylim=(0, 0.55),
        ylabel="首次上行两计数（秒）",
        title="同一放球角度下的仿真响应",
    )
    ax.text(
        0.96,
        0.05,
        "线段为 72 次的范围，点为中位数",
        ha="right",
        transform=ax.transAxes,
        fontsize=8,
    )
    ax = axes[2]
    for j, (k, label, col) in enumerate(
        (("original", "原准备", "#1a7168"), (p, "中间角度准备", "#c16a32"))
    ):
        vals = [cell[k]["original"]["full"] for cell in checks.values()]
        x = np.arange(3) + (j - 0.5) * 0.22
        ax.bar(x, vals, 0.21, label=label, color=col)
        for xi, yi in zip(x, vals):
            ax.text(xi, yi + 0.5, str(yi), ha="center", fontsize=9)
    ax.set(
        xticks=range(3),
        xticklabels=list(checks),
        ylim=(0, 72),
        ylabel="留满 60 秒的次数 / 72",
        title="可向下纠偏时的仿真留存",
    )
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=9)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
    fig.savefig(out / "pitch-preparation.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args().out)
