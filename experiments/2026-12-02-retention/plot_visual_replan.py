"""Plot retention with frozen choices and the separate hindsight timing diagnosis."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(out):
    def read(name):
        return json.loads((out / name).read_bytes())

    data = read("results.json")
    first, timing = read("program-summary.json"), read("program-timing-summary.json")
    plt.rcParams.update(
        {"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False}
    )
    fig, panes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    ax = panes[0]
    releases = ["原策略", "首拍", "第 4 拍", "见到横移", "第 8 拍"]
    counts = [
        first["baseline"],
        first["0"]["total"],
        timing["4"]["total"],
        timing["observed"]["total"],
        first["8"]["total"],
    ]
    ax.bar(
        range(len(counts)),
        np.array(counts) - first["baseline"],
        color=["#7c829a", "#087e8b", "#3895a8", "#38708a", "#597a93"],
    )
    for i, n in enumerate(counts):
        ax.text(i, n - first["baseline"] + 0.12, f"{n}/72", ha="center")
    ax.set(
        xticks=range(len(counts)),
        xticklabels=releases,
        ylabel="相对原策略多留满 60 秒的释放数",
        ylim=(0, 6.2),
        title="相同的 48 套动作，事后按释放选取",
    )

    ax = panes[1]
    rows = data["independent_total"]
    keys = [k for k in rows if k != "base"]
    x = np.arange(len(keys))
    ax.bar(
        x - 0.17,
        [rows[k]["rescued"] for k in keys],
        0.34,
        label="救回",
        color="#087e8b",
    )
    ax.bar(
        x + 0.17,
        [rows[k]["lost"] for k in keys],
        0.34,
        label="新增掉球",
        color="#ba6745",
    )
    for j, k in enumerate(keys):
        for dx, field in ((-0.17, "rescued"), (0.17, "lost")):
            n = rows[k][field]
            ax.text(j + dx, n + 0.09, str(n), ha="center", fontsize=9)
    names = [
        ("横移" if k.startswith("onset-") else "连续") + "\n" + k.removeprefix("onset-")
        for k in keys
    ]
    ax.set(
        xticks=x,
        xticklabels=names,
        ylabel="相对原策略发生变化的释放数",
        title="冻结控制器，216 次独立困难带速释放",
    )
    ax.set_ylim(
        0, max([rows[k][f] for k in keys for f in ("rescued", "lost")] + [2]) + 2
    )
    ax.legend(frameon=False)
    for ax in panes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.17)
        ax.set_axisbelow(True)
    fig.savefig(out / "retention.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args().out)
