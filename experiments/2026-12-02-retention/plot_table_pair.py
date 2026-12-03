"""Plot independently reconstructed paths and wrist retention at matched observation times."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_rows(p):
    with gzip.open(p, "rt") as f:
        return list(map(json.loads, f))


def main(out):
    obs = json.loads((out / "side-paths.json").read_bytes())
    camera = json.loads((out / "side-camera-calibration.json").read_bytes())
    rows = read_rows(out / "camera-wrist-paired.jsonl.gz")
    synced = read_rows(out / "same-clock-wrist.jsonl.gz")
    plt.rcParams.update(
        {"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False}
    )
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.3), constrained_layout=True)
    labels = ["腕视", "侧视 · 原焦距", "侧视 · 球径复核"]
    colors = ["#344c7e", "#227969", "#be6332"]
    for ax, key, title in zip(
        axs[0], ("table-1", "tip-1"), ("桌面高腕位", "尖低第一次")
    ):
        r = obs[key]
        fit = camera["fits"][key][str(camera["focal"])]["joint"]
        for name, color, xy in zip(
            labels, colors, [r["wrist_xy"], r["fits"]["400/0"]["xy"], fit["xy"]]
        ):
            x, y = np.array(xy).T
            ax.plot(x, y, ".-", ms=5, lw=1.8, color=color, label=name)
            ax.scatter(x[:1], y[:1], s=40, facecolor="white", edgecolor=color, zorder=4)
        ax.grid(alpha=0.2)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set(
            title=title + "的实测球路",
            xlabel="向右坐标（mm）",
            ylabel="向扇尖坐标（mm）",
        )
    axs[0, 0].legend(fontsize=8, frameon=False)

    def chart(ax, dataset, keys, labels, title):
        for j, (backend, color, marker) in enumerate(
            [("CPU", "#267866", "o"), ("GPU", "#9e5234", "x")]
        ):
            y = []
            for k in keys:
                take = [
                    r
                    for r in dataset
                    if r["id"].split("/")[1] == k
                    and r["recipe"] == "selected"
                    and r["policy"] != "fixed"
                ]
                assert len(take) == 16
                y.append(
                    sum((r if backend == "CPU" else r["gpu"])["censored"] for r in take)
                )
            ax.scatter(
                np.arange(len(y)) + (j - 0.5) * 0.12,
                y,
                color=color,
                marker=marker,
                s=46,
                label=backend,
            )
        ax.set(
            title=title,
            ylabel="留满 60 秒次数（每组 16 次）",
            xticks=np.arange(len(keys)),
            xticklabels=labels,
            ylim=(-0.6, 16.6),
            yticks=(0, 4, 8, 12, 16),
        )
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=0.20)

    chart(
        axs[1, 0],
        rows,
        ["table-1@wrist", "table-1@side", "table-1@diameter"],
        labels,
        "高腕位按各相机的首张清晰画面起步",
    )
    chart(
        axs[1, 1],
        synced,
        ["wrist-wrist", "wrist-side", "side-wrist", "side-side"],
        ["腕视球位\n腕视球速", "腕视球位\n侧视球速", "侧视球位\n腕视球速", "侧视球位\n侧视球速"],
        "高腕位在同一时刻交叉球位与球速来源",
    )
    axs[1, 0].legend(fontsize=8, frameon=False)
    fig.savefig(out / "table-path-and-retention.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
