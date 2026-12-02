"""Plot measured motion and both contact engines up to their last supported video frame."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(out):
    rec = json.loads((out / "records.json").read_bytes())
    with gzip.open(out / "local-full-paths.jsonl.gz") as f:
        rows = [json.loads(l) for l in f]
    plt.rcParams.update(
        {"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False}
    )
    names = [
        ("center-brake-push", "向右轻推"),
        ("nov30-lifted-pulse-real", "腕动后滚出"),
        ("static-right-onset", "从右侧松手"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.3), sharex=True, sharey=True)
    for ax, (n, title) in zip(axes, names):
        r = rec[n]
        xy = np.array([r["pos"], *r["xy"]])
        t = np.array([0, *r["times"]])
        ax.plot(*xy.T, ".-", color="#222222", label="腕视实测", zorder=3, lw=1.6)
        for b, color in (("cpu", "#14786F"), ("gpu", "#9D5A2E")):
            for key, style in (("base", "-"), (n, "--")):
                sub = [
                    row[b] for row in rows if row["id"] == key and row["record"] == n
                ]
                mask = t <= min(k["duration"] for k in sub)
                path = np.mean([k["prediction"] for k in sub], axis=0)[mask]
                name = ("CPU" if b == "cpu" else "GPU") + (
                    " 原模型" if key == "base" else " 留一录像拟合"
                )
                ax.plot(*path.T, style, color=color, label=name, lw=1.5)
        ax.scatter(
            *xy[0], s=31, marker="o", edgecolors="black", facecolors="white", zorder=4
        )
        ax.set_title(title)
        ax.grid(alpha=0.19)
        ax.set_aspect("equal", "box")
        ax.set_xlabel("向右位移坐标（毫米）")
    axes[0].set_ylabel("向扇尖坐标（毫米）")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("同一实录起点，实测与模拟的滚动路径")
    fig.subplots_adjust(bottom=0.20, top=0.87, left=0.08, right=0.98, wspace=0.12)
    fig.savefig(out / "rolling-tracks.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args().out)
