"""Show five-minute handoff results for each archived starting condition and solver."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap


def main(out):
    d = json.loads((out / "check-480-inputs.json").read_bytes())
    with gzip.open(out / "check-record-480-300.jsonl.gz", "rt") as stream:
        rs = list(map(json.loads, stream))
    pol = json.loads((out / "selection.json").read_bytes())["selected"]
    cols = ["fixed", "base", pol]
    grid = np.array(
        [
            [
                r[b]["time_s"]
                for r in rs[i : i + 4]
                if r["cpu"]["policy"] in cols
                for b in ("cpu", "gpu")
            ]
            for i in range(0, len(rs), 4)
        ]
    )
    label = []
    for c, r in zip(d["cases"], d["meta"], strict=True):
        name = "EARLY" if "early" in r["name"] else "STEP"
        source = "相机" if r["mode"] == "camera" else "被动复演"
        label.append(f"{name}  {c['anchor']['receipt_s']:.2f} 秒  ·  {source}")
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    fig, ax = plt.subplots(figsize=(8.3, 5.8))
    ax.imshow(
        grid >= 300,
        aspect="auto",
        cmap=ListedColormap(["#f8e6ce", "#c9e8df"]),
        vmin=0,
        vmax=1,
    )
    for i, j in np.ndindex(grid.shape):
        ax.text(
            j,
            i,
            "300" if grid[i, j] >= 300 else f"{grid[i, j]:.1f}",
            ha="center",
            va="center",
            color="#172d2d",
            fontsize=9,
        )
    ax.set_yticks(range(len(label)), label)
    ax.xaxis.tick_top()
    ax.set_xticks(range(6), ["CPU", "GPU"] * 3)
    for i, name in enumerate(("固定腕", "原俯仰保持", "两阶段双腕")):
        ax.text(
            (2 * i + 1) / 6,
            1.09,
            name,
            transform=ax.transAxes,
            ha="center",
            fontsize=11,
        )
    for k in (1.5, 3.5):
        ax.axvline(k, color="white", lw=3)
    ax.axhline(5.5, color="white", lw=3)
    ax.tick_params(length=0, labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.suptitle("12 个配对接手条件的仿真留球时长（秒）", y=0.98)
    fig.text(
        0.5,
        0.035,
        "绿色为留满 300 秒。每行来自同一条录像的一个接手时刻及平面初态估计。",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.29, right=0.97, top=0.82, bottom=0.105)
    fig.savefig(out / "handoff-300.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
