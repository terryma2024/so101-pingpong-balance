"""Show where the qualified models place the ball and when each predicts the last support."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(out):
    def read(p):
        return json.loads(p.read_bytes())

    clips = [
        c
        for c in read(out.parent / "cross-profile6/clips.json")
        if c["measured_profile"] == "tip-low"
    ]
    data = read(out / "loss-refined-check.json")
    names = sorted(
        k
        for k, v in data.items()
        if all(r["both_in_window"] for s in v.values() for r in s)
    )
    with gzip.open(out / "loss-refined-tracks.jsonl.gz", "rt") as f:
        tracks = list(map(json.loads, f))
    with gzip.open(out / "path-constrained-verified.jsonl.gz", "rt") as f:
        extra = list(map(json.loads, f))
    if all(r["both_in_window"] for r in extra):
        key = extra[0]["key"]
        names.append(key)
        tracks.extend(extra)
        data[key] = {
            str(rep): [dict(r, cpu_s=r["fall"]) for r in extra if r["repeat"] == rep]
            for rep in (1, 2)
        }
    windows = read(out / "tip-departures.json")
    plt.rcParams.update(
        {"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False}
    )
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(9.5, 6.0),
        constrained_layout=True,
        gridspec_kw={"height_ratios": [1.6, 1]},
    )
    colors = ["#25796b", "#a46535", "#6376a1", "#975d82", "#ce451b"][: len(names)]
    for i, c in enumerate(clips):
        ax = axes[0, i]
        xy = np.array(c["xy_mm"])[2:]
        xy -= xy[0].copy()
        for col, k in zip(colors, names, strict=True):
            arr = np.array(
                [
                    r["positions"][2:]
                    for r in tracks
                    if r["key"] == k and r["repeat"] == i + 1
                ]
            )
            arr -= arr[:, :1].copy()
            for v in arr:
                ax.plot(*v.T, alpha=0.17, color=col, lw=1)
            ax.plot(*arr.mean(axis=0).T, color=col, lw=1.7, label=k)
        ax.plot(*xy.T, "o-", ms=3.6, lw=2.0, color="#202020", label="腕视实测")
        ax.set(
            xlabel="向右位移（mm）",
            ylabel="向扇尖位移（mm）",
            title=f"第 {i + 1} 次放球 · 第三帧之后",
            aspect="equal",
        )
        ax.grid(alpha=0.2)
        ax = axes[1, i]
        lo, hi = windows[i]["bracket_s"]
        ax.axvspan(lo, hi, color="#dce9e1", label="侧视离面区间")
        for j, (col, k) in enumerate(zip(colors, names, strict=True)):
            points = data[k][str(i + 1)]
            for n, marker, delta in [("cpu_s", "o", 0.12), ("gpu_s", "x", -0.12)]:
                z = [r[n] for r in points]
                ax.scatter(z, [j + delta] * len(z), color=col, s=20, marker=marker)
        ax.set(
            yticks=range(len(names)),
            yticklabels=names,
            xlabel="从首张无遮挡腕视画面起（秒）",
            ylim=(-0.7, len(names) - 0.25),
        )
        ax.grid(axis="x", alpha=0.18)
    axes[0, 0].legend(frameon=False, fontsize=7, loc="lower right")
    axes[1, 0].set_title("侧视离面区间与仿真末次支撑", fontsize=10)
    axes[1, 1].set_title("圆点为 CPU，叉号为 GPU", fontsize=10)
    fig.savefig(out / "tip-loss-and-path.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
