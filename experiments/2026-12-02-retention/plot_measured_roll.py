"""Plot the measured optical rotation, available tilt, and matched side-camera retention."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(out):
    plt.rcParams.update(
        {"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False}
    )
    data = json.loads((out / "results.json").read_bytes())
    video = json.loads((out / "roll-video.json").read_bytes())
    grid = json.loads((out / "grade-choice.json").read_bytes())
    chosen = json.loads((out / "frozen.json").read_bytes())
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    colors = ["#12656c", "#9e4f32", "#4d6cb5"]
    ax = axs[0, 0]
    for color, (src, v) in zip(colors, video.items(), strict=True):
        r = v["primary"]
        xs = np.array([p["encoder"] for p in r["rows"]])
        x = (xs - xs[0]) * 360 / 4095
        y = np.array([p["roll_deg"] for p in r["rows"]]) - r["intercept_deg"]
        ax.scatter(x, y, s=5, alpha=0.25, color=color)
        z = np.array([x.min(), x.max()])
        ax.plot(
            z,
            r["gain"] * z,
            label=f"{src.split('/')[-1]}  ×{r['gain']:.2f}",
            color=color,
        )
    ax.set(
        title="三段真机空扇往返",
        xlabel="编码器相对角度（°）",
        ylabel="录像估计扇面相对滚转（°）",
    )
    ax.legend(fontsize=8, frameon=False)
    ax = axs[0, 1]
    groups = ["table-0", "table-1", "tip-1", "tip-2"]
    labels = ["桌面低腕位", "桌面高腕位", "尖低一", "尖低二"]
    for i, k in enumerate(groups[:3]):
        v = grid[k]
        ax.plot(
            v["right_grade_range"],
            [i, i],
            lw=6,
            color="#8dbbb7",
            solid_capstyle="round",
        )
        ax.plot(v["base_grade"][0], i, "o", color=colors[0])
    ax.axvline(0, color="0.35", lw=1)
    ax.set(
        yticks=np.arange(3),
        yticklabels=[*labels[:2], "尖低两次"],
        ylim=(2.5, -0.5),
        title="在保护范围内采样的固定侧向坡度",
        xlabel="向右上坡（°），圆点为原始腕位",
    )
    for j, backend in enumerate(("cpu", "gpu")):
        ax = axs[1, j]
        for col, (name, source) in enumerate(
            [
                ("原预倾", "current"),
                ("换向训练所选", "selected"),
                ("直接固定在所选角度", "ideal"),
            ]
        ):
            vals = []
            for k in groups:
                dest = k + "@diameter"
                if source == "ideal":
                    code = "/".join(map(str, grid[k]["best_counts"])) + "/fixed"
                    v = data["ideal"][dest][code]
                else:
                    a = chosen[k]["selected"][1] if source == "selected" else "current"
                    v = data["reversal"][dest][source + "/" + a]
                vals.append(v[backend]["mean_s"])
            ax.bar(
                np.arange(4) + (col - 1) * 0.25,
                vals,
                width=0.24,
                label=name,
                color=colors[col],
            )
        ax.set(
            xticks=np.arange(4),
            xticklabels=labels,
            ylim=(0, 2.05),
            ylabel="平均留球（秒）",
            title=("CPU MuJoCo" if j == 0 else "GPU MJWarp") + " · 球径标定的侧视起点",
        )
        if j == 1:
            ax.legend(fontsize=8, frameon=False, loc="upper right")
    for ax in axs.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.13)
    fig.savefig(out / "measured-roll-and-retention.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
