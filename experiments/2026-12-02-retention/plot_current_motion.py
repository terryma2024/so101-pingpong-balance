"""Plot camera and qualified-model trajectories from the exported clock-aligned tracks."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = Path(__file__).resolve().parent / "evaluation/wrist-policy/current-motion6"
tracks = json.loads((out / "tracks.json").read_bytes())
plt.rcParams.update(
    {"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False, "font.size": 9}
)
fig, axes = plt.subplots(2, 5, figsize=(14, 5.6), sharex=True, sharey=True)
for ax, (name, data) in zip(axes.flat, tracks.items(), strict=True):
    t = np.asarray(data["time_s"])
    for key, color, style, title in (
        ("camera", "#152d40", "-", "腕视实测"),
        ("qualified", "#da772c", "--", "联合筛选曲面"),
        ("baseline", "#276f77", ":", "原模型"),
    ):
        delta = np.array(data[key]) - data["origin"]
        ax.plot(
            t,
            np.linalg.norm(delta, axis=1),
            style,
            color=color,
            label=title,
            linewidth=1.8,
        )
    if data["command_stop_s"] < 1.5:
        ax.axvspan(data["command_stop_s"], 1.5, color="0.9", zorder=-1)
    ax.axvline(0, color="0.65", lw=0.8)
    ax.set_title(
        name.removeprefix("nov30-").removesuffix("-real"), loc="left", fontsize=10
    )
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-1.2, 47)
    ax.set_xticks([-0.5, 0, 0.5, 1.0, 1.5])
    ax.grid(axis="y", alpha=0.20)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle(
    "按真机编码器轨迹驱动 MuJoCo 后，球移动了多远？", x=0.065, ha="left", fontsize=16
)
fig.supxlabel("相对腕动开始的时间（秒）", y=0.06)
fig.supylabel("距初始球位的距离（毫米）", x=0.02)
fig.legend(
    *axes.flat[0].get_legend_handles_labels(),
    loc="upper right",
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.985, 0.985),
)
fig.text(
    0.065,
    0.015,
    "前三格用于选择物理参数，其余七格用于复核。灰底为该段原控制程序停令后的录像。",
    color="0.3",
)
fig.subplots_adjust(
    left=0.065, right=0.985, bottom=0.17, top=0.84, wspace=0.17, hspace=0.45
)
fig.savefig(out / "driven-tracks.png", dpi=130)
