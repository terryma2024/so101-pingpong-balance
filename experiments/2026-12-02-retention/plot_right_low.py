"""Plot measured and simulated short motion beside fixed-policy sensitivity."""

import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent / "evaluation/wrist-policy"
motion = json.loads(gzip.decompress((root / "right-low-ruler.json.gz").read_bytes()))
rows = [
    json.loads(line)
    for line in gzip.decompress(
        (root / "right-low-sensitivity.jsonl.gz").read_bytes()
    ).splitlines()
]
plt.rcParams.update(
    {
        "font.family": "Noto Sans CJK JP",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 11,
        "axes.unicode_minus": False,
    }
)
fig, (left, right) = plt.subplots(1, 2, figsize=(10.7, 4.2), constrained_layout=True)
colors = ["#176272", "#a54626"]
factors = [0.5, 0.75, 1, 1.25, 1.5]
for clip, color, label in zip(
    sorted({r["clip"] for r in motion}), colors, ("松手 1", "松手 2")
):
    selected = [
        r
        for r in motion
        if r["clip"] == clip and r["profile"] == "right-low" and r["fit_frames"] == 3
    ]
    dist = [
        [r["sim_delta_mm"][0] for r in selected if r["relief_scale"] == x]
        for x in factors
    ]
    med = np.median(dist, axis=1)
    left.plot(factors, med, "o-", color=color, label=label + " 仿真")
    left.fill_between(
        factors, np.min(dist, axis=1), np.max(dist, axis=1), color=color, alpha=0.12
    )
    left.axhline(
        selected[0]["real_delta_mm"][0],
        ls="--",
        lw=1.4,
        color=color,
        label=label + " 实测",
    )
left.set(title="前三帧估速后 0.15 秒的向右位移", ylabel="向右位移（毫米）")
for name, color, label in (
    ("v5", colors[0], "第五版策略"),
    ("fixed", "#5b6770", "固定持位"),
):
    y = [
        sum(
            r["time_s"] == 60 and not r["latched_low"]
            for r in rows
            if r["policy"] == name
            and r["group"] == "combined"
            and r["moving"]
            and r["relief_factor"] == x
            and r["chord"] == 0
        )
        for x in factors
    ]
    right.plot(factors, y, "o-", color=color, label=label)
right.set(
    title="同一批右低联合困难带速释放",
    ylabel="留满 60 秒的次数（共 18 次）",
    ylim=(0, 18),
    yticks=[0, 3, 6, 9, 12, 15, 18],
)
for ax in (left, right):
    ax.grid(axis="y", alpha=0.18)
    ax.set_xticks(factors)
    ax.set_xlabel("中央测点相对整体坡面的高度残差倍率")
    ax.legend(
        loc="upper left" if ax is left else "upper right",
        frameon=False,
        fontsize=9,
        ncol=2 if ax is left else 1,
    )
fig.savefig(root / "right-low-sensitivity.png", dpi=160)
