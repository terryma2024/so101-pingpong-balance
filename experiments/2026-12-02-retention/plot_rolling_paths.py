"""Plot measured lateral reversal and the selected six-record physics at the same camera times."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = Path(__file__).resolve().parent / "evaluation/wrist-policy/rolling-paths6"
d = json.loads((out / "refined/fit.json").read_bytes())
records = json.loads((out / "recordings.json").read_bytes())
tracks = d["tracks"][str(d["selected"][0])]
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False})
fig, axes = plt.subplots(2, 2, figsize=(9.6, 5.6), sharex="col", sharey="row")
for j, (name, title) in enumerate(
    (
        ("center-brake-push", "向右轻推"),
        ("nov30-lifted-pulse-real", "抬尖摆位的滚转脉冲"),
    )
):
    rec = records[name]
    t = np.array(rec["times"])
    for axis, (a, ylabel) in enumerate(
        zip(axes[:, j], ("向右位置（毫米）", "向扇尖位置（毫米）"), strict=True)
    ):
        a.plot(
            t,
            np.array(rec["xy"])[:, axis],
            ".-",
            color="#174c53",
            lw=1.8,
            ms=3,
            label="腕视实录",
        )
        for k, (ls, label) in enumerate((("--", "初始无自旋"), (":", "初始纯滚动"))):
            track = tracks[name][k]
            valid = t <= track["duration"]
            a.plot(
                t[valid],
                np.array(track["prediction_mm"])[valid, axis],
                ls,
                color=("#b65528", "#684e97")[k],
                lw=2,
                label=label,
            )
        a.grid(alpha=0.2)
        a.spines[["top", "right"]].set_visible(False)
        if not j:
            a.set_ylabel(ylabel)
        if not axis:
            a.set_title(title)
        else:
            a.set_xlabel("从复演起点经过的时间（秒）")
fig.legend(
    *axes[0, 0].get_legend_handles_labels(), ncol=3, frameon=False, loc="lower center"
)
fig.tight_layout(rect=[0, 0.075, 1, 1])
fig.savefig(out / "rolling-paths.png", dpi=140)
