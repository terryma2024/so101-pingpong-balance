"""Plot recorded tipward motion and forecasts on the withheld repeat, after velocity fitting."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(out):
    clips = json.loads((out.parent / "cross-profile6/clips.json").read_bytes())
    folds = json.loads((out / "rounded-fit.json").read_bytes())["tip-low"]["folds"]
    with gzip.open(out / "rounded-tracks.jsonl.gz", "rt") as f:
        rows = [r for r in map(json.loads, f) if r["profile"] == "tip-low"]
    with gzip.open(out / "mobile-tip-tracks.jsonl.gz", "rt") as f:
        mobile = list(map(json.loads, f))
    selected = json.loads((out / "mobile-tip-selection.json").read_bytes())
    plt.rcParams.update(
        {"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False}
    )
    fig, axes = plt.subplots(
        1, 2, figsize=(9, 3.5), constrained_layout=True, sharey=True
    )
    for ax, c in zip(
        axes, [c for c in clips if c["measured_profile"] == "tip-low"], strict=True
    ):
        t = np.array(c["time_s"])[2:]
        t -= t[0]
        y = np.array(c["xy_mm"])[2:, 1]
        y -= y[0]
        other = next(k for k in folds if k["train_repeat"] != c["repeat"])
        fold = selected[str(3 - c["repeat"])]
        mobile_subset = [r for r in mobile if r["regime"] == fold["regime"]]
        for series, key, color, title in [
            (rows, "0,0,0", "#577691", "尺测曲面"),
            (rows, other["selected"], "#cb6938", "校正曲面"),
            (mobile_subset, fold["shape"], "#20856d", "校正曲面与滚阻"),
        ]:
            ys = np.array(
                [
                    np.array(r["positions"])[2:, 1]
                    for r in series
                    if r["key"] == key and r["repeat"] == c["repeat"]
                ]
            )
            ys -= ys[:, 0, None]
            ax.fill_between(t, ys.min(axis=0), ys.max(axis=0), color=color, alpha=0.18)
            ax.plot(t, ys.mean(axis=0), color=color, label=title, lw=2)
        ax.plot(t, y, "o-", color="#182c27", label="实测球心", ms=3.5)
        ax.set(
            title=f"尖低摆位 · 第 {c['repeat']} 次放球",
            xlabel="第三张清晰腕视画面之后（秒）",
        )
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("朝扇尖的位移（毫米）")
    axes[0].legend(frameon=False, fontsize=9)
    fig.savefig(out / "tip-tracks.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
