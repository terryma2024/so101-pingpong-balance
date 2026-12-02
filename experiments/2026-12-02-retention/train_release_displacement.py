"""Fit an early lateral correction after displacement exceeds noise in real stationary wrist recordings."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_projected_roll import generic
from train_return_axis import hard, read
from train_visual_replan import PRIOR, TRAIN

from sim.retention_env import DATA


def noise_limit():
    maxima = []
    for name in ("nov30-right-return-real", "nov30-direct-right-real"):
        with np.load(DATA / (name + ".npz")) as z:
            take = z["phase"] == "baseline"
            t, xy = z["frame_host_s"][take], z["xy_mm"][take]
        fresh = np.r_[True, np.diff(t) > 0] & np.isfinite(xy).all(axis=1)
        t, xy = t[fresh], xy[fresh]
        for i in np.flatnonzero(t <= t[-1] - 0.28):
            end = np.searchsorted(t, t[i] + 0.28)
            maxima.append(np.max(np.abs(xy[i:end] - xy[i]), axis=0))
    return np.max(maxima, axis=0).tolist()


def main(out, workers):
    base = read(PRIOR)
    limits = noise_limit()
    threshold = float(np.ceil(limits[0] * 10) / 10)
    pool = {"base": base}
    for length, cmd in product(
        (6, 16),
        ((0, 1), (1, 0), (0, -1), (-1, 0), (-1, 1), (1, -1), (0, 0.5), (0.5, 0)),
    ):
        cfg = {"right_mm": threshold, "duration_ticks": length, "left_right": list(cmd)}
        pool[f"{length}/{cmd[0]}/{cmd[1]}"] = dict(base, release_displacement=cfg)
    save(out / "onset-policies.json", pool)
    shortlist = {}

    def scores(rows):
        return {
            k: {
                "mean_s": float(
                    np.mean([r["time_s"] for r in rows if r["policy"] == k])
                ),
                "latches": sum(r["latched_low"] for r in rows if r["policy"] == k),
            }
            for k in dict.fromkeys(r["policy"] for r in rows)
        }

    for seed in TRAIN:
        rows = generic(hard(seed + 7057, 84, 6), list(pool.items()), workers)
        write_rows(out / f"onset-train-{seed}.jsonl.gz", rows)
        fit = scores(rows)
        shortlist[seed] = [
            "base",
            *sorted(
                (k for k in fit if k != "base" and not fit[k]["latches"]),
                key=lambda k: fit[k]["mean_s"],
                reverse=True,
            )[:3],
        ]
    keys = list(
        dict.fromkeys(k for candidates in shortlist.values() for k in candidates)
    )
    scoresets = []
    for seed in (879673, 189821):
        rows = generic(hard(seed, 72, 10), [(k, pool[k]) for k in keys], workers)
        write_rows(out / f"onset-select-{seed}.jsonl.gz", rows)
        scoresets.append(scores(rows))
    choices = {}
    for seed, candidates in shortlist.items():
        eligible = [
            k for k in candidates if all(s[k]["latches"] == 0 for s in scoresets)
        ]

        def rank(k):
            delta = [s[k]["mean_s"] - s["base"]["mean_s"] for s in scoresets]
            return np.mean(delta) + 0.5 * min(delta)

        choices[seed] = max(eligible, key=rank) if eligible else None
    save(
        out / "onset-selection.json",
        {
            "measured_max_mm": limits,
            "shortlist": shortlist,
            "validation": scoresets,
            "chosen": choices,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    main(a.out, a.workers)
