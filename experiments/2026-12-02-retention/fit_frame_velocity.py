"""Choose an observable short-window velocity estimator from moving wrist-camera tracks."""

import argparse
import itertools
from pathlib import Path

import numpy as np
from current_motion_fit import TRAIN
from train_camera_feedback import save

from sim.retention_env import DATA
from sim.retention_forecast import fit_velocity


def main(out):
    bank = list(itertools.product(range(2, 7), (0.5, 0.75, 1.0)))
    scores = {}
    for path in sorted(DATA.glob("nov30-*-real.npz")):
        with np.load(path) as z:
            f = z["frame_host_s"] - z["action_start_host_s"]
            xy = z["xy_mm"]
            take = (
                np.isfinite(xy).all(axis=1)
                & np.r_[True, np.diff(f) > 0]
                & (f >= 0)
                & (f <= 1.5)
            )
            f, xy = f[take], xy[take]
        if len(f) < 10 or np.max(np.diff(f)) > 0.15:
            raise ValueError("sparse camera recording")
        forecasts = [[] for _ in bank]
        zero = []
        long = []
        for j in range(1, len(f)):
            for horizon in (0.15, 0.30, 0.45):
                if f[j] + horizon > f[-1]:
                    continue
                delta = (
                    np.array([np.interp(f[j] + horizon, f, a) for a in xy.T]) - xy[j]
                )
                zero.append(np.linalg.norm(delta))
                keep = (f <= f[j]) & (f >= f[j] - 0.24)
                v = (
                    fit_velocity(f[keep], xy[keep], 1.0)
                    if keep.sum() >= 3 and np.ptp(f[keep]) >= 0.12
                    else np.zeros(2)
                )
                long.append(np.linalg.norm(horizon * v - delta))
                for dest, (w, shrink) in zip(forecasts, bank, strict=True):
                    window = slice(max(0, j - w + 1), j + 1)
                    speed = fit_velocity(f[window], xy[window], shrink)
                    dest.append(np.linalg.norm(horizon * speed - delta))
        scores[path.stem] = {
            "n": len(zero),
            "no_motion": float(np.mean(zero)),
            "standard": float(np.mean(long)),
            "candidates": np.mean(forecasts, axis=1).tolist(),
        }
    selected = int(np.argmin(np.mean([scores[n]["candidates"] for n in TRAIN], axis=0)))
    save(
        out / "velocity.json",
        {
            "grid": bank,
            "window": bank[selected][0],
            "shrink": bank[selected][1],
            "selected": selected,
            "training": TRAIN,
            "recordings": scores,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
