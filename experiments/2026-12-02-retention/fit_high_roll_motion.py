"""Measure high-register roll reversals and verify a time-resolved motor fit across real recordings."""

import argparse
import hashlib
from itertools import product
from pathlib import Path

import numpy as np
from fit_loaded_response import mask, replay
from train_camera_feedback import save

from sim.retention_env import DATA, calibration

TRAIN = (
    "mid-excursion-empty",
    "nov30-handle-paired-empty",
    "nov30-direct-extended-real",
)
HELD = (
    "stable-hold-approach",
    "nov30-continuous-right-real",
    "nov30-handle-adjacent-real",
    "nov30-finish-real",
)


def record(name):
    f = DATA / (name + ".npz")
    with np.load(f) as z:
        g = z["goal"]
        y = z["present"] if "present" in z else z["encoder"]
        if g.ndim == 2:
            g, y = g[:, 0], y[:, 0]
        t = z["t"] if "t" in z else z["host_s"]
    assert np.all(np.diff(t) > 0)
    ix = np.where(np.diff(g) != 0)[0]
    start = max(0, int(ix[0]) - 5)
    stop = int(np.searchsorted(t, t[ix[-1] + 1] + 0.65))
    return (t[start:stop] - t[start], g[start:stop], y[start:stop]), hashlib.sha256(
        f.read_bytes()
    ).hexdigest()


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    data = {k: record(k) for k in (*TRAIN, *HELD)}
    params = np.array(
        [
            v
            for v in product(
                (8, 10, 12, 14),
                (8, 10, 12, 14),
                (4, 5, 6, 7),
                (5, 6, 7, 8),
                (0.25, 0.35, 0.45, 0.6, 0.8),
            )
            if v[0] > v[2] and v[1] > v[3]
        ],
        dtype=float,
    ).T
    old = calibration()[0][:, 0]
    fits = []
    for delay in range(3):
        errors = []
        for k in TRAIN:
            r = data[k][0]
            keep = mask(r)
            d = np.rint(replay(r, params, delay))[keep] - r[2][keep, None]
            errors.append(np.sqrt(np.mean(d**2, axis=0)))
        total = np.mean(errors, axis=0)
        j = int(np.argmin(total))
        fits.append((float(total[j]), delay, params[:, j]))
    _, delay, p = min(fits, key=lambda f: f[0])
    stats = {}
    for k, (r, digest) in data.items():
        t, g, y = r
        cases = {}
        for label, q, lag in [("prior", old, 0), ("refit", p, delay)]:
            yp = np.rint(replay(r, q, lag)).astype(int)
            cases[label] = {
                "rmse": float(np.sqrt(np.mean((yp[mask(r)] - y[mask(r)]) ** 2))),
                "prediction": yp.tolist(),
            }
        jj = np.flatnonzero(abs(y - y[0]) >= 1)
        stats[k] = {
            "train": k in TRAIN,
            "sha256": digest,
            "t": t.tolist(),
            "goal": g.tolist(),
            "encoder": y.tolist(),
            "first_count_s": float(t[jj[0]]) if len(jj) else None,
            "models": cases,
        }
    result = {
        "train": TRAIN,
        "held": HELD,
        "prior": old.tolist(),
        "refit": p.tolist(),
        "delay": delay,
        "mean_held_rmse": {
            n: float(np.mean([stats[k]["models"][n]["rmse"] for k in HELD]))
            for n in ("prior", "refit")
        },
        "records": stats,
    }
    save(out / "high-roll-records.json", result)
    print(p, delay, result["mean_held_rmse"])


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out", type=Path, required=True)
    main(a.parse_args().out)
