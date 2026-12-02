"""Identify loaded pitch breakaway and timing from recorded commands, with entire command traces held out."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from qualify_wrists import DATA, step
from train_camera_feedback import save
from train_return_axis import read

TRAIN = (
    "nov30-middle-visual-real",
    "daylight-paired-real",
    "nov30-paired-hold-real",
    "nov30-continuous-right-real",
)
HELD = (
    "nov30-countergrade-real",
    "nov30-finish-real",
    "nov30-handle-adjacent-real",
    "paired-brake-real",
    "center-early-real",
    "center-step-real",
)


def data(name):
    with np.load(DATA / (name + ".npz")) as z:
        t = z["host_s"] - z["action_start_host_s"]
        keep = (t >= -0.50) & (t <= 8)
        t, g, y = t[keep], z["pitch_goal"][keep], z["pitch_present"][keep]
    if np.ptp(y[t < 0]) or np.ptp(g[t < 0]):
        raise ValueError(f"Expected initial stationary registers in {name}")
    return t, g, y


def intervals(t, g, delay):
    # A register read at t[k] reports the goal in effect for the preceding interval.
    switch = t[:-1][np.diff(g) != 0] + delay / 30
    marks = np.unique(np.r_[t, switch[(switch > t[0]) & (switch < t[-1])]])
    mids = (marks[:-1] + marks[1:]) / 2 - delay / 30
    return (
        np.diff(marks),
        g[np.searchsorted(t, mids).clip(0, len(t) - 1)],
        np.searchsorted(marks, t),
    )


def replay(record, p, delay):
    t, g, y = record
    dt, goals, samples = intervals(t, g, delay)
    p = np.asarray(p, dtype=float).copy()
    # Preserve the observed stationary start despite the nonzero register gap.
    p[0] = np.maximum(p[0], g[0] - y[0] + 1)
    p[1] = np.maximum(p[1], 1 - g[0] + y[0])
    enc = plateau = np.full(np.shape(p[0]), float(y[0]))
    out = [enc]
    for gap, target in zip(dt, goals, strict=True):
        enc, plateau = step(enc, plateau, target, gap, p)
        out.append(enc)
    return np.stack(out)[samples]


def mask(record):
    t, g, _ = record
    changes = t[1:][np.diff(g) != 0]
    if not len(changes):
        return t >= 0
    return (t >= changes[0] - 0.04) & (t <= changes[-1] + 0.6)


def loss(record, p, delay):
    keep = mask(record)
    y = record[2]
    diff = np.rint(replay(record, p, delay))[keep] - y[keep, None]
    return np.sqrt(np.mean(diff**2, axis=0))


def metrics(record, p, delay):
    t, _g, y = record
    pred = np.rint(replay(record, p, delay)).astype(int)

    def onset(v):
        ii = np.flatnonzero(np.abs(v - v[0]) >= 2)
        return float(t[ii[0]]) if len(ii) else None

    keep = mask(record)
    return {
        "rmse": float(np.mean((pred[keep] - y[keep]) ** 2) ** 0.5),
        "observed_onset": onset(y),
        "predicted_onset": onset(pred),
        "max_error": int(np.max(np.abs(y - pred))),
        "prediction": pred.tolist(),
    }


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    records = {k: data(k) for k in (*TRAIN, *HELD)}
    original = read(Path(__file__).with_name("wrist-refit.json"))["parameters"]["pitch"]
    grid = np.array(
        [
            p
            for p in product(
                (2, 3, 4, 5, 6, 7),
                (28, 30, 32, 34, 36, 38),
                (0, 1, 2, 3),
                (24, 26, 28, 29, 30, 32, 34),
                (0.25, 0.4, 0.55, 0.65, 0.8, 0.95),
            )
            if p[0] > p[2] and p[1] > p[3]
        ]
    ).T
    scores = {}
    for d in (0, 1, 2, 3):
        losses = np.array([loss(records[k], grid, d) for k in TRAIN])
        score = losses.mean(0) + 0.5 * losses.max(0)
        i = score.argmin()
        scores[d] = {"parameters": grid[:, i].tolist(), "objective": float(score[i])}
    d = min(scores, key=lambda k: scores[k]["objective"])
    models = {
        **{f"prior-{k}": (original, k) for k in (0, 1, 2)},
        "fitted": (scores[d]["parameters"], d),
    }
    evals = {
        k: {label: metrics(r, p, lag) for label, (p, lag) in models.items()}
        for k, r in records.items()
    }
    save(
        out / "pitch-response.json",
        {
            "train": TRAIN,
            "hold": HELD,
            "grid_per_delay": grid.shape[1],
            "per_delay": scores,
            "models": models,
            "records": {
                k: {
                    "seconds": r[0].tolist(),
                    "goal": r[1].tolist(),
                    "encoder": r[2].tolist(),
                    "metrics": evals[k],
                }
                for k, r in records.items()
            },
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    main(ap.parse_args().out)
