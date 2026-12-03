"""Fit the high-to-low empty-pitch return on recorded sweeps and hold out whole repetitions."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from fit_loaded_response import intervals
from preposition_pitch_fit import traces
from train_camera_feedback import save
from train_return_axis import read


def segments():
    for source, name, t, g, y in traces():
        if source != "nov30-pitch-travel-empty":
            continue
        plateau = int(np.argmax(g))
        first = next(k for k in range(plateau + 1, len(g)) if g[k] < g[k - 1])
        minpos = first + int(np.argmin(g[first:]))
        begin = first - 4
        end = min(len(t), int(np.searchsorted(t, t[minpos] + 1)))
        assert np.ptp(y[begin:first]) <= 1 and np.min(y[begin:first]) >= 2352
        yield name, (t[begin:end] - t[first], g[begin:end], y[begin:end])


def predict(record, matrix, delay):
    t, g, y = record
    dt, goals, ix = intervals(t, g, delay)
    neg, slack, rate, follow = matrix.T
    enc = np.full(len(matrix), y[0], dtype=float)
    target = enc.copy()
    rows = [enc]
    for step, goal in zip(dt, goals, strict=True):
        gap = goal - target
        falling = (target - enc < -follow) & (gap < -slack)
        target = np.where((gap <= -neg) | falling, goal + slack, target)
        enc = enc + (1 - (1 - rate) ** (30 * step)) * (target - enc)
        rows.append(enc)
    return np.stack(rows)[ix]


def main(out):
    records = dict(segments())
    fit = read(out.parent / "preposition/empty-pitch-fit.json")["parameters"]
    prior = np.array([[fit[1], fit[3], fit[4], 1000]])
    grid = np.array(
        [
            x
            for x in product(
                range(27, 38),
                range(24, 32),
                (0.25, 0.4, 0.55, 0.7, 0.85),
                (0.25, 0.5, 1.0, 1.5, 2.0, 1000),
            )
            if x[0] > x[1]
        ]
    )
    picked = []
    train = ("1", "3", "5")
    for delay in (0, 1, 2):
        loss = []
        for k in train:
            y = records[k][2]
            error = np.rint(predict(records[k], grid, delay)) - y[:, None]
            loss.append(np.mean(error**2, axis=0) + 0.5 * error[-1] ** 2)
        scores = np.mean(loss, axis=0)
        for continuation in (False, True):
            ids = np.flatnonzero((grid[:, -1] < 1000) == continuation)
            j = ids[np.argmin(scores[ids])]
            picked.append((scores[j], delay, grid[j], continuation))
    options = {"prior": (2, prior[0])}
    for name, cont in (("refit", False), ("follow", True)):
        _, delay, param, _ = min(
            (x for x in picked if x[-1] == cont), key=lambda x: x[0]
        )
        options[name] = (delay, param)
    result = {}
    for name, (delay, p) in options.items():
        metrics = {}
        for k, rec in records.items():
            pred = predict(rec, p[None, :], delay)[:, 0]
            error = np.rint(pred) - rec[2]
            metrics[k] = {
                "train": k in train,
                "rmse": float(np.sqrt(np.mean(error**2))),
                "end_error": int(error[-1]),
                "initial": int(rec[2][0]),
                "low": int(np.min(rec[2])),
                "minimum_goal": int(np.min(rec[1])),
                "end_goal": int(rec[1][-1]),
                "end": int(rec[2][-1]),
                "time": rec[0].tolist(),
                "goals": rec[1].tolist(),
                "encoder": rec[2].tolist(),
                "prediction": pred.tolist(),
            }
        held = [v for v in metrics.values() if not v["train"]]
        result[name] = {
            "delay": delay,
            "parameters": p.tolist(),
            "held_rmse": float(np.mean([v["rmse"] for v in held])),
            "held_final_mae": float(np.mean([abs(v["end_error"]) for v in held])),
            "records": metrics,
        }
    save(out / "high-pitch-return.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
