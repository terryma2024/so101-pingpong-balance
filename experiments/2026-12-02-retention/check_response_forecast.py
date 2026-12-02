"""From a recorded current encoder reading, predict whether the next wrist commands move pitch by two counts."""

import argparse
from pathlib import Path

import numpy as np
from fit_loaded_response import HELD, TRAIN, data, intervals
from qualify_wrists import step
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_return_axis import read


def forecast(name, p, lag):
    t, g, y = data(name)
    p = np.asarray(p, dtype=float).copy()
    p[0] = max(p[0], g[0] - y[0] + 1)
    p[1] = max(p[1], 1 - g[0] + y[0])
    dt, goals, sample = intervals(t, g, lag)
    e = plateau = float(y[0])
    history = [plateau]
    for d, target in zip(dt, goals, strict=True):
        e, plateau = step(e, plateau, target, d, p)
        history.append(plateau)
    out = []
    for h in (0.2, 0.5):
        prior = -1
        for i in np.flatnonzero(t >= 0):
            end = np.searchsorted(t, t[i] + h)
            if end >= len(t) or t[i] - t[prior] < 0.12 and prior >= 0:
                continue
            past = np.searchsorted(t, t[i] - 0.14)
            if not np.ptp(g[past : end + 1]) and not np.ptp(y[past : i + 1]):
                continue
            prior = i
            # Both estimators receive the readback at the origin and identical logged future commands.
            plate = np.array([y[i], history[sample[i]]], float)
            enc = np.full(2, float(y[i]))
            for k in range(sample[i], sample[end]):
                enc, plate = step(enc, plate, goals[k], dt[k], p)
            out.append(
                {
                    "source": name,
                    "at": float(t[i]),
                    "horizon": h,
                    "dt": float(t[end] - t[i]),
                    "goal_delta": int(g[end] - g[i]),
                    "actual": int(y[end] - y[i]),
                    "reset": int(np.rint(enc[0]) - y[i]),
                    "history": int(np.rint(enc[1]) - y[i]),
                }
            )
    return out


def metrics(rs, state):
    observed = np.array([r["actual"] for r in rs])
    predicted = np.array([r[state] for r in rs])
    moved = abs(observed) >= 2
    active = abs(predicted) >= 2
    return {
        "windows": len(rs),
        "observed_motion": int(moved.sum()),
        "mae_counts": float(np.mean(abs(predicted - observed))),
        "correct_direction": int(
            np.sum(moved & active & (np.sign(predicted) == np.sign(observed)))
        ),
        "false_motion": int(np.sum(~moved & active)),
        "missed_motion": int(np.sum(moved & ~active)),
    }


def main(out):
    models = read(out / "pitch-response.json")["models"]
    rows = []
    for label, (p, d) in models.items():
        for name in (*TRAIN, *HELD):
            rows.extend(dict(r, model=label) for r in forecast(name, p, d))
    result = {}
    for split, records in (("train", TRAIN), ("held", HELD)):
        for hz in (0.2, 0.5):
            for label in models:
                rs = [
                    r
                    for r in rows
                    if r["source"] in records
                    and r["horizon"] == hz
                    and r["model"] == label
                ]
                for state in ("reset", "history"):
                    result[f"{split}/{hz}/{label}/{state}"] = metrics(rs, state)
    save(out / "pitch-forecast.json", result)
    write_rows(out / "pitch-forecast-windows.jsonl.gz", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args().out)
