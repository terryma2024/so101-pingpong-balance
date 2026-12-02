"""Fit loaded pitch stroke across recorded starts and stress-test the primary feedback."""

import argparse
import gzip
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from fit_rolling_paths import LIFTED, PREVIOUS
from qualify_wrists import step
from recorded_takeover import init_worker, replay
from train_camera_feedback import save
from train_rolling_feedback import SEEDS

from sim.retention_env import DATA
from sim.retention_pulse import LOADED_PULSE


def recordings():
    names = (
        "nov30-middle-visual-real",
        "nov30-countergrade-real",
        "nov30-finish-real",
        "nov30-handle-adjacent-real",
    )
    result = []
    for name in names:
        with np.load(DATA / f"{name}.npz") as z:
            t = z["host_s"] - z["action_start_host_s"]
            g, y = z["pitch_goal"], z["pitch_present"]
        low = (t >= 0) & (g < 2314)
        for i in np.flatnonzero(low & ~np.r_[False, low[:-1]]):
            if np.ptp(y[i - 3 : i]):
                continue
            end = i + int(np.argmax(~low[i:]))
            before = i - 1
            stop = min(end + 6, len(t))
            result.append(
                {
                    "name": name,
                    "time": float(t[i]),
                    "t": (t[before:stop] - t[before]).tolist(),
                    "g": g[before:stop].tolist(),
                    "y": y[before:stop].tolist(),
                }
            )
    return result


def response(tr, bank):
    ng, sn, rate, lag, transfer = np.array(bank).T
    initial = tr["y"][0]
    # At a changed starting count, the same absolute register waveform can have a
    # different travel. Estimate absolute, half and full reference shifts jointly.
    shift = (initial - 2344) * transfer
    pars = np.array(
        [np.full(len(ng), 2.0), ng + shift, np.zeros(len(ng)), sn + shift, rate]
    )
    pos = plateau = np.full(len(ng), float(initial))
    predicted = [pos]
    for j, dt in enumerate(np.diff(tr["t"]), start=1):
        goal = np.asarray(tr["g"])[np.maximum(0, j - lag.astype(int))]
        pos, plateau = step(pos, plateau, goal, dt, pars)
        predicted.append(pos)
    return np.array(predicted).T


def simulate(task):
    args, params = task
    return replay(args, condition_deadband=True, pitch_parameters=params)


def main(out, workers):
    traces = recordings()
    bank = [
        p
        for p in itertools.product(
            range(31, 41),
            range(26, 36),
            (0.30, 0.45, 0.65, 0.85, 1.0),
            (0, 1, 2),
            (0.0, 0.5, 1.0),
        )
        if p[0] > p[1] and p[0] + 4 * p[4] > 34
    ]
    paths = [response(tr, bank) for tr in traces]
    errors = np.stack(
        [
            np.sqrt(np.mean((a - tr["y"]) ** 2, axis=1))
            for tr, a in zip(traces, paths, strict=True)
        ]
    )
    minima = np.stack(
        [
            np.abs(a.min(axis=1) - min(tr["y"]))
            for tr, a in zip(traces, paths, strict=True)
        ]
    )
    names = sorted({tr["name"] for tr in traces})
    per = np.stack(
        [
            np.mean(errors[[tr["name"] == name for tr in traces]], axis=0)
            for name in names
        ]
    )
    held = []
    for j, n in enumerate(names):
        k = int(np.argmin(np.delete(per, j, axis=0).mean(axis=0)))
        held.append({"name": n, "fit": bank[k], "rmse": per[j, k]})
    eligible = np.flatnonzero((errors.max(0) <= 1.5) & (minima.max(0) <= 2))
    if not len(eligible):
        raise ValueError("no pitch fits pass loaded records")
    trace = {
        "t": (np.arange(18) / 30).tolist(),
        "g": [2315, *LOADED_PULSE, *([2315] * 7)],
        "y": [2348],
    }
    pred = response(trace, bank)
    travel = 2348 - pred.min(axis=1)
    ordered = sorted(eligible, key=lambda k: travel[k])
    selected = [
        min(ordered, key=lambda k: (abs(travel[k] - value), per[:, k].mean()))
        for value in (
            travel[ordered[0]],
            np.median(travel[eligible]),
            travel[ordered[-1]],
        )
    ]
    fits = json.loads((out / "refined/fit.json").read_bytes())
    with gzip.open(out / "refined/sweep.json.gz") as f:
        rows = json.load(f)["candidates"]
    models = {
        r["id"]: r["physics"]
        for r in rows
        if r.get("fixed_pass")
        and all(r["fixed_pass"].values())
        and r["id"] not in fits["selected"]
    }
    (anchor,) = [
        c
        for c in json.loads((PREVIOUS / "takeover-states.json").read_bytes())
        if c["name"] == LIFTED
    ]
    ranks = {}
    for seed in SEEDS:
        h = json.loads((out / f"selection-{seed}.json").read_bytes())
        ranks[seed] = h["scores"][h["selected"]]
    primary = min(ranks, key=ranks.get)
    cfg = json.loads((out / f"guarded-{primary}.json").read_bytes())
    cases = []
    for k in eligible:
        ng, sn, rate, lag, transfer = bank[k]
        pars = [2.0, ng + 4 * transfer, 0.0, sn + 4 * transfer, rate]
        for m, p in models.items():
            for spin in (0.0, 1.0):
                for name, c in (
                    ("hold-register", None),
                    ("parent", None),
                    (str(primary), cfg),
                ):
                    cases.append(((anchor, p, m, spin, lag, name, c), pars))
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        result = list(pool.map(simulate, cases))
    for j, r in enumerate(result):
        r["pitch_fit"] = int(eligible[j // (len(models) * 6)])
    save(
        out / "loaded-stroke.json",
        {
            "traces": traces,
            "grid_count": len(bank),
            "accepted": len(eligible),
            "accepted_fits": [
                {
                    "id": int(k),
                    "parameters": bank[k],
                    "travel_counts": travel[k],
                    "rmse_counts": errors[:, k].tolist(),
                }
                for k in eligible
            ],
            "leave_one_recording_out": held,
            "selected": [
                {
                    "id": int(k),
                    "parameters": bank[k],
                    "travel_counts": travel[k],
                    "rmse_counts": errors[:, k].tolist(),
                    "predicted": pred[k].tolist(),
                }
                for k in selected
            ],
            "primary": primary,
            "interventions": result,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    main(args.out, args.workers)
