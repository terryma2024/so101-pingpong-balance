"""Estimate release-specific slope from an early video prefix, score only later frames."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from fit_interior_tilt import LIFTED, RIGHT, SIDE, collect, records
from settled_roll_study import write_rows
from train_camera_feedback import save


def metrics(row, rec, prefix, backend):
    t = np.array([0, *rec["times"]])
    actual = np.array([rec["pos"], *rec["xy"]])
    traj = row[backend]
    err = np.linalg.norm(np.array(traj["prediction"]) - actual, axis=1)
    err[t > traj["duration"]] = 120
    early = (t > 0) & (t <= prefix)
    return [
        float(np.sqrt(np.mean(err[early] ** 2))),
        float(np.sqrt(np.mean(err[t > prefix] ** 2))),
    ]


def main(out, workers):
    selection = json.loads((out / "selection.json").read_bytes())
    base = json.loads((out / "models.json").read_bytes())[selection["selected"][0]]
    rec = records()
    models = {}
    for ix, iy in itertools.product(range(-3, 4), repeat=2):
        p = base.copy()
        p[4] += 0.35 * ix
        p[5] += 0.35 * iy
        models[f"{ix}/{iy}"] = p
    names = (RIGHT, LIFTED, SIDE)
    rows = collect(
        [(i, n, s) for i in models for n in names for s in (0, 1)], rec, models, workers
    )
    write_rows(out / "grade-paths.jsonl.gz", rows)
    results = []
    for n, prefix in itertools.product(names, (0.25, 0.45)):
        table = {}
        for i in models:
            matches = [r for r in rows if r["id"] == i and r["record"] == n]
            # One placement correction shared across both spin assumptions and both backends.
            table[i] = np.mean(
                [
                    metrics(r, rec[n], prefix, b)
                    for r in matches
                    for b in ("cpu", "gpu")
                ],
                axis=0,
            ).tolist()
        best = min(table, key=lambda i: table[i][0])
        # For the comparison of later frames, extrapolate from the last three observed frames.
        times = np.array([0, *rec[n]["times"]])
        xy = np.array([rec[n]["pos"], *rec[n]["xy"]])
        past = np.flatnonzero(times <= prefix)[-3:]
        t0 = times[past[-1]]
        vel = np.polyfit(times[past] - t0, xy[past], 1)[0]
        future = times > prefix
        pred = xy[past[-1]] + (times[future] - t0)[:, None] * vel
        linear = float(np.sqrt(np.mean(np.sum((pred - xy[future]) ** 2, axis=1))))
        matched = [r for r in rows if r["id"] == best and r["record"] == n]
        fall = {b: [r[b]["duration"] for r in matched] for b in ("cpu", "gpu")}
        results.append(
            {
                "record": n,
                "prefix": prefix,
                "last_used_s": t0,
                "selected": best,
                "grade_xy_deg": models[best][4:6],
                "base": table["0/0"],
                "conditioned": table[best],
                "linear_future": linear,
                "duration_s": fall,
                "grid_scores": table,
            }
        )
    save(
        out / "grade-forecast.json",
        {"parent": selection["selected"][0], "models": models, "results": results},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    main(a.out, a.workers)
