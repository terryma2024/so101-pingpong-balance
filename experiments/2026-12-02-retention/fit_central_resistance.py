"""Test spatially varying rolling resistance near the observed launches with unchanged outer contact."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import check_moving_paths as replay
import fit_interior_tilt as still
import numpy as np
from fit_outline_paths import check_models
from fit_rest_return import PRIOR, metrics, prepare, records
from rolling_video import LIFTED
from settled_roll_study import write_rows
from train_camera_feedback import save


def initialize(tracks):
    global TRACKS
    still.init()
    TRACKS = tracks


def jobs(tracks, model, patch):
    return [
        (c, model, "central", 0, dict(r, slip_patch=patch)) for c, r in tracks.values()
    ]


def score(job, row):
    r = job[-1]
    m = metrics(row, r)
    time = row["duration"]
    if r["bounds"]:
        lo, hi = r["bounds"]
        miss = max(0, lo - time, time - hi) + int(not row["fell"])
    else:
        miss = max(0, r["times"][-1] - time)
    return (
        2 * m["rest"]
        + m["drive"]
        + m["return"]
        + 0.65 * m["approach"]
        + 0.4 * m["late"]
        + 9 * miss
    )


def trial(args):
    p, patch = args
    jj = jobs(TRACKS, p, patch)
    return [score(j, replay.cpu(j, prepare)) for j in jj]


def rank(v):
    return np.mean(v) + 0.5 * np.max(v)


def main(out, workers):
    tracks = records()
    fit = json.loads((PRIOR / "observed-grade-fit.json").read_bytes())
    rng = np.random.default_rng(594081)
    pool_ids = fit["accepted"]
    pop = [(k, None) for k in pool_ids]
    for i in range(500):
        old = pool_ids[i % len(pool_ids)]
        x, y = rng.uniform([-12, -10], [14, 13])
        width = rng.uniform(4, 28)
        pop.append((old, [x, y, width, 1.0, float(10 ** rng.uniform(-1.85, -0.07))]))
    with ProcessPoolExecutor(
        workers, initializer=initialize, initargs=(tracks,)
    ) as executor:
        scores = list(
            executor.map(
                trial, [(fit["models"][k], patch) for k, patch in pop], chunksize=4
            )
        )
    best = np.argsort([rank(v) for v in scores])[:24].tolist()
    ids = list(dict.fromkeys([0, *best]))
    rows = []
    dual = {}
    still.init()
    jj = [j for i in ids for j in jobs(tracks, fit["models"][pop[i][0]], pop[i][1])]
    gpu = replay.gpu(jj, prepare)
    for j, i, b in zip(jj, np.repeat(ids, len(tracks)), gpu, strict=True):
        a = replay.cpu(j, prepare)
        for v in (a, b):
            v["segments"] = metrics(v, j[-1])
        rows.append({"name": j[0]["name"], "id": int(i), "cpu": a, "gpu": b})
        dual.setdefault(int(i), []).extend([score(j, a), score(j, b)])
    write_rows(out / "central-paths.jsonl.gz", rows)
    archive = json.loads((PRIOR / "observed-grade-records.json").read_bytes())
    omega = json.loads((out / "ink-audit.json").read_bytes())[LIFTED][
        "all_pairs_omega_local"
    ]
    ordered = sorted(dual, key=lambda i: rank(dual[i]))
    top = list(dict.fromkeys([0, *ordered[:5]]))
    passed = {}
    for i in top:
        k, patch = pop[i]
        calibrated = {n: dict(r, slip_patch=patch) for n, r in archive.items()}
        gates, _, _, _ = check_models(
            calibrated, {k: fit["models"][k]}, [k], omega, workers
        )
        passed[i] = gates[k]
    allowed = [i for i in top if all(passed[i].values())]
    save(
        out / "central-fit.json",
        {
            "seed": 594081,
            "candidates": pop,
            "cpu_scores": scores,
            "dual": dual,
            "archive": passed,
            "best": ordered[0],
            "selected": min(allowed, key=lambda i: rank(dual[i])) if allowed else None,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", default=14, type=int)
    a = p.parse_args()
    main(a.out, a.workers)
