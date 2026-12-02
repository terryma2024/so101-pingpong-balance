"""Compare stationary drift against the real quiet records, in addition to retention time."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path

import fit_interior_tilt as replay
import numpy as np
from qualify_contact import DATA
from train_camera_feedback import save

from sim.retention_mjwarp import WarpRelease


def peak(path, center):
    return float(np.linalg.norm(np.asarray(path) - center, axis=1).max())


def run(job):
    r, p = job
    replay.reset(r, p, 1)
    e = replay.ENV
    track = [r["pos"]]
    while True:
        _, _, fell, end, _ = e.step((0, 0))
        track.append(e.truth[-1].copy())
        if fell or end:
            break
    return peak(track, r["pos"])


def main(out, workers, fit=None):
    records = {n: r for n, r in replay.records().items() if "quiet_s" in r}
    actual = {}
    for n, r in records.items():
        if n == "pitch-passive-push":
            actual[n] = json.loads((DATA / (n + ".json")).read_bytes())[
                "max_distance_from_median_mm"
            ]
            continue
        meta = json.loads((DATA / "nov30-retention-shadow.json").read_bytes())[
            "recordings"
        ][n]
        lo, hi = meta["window_s"]
        with np.load(DATA / (n + ".npz")) as z:
            xy = z["wrist_mm"] if "wrist_mm" in z else z["wrist_xy_mm"]
            valid = (z["wrist_s"] >= lo) & (z["wrist_s"] <= hi) & np.isfinite(xy).all(1)
            actual[n] = peak(xy[valid], r["pos"])
    if fit:
        source = json.loads(fit.read_bytes())
        models = {i: source["models"][i] for i in source["accepted"]}
    else:
        sources = [
            json.loads((out / i).read_bytes())
            for i in ("launch.json", "breakaway-fit.json", "refinement.json")
        ]
        models = sources[0]["models"].copy()
        for source in sources[1:]:
            models.update({i: source["models"][i] for i in source["accepted"]})
    manifest = [(i, n) for i in models for n in records]
    jobs = [(records[n], models[i]) for i, n in manifest]
    with ProcessPoolExecutor(workers, initializer=replay.init) as pool:
        a = list(pool.map(run, jobs, chunksize=2))
    replay.init()
    b = []
    for j in range(0, len(jobs), 64):
        envs = []
        subset = jobs[j : j + 64]
        for r, p in subset:
            replay.reset(r, p, 1)
            e = copy(replay.ENV)
            e.m, e.d = copy(e.m), copy(e.d)
            envs.append(e)
        batch = WarpRelease(envs[0], 1, envs[1:])
        extremes = np.zeros(len(subset))
        while not batch.done.all():
            alive = np.flatnonzero(~batch.done)
            batch.step([(0, 0)] * len(subset), [False] * len(subset))
            for k in alive:
                delta = batch.worlds[k].truth[-1] - subset[k][0]["pos"]
                extremes[k] = max(extremes[k], np.linalg.norm(delta))
        b.extend(extremes.tolist())
    save(
        out / "stationary-drift.json",
        {
            "real_max_mm": actual,
            "max_mm": [
                {"model": i, "record": n, "cpu": x, "gpu": y}
                for (i, n), x, y in zip(manifest, a, b, strict=True)
            ],
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--fit", type=Path, help="Evaluate accepted models from this fit.")
    a = p.parse_args()
    main(a.out, a.workers, a.fit)
