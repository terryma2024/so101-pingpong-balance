"""Replay recorded encoder motion and compare simulated balls with moving-plane side observations."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from functools import lru_cache
from pathlib import Path
from types import MethodType

import numpy as np
from fit_interior_tilt import score
from moving_anchors import DATA, EARLY, NAMES, PRIOR, case
from recorded_takeover import init_worker, prepare_takeover
from settled_roll_study import write_rows
from train_camera_feedback import save

from sim.retention_mjwarp import WarpRelease
from sim.train_retention_pulse import outcome


@lru_cache
def registers(name):
    with np.load(DATA / (name + ".npz")) as z:
        return z["host_s"] - z["action_start_host_s"], np.column_stack(
            [z["present"], z["pitch_present"]]
        )


def impose(world):
    def movement(w, goal):
        t, enc = registers(w.capture_source)
        now = w.capture_start + (w.tick + 1) / 30
        target = np.array([np.interp(now, t, col) for col in enc.T])
        return target - w.enc

    world._wrist_motion = MethodType(movement, world)


def setup(job):
    c, p, m, s, record = job
    e, _, _, _ = prepare_takeover(
        (c, p, m, s, 0, "trace", None),
        condition_deadband=True,
        horizon=record["horizon"],
    )
    e.capture_start = c["receipt_s"]
    e.capture_source = c["name"]
    return e


def summarize(r, path, duration, fell):
    a = score(r, path, duration, fell)
    xy = np.array(a["prediction"])
    gt = np.array([r["pos"], *r["xy"]])
    t = np.r_[0, r["times"]]
    mask = (t > 0) & (t <= min(duration, 0.7))
    a["early_rmse"] = (
        float(np.mean(np.sum((xy[mask] - gt[mask]) ** 2, axis=1)) ** 0.5)
        if mask.any()
        else None
    )
    a["end_error"] = (
        float(np.linalg.norm(xy[-1] - gt[-1])) if duration >= t[-1] - 1e-6 else None
    )
    return a


def cpu(job, initialize=setup, impose_motion=impose):
    e = initialize(job)
    impose_motion(e)
    c, _p, _m, _s, r = job
    path = [c["position"]]
    try:
        while True:
            _, _, fell, end, _ = e.step((0, 0))
            path.append(e.truth[-1].copy())
            if fell or end:
                break
        return summarize(r, path, e.fall_s if fell else e.horizon_s, bool(fell))
    finally:
        del e._wrist_motion


def gpu(jobs, initialize=setup, impose_motion=impose):
    src = []
    for job in jobs:
        e = copy(initialize(job))
        e.m, e.d = copy(e.m), copy(e.d)
        src.append(e)
    batch = WarpRelease(src[0], 1, src[1:])
    paths = [[j[0]["position"]] for j in jobs]
    for w in batch.worlds:
        impose_motion(w)
    while not batch.done.all():
        live = np.flatnonzero(~batch.done)
        batch.step([(0, 0)] * len(jobs), [False] * len(jobs))
        for k in live:
            paths[k].append(batch.worlds[k].truth[-1].copy())
    result = []
    for j, w, path in zip(jobs, batch.worlds, paths, strict=True):
        v = outcome(w)
        result.append(summarize(j[-1], path, v["time_s"], not v["censored"]))
    return result


def reference(out, n, c):
    data = json.loads((out / "moving-side.json").read_bytes())[n]["rows"]
    now = c["receipt_s"]
    rows = [r for r in data if r["t"] - 0.04 > now]
    times = [r["t"] - 0.04 - now for r in rows]
    with np.load(DATA / (n + ".npz")) as z:
        st = z["side_host_s"] - z["action_start_host_s"]
    bounds = (
        (np.array([st[193], st[196]]) - 0.04 - now).tolist() if n == EARLY else None
    )
    return {
        "pos": c["position"],
        "times": times,
        "xy": [r["xy"] for r in rows],
        "bounds": bounds,
        "horizon": (bounds[-1] + 1.5 if bounds else times[-1] + 0.04),
    }


def jobs_for(out, models, full):
    traces = json.loads((out / "moving-anchors.json").read_bytes())
    motor = json.loads((out / "moving-motor.json").read_bytes())["models"]
    jobs = []
    for n in NAMES:
        for row in traces[n]["anchors"]:
            if row["common"]["stage"] not in ([0, 3] if full else [0]):
                continue
            for launch in ["wrist3", "side"] if full else ["side"]:
                c = case(row, "following", "history", launch, 96173, motor)
                r = reference(out, n, c)
                for i, params in models.items():
                    p = params.copy()
                    p[4:6] = (np.array(p[4:6]) + c["grade_delta"]).tolist()
                    for s in [0, 1] if full else [1]:
                        jobs.append((c, p, i, s, r))
    return jobs


def collect(jobs, workers):
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        cp = list(pool.map(cpu, jobs, chunksize=3))
    init_worker()
    gp = []
    for j in range(0, len(jobs), 40):
        gp.extend(gpu(jobs[j : j + 40]))
    return [
        {
            "name": c["name"],
            "stage": c["stage"],
            "model": m,
            "spin": s,
            "launch": c["launch_source"],
            "cpu": a,
            "gpu": b,
        }
        for (c, _, m, s, _), a, b in zip(jobs, cp, gp, strict=True)
    ]


def main(out, workers):
    fit = json.loads((PRIOR / "observed-grade-fit.json").read_bytes())
    models = {i: fit["models"][i] for i in fit["accepted"]}
    jobs = jobs_for(out, models, True)
    rs = collect(jobs, workers)
    write_rows(out / "historical-paths.jsonl.gz", rs)
    save(
        out / "historical-inputs.json",
        {
            c["name"] + "/" + str(c["stage"]) + "/" + c["launch_source"]: r
            for c, _, _, _, r in jobs
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=14)
    a = p.parse_args()
    main(a.out, a.workers)
