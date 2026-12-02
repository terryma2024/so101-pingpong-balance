"""Fit asymmetric interior relief to hand-clear rolling paths on both MuJoCo backends."""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path

import numpy as np
from fit_rolling_paths import DIAGONAL, LIFTED, RIGHT, moving_records
from qualify_contact import cases
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_empty_level import PRIOR, measured_models

from sim.retention_contact import Contact
from sim.retention_mjwarp import WarpRelease
from sim.retention_pulse import PulseEnv
from sim.train_retention_pulse import outcome

SIDE = "static-right-onset"


def init():
    global ENV
    ENV = PulseEnv()


def records():
    rec = moving_records()
    rec[SIDE] = json.loads((PRIOR / "independent-release.json").read_bytes())[
        "physics_record"
    ]
    for n, q, xy, v, horizon, bounds in cases():
        if bounds is None:
            rec[n] = {
                "q": q.tolist(),
                "pos": list(xy),
                "v": list(v),
                "quiet_s": horizon,
            }
    return rec


def reset(r, physics, spin):
    dq = np.array(r["q"]) - ENV.ref_pose
    ENV.reset(
        seed=7,
        options={
            "group": "nominal",
            "joints_deg": r["q"],
            "start_mm": r["pos"],
            "velocity_mm_s": r["v"],
            "shape": physics[6:9],
            "center_offset_m": physics[9],
            "interior_tilt_m": physics[10:12],
            "local_relief_m": physics[12:] if len(physics) > 12 else None,
            "slip_patch": r.get("slip_patch"),
            "grade_deg": ENV.base_grade
            + [dq[4], -sum(dq[1:4])]
            + physics[4:6]
            + np.asarray(r.get("observed_grade_delta", [0.0, 0.0])),
            "start_counts": [2089, 2344],
            "hold_counts": [2089, 2344],
            "contact": Contact(*physics[:4]),
            **(
                {"spin_ratio": spin}
                if np.ndim(spin) == 0
                else {"spin_local_rad_s": spin}
            ),
            "horizon": r.get("quiet_s", r.get("horizon", 4.0)),
        },
    )


def score(r, path, duration, fell):
    row = {"duration": duration, "fell": fell}
    if "quiet_s" in r:
        return row
    t = np.array([0, *r["times"]])
    actual = np.array([r["pos"], *r["xy"]])
    path = np.array(path)
    xy = np.column_stack(
        [np.interp(t, np.arange(len(path)) / 30, axis) for axis in path.T]
    )
    err = np.linalg.norm(xy - actual, axis=1)
    err[t > duration] = 120
    apex = int(np.argmax(xy[t <= duration, 0]))
    return dict(
        row,
        rmse=float(np.sqrt(np.mean(err[1:] ** 2))),
        peak_x=xy[apex].tolist(),
        peak_s=t[apex],
        prediction=xy.tolist(),
    )


def cpu(job):
    r, p, spin = job
    reset(r, p, spin)
    path = [r["pos"]]
    while True:
        _, _, fell, end, _ = ENV.step((0, 0))
        path.append(ENV.truth[-1].copy())
        if fell or end:
            break
    return score(r, path, ENV.fall_s if fell else ENV.horizon_s, bool(fell))


def gpu(jobs):
    sources = []
    for r, p, spin in jobs:
        reset(r, p, spin)
        src = copy(ENV)
        src.m, src.d = copy(ENV.m), copy(ENV.d)
        sources.append(src)
    batch = WarpRelease(sources[0], 1, sources[1:])
    paths = [[r["pos"]] for r, _, _ in jobs]
    zeros = [(0.0, 0.0)] * len(jobs)
    while not batch.done.all():
        live = np.flatnonzero(~batch.done)
        batch.step(zeros, [False] * len(jobs))
        for i in live:
            paths[i].append(batch.worlds[i].truth[-1].copy())
    result = []
    for (r, _, _), path, w in zip(jobs, paths, batch.worlds, strict=True):
        final = outcome(w)
        result.append(score(r, path, final["time_s"], not final["censored"]))
    return result


def collect(manifest, rec, models, workers):
    jobs = [(rec[n], models[i], s) for i, n, s in manifest]
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        a = list(pool.map(cpu, jobs, chunksize=2))
    init()
    b = []
    # Keep quiet holds in separate batches to avoid integrating a short fall for 22 s.
    for j in range(0, len(jobs), 72):
        b.extend(gpu(jobs[j : j + 72]))
    return [
        {"id": i, "record": n, "spin": s, "cpu": c, "gpu": g}
        for (i, n, s), c, g in zip(manifest, a, b, strict=True)
    ]


def main(out, workers):
    out.mkdir(parents=True, exist_ok=True)
    rec = records()
    models = {}
    for m, p in measured_models().items():
        for x, y in itertools.product(range(-2, 3), repeat=2):
            models[f"{m}/{x}/{y}"] = [*p, x * 0.00016, y * 0.00016]
    save(out / "models.json", models)
    save(out / "records.json", rec)
    shots = [
        (i, n, s) for i in models for n in (RIGHT, LIFTED, DIAGONAL) for s in (0, 1)
    ]
    rows = collect(shots, rec, models, workers)
    write_rows(out / "moving.jsonl.gz", rows)
    ranks = {}
    for i in models:
        passed = 0
        errors = []
        peaks = []
        for n in (RIGHT, LIFTED, DIAGONAL):
            a = [r for r in rows if r["record"] == n and r["id"] == i]
            lo, hi = rec[n]["bounds"]
            for backend in ("cpu", "gpu"):
                sub = [r[backend] for r in a]
                ok = (
                    all(r["fell"] for r in sub)
                    and lo - 0.5 <= np.mean([r["duration"] for r in sub]) <= hi + 0.5
                )
                passed += int(ok)
                if n != DIAGONAL:
                    actual = np.array([rec[n]["pos"], *rec[n]["xy"]])
                    target = actual[np.argmax(actual[:, 0])]
                    peaks.append(
                        float(
                            np.mean([np.linalg.norm(r["peak_x"] - target) for r in sub])
                        )
                    )
                    errors.append(float(np.mean([r["rmse"] for r in sub])))
        ranks[i] = [-passed, max(errors), np.mean(errors), np.mean(peaks)]
    order = sorted(models, key=ranks.__getitem__)
    # Check all candidates passing both engines on all three falls, with the best
    # moving candidates and the four original surfaces as diagnostic comparisons.
    finalists = list(
        dict.fromkeys(
            [
                *(i for i in order if ranks[i][0] == -6),
                *order[:10],
                *(i for i in models if i.endswith("/0/0")),
            ]
        )
    )
    quiet = [n for n in rec if "quiet_s" in rec[n]]
    rows = collect([(i, n, 1) for n in quiet for i in finalists], rec, models, workers)
    write_rows(out / "quiet.jsonl.gz", rows)
    feasible = [
        i
        for i in finalists
        if ranks[i][0] == -6
        and all(not r[b]["fell"] for r in rows if r["id"] == i for b in ("cpu", "gpu"))
    ]
    pool = feasible or finalists
    selected = sorted(pool, key=ranks.__getitem__)[:4]
    save(
        out / "selection.json",
        {
            "ranking": ranks,
            "finalists": finalists,
            "all_six": feasible,
            "selected": selected,
        },
    )
    side = list(dict.fromkeys([*selected, *(i for i in models if i.endswith("/0/0"))]))
    write_rows(
        out / "held-side.jsonl.gz",
        collect([(i, SIDE, s) for i in side for s in (0, 1)], rec, models, workers),
    )
    print(len(feasible), selected, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=20)
    a = p.parse_args()
    main(a.out, a.workers)
