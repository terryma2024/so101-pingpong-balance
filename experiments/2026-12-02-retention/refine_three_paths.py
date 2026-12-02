"""Fit three rolling records jointly, then check the separate low-angle release and all previous holds."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from fit_interior_tilt import DIAGONAL, LIFTED, RIGHT, SIDE, collect, cpu, init, records
from fit_printed_relief import qualify
from right_side_paths import EARLY, GRADE
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_empty_level import PRIOR

from sim.retention_surface import HALF, surface_height


def main(out, workers):
    fit = json.loads((out / "fit.json").read_bytes())
    held = json.loads((out / "independent-physics.json").read_bytes())
    rec = records() | held["records"]
    omega = json.loads((PRIOR.parent / "printed-spin6" / "launch.json").read_bytes())[
        "omega"
    ]["print"]
    seed = 914581
    rng = np.random.default_rng(seed)
    train = [(RIGHT, 1), (RIGHT, 0), (LIFTED, omega), (EARLY, 1), (EARLY, 0)]

    # Choose parents using only the push, the wrist-driven track and the added moving record.
    def timing(r, n):
        lo, hi = rec[n]["bounds"]
        return max(0, lo - r["duration"], r["duration"] - hi) + 1.5 * (not r["fell"])

    pool_ids = [i for i in fit["accepted"] if i != "parent"]

    def prior_error(i):
        return 0.4 * sum(fit["whole_track_errors"][i]) + sum(
            held["scores"][i][EARLY + "/" + b]["rmse_mm"] for b in ("cpu", "gpu")
        )

    parents = np.array(
        [fit["models"][i] for i in sorted(pool_ids, key=prior_error)[:10]]
    )
    grid = np.meshgrid(*([np.linspace(-HALF, HALF, 41)] * 2))
    shapes = np.stack(
        [surface_height(*grid, 0, 0, 0, local_relief=v).ravel() for v in np.eye(9)]
    )
    perturb = np.array(
        [
            0,
            0.000024,
            0.00018,
            0.00025,
            0.16,
            0.17,
            0.00006,
            0.12,
            0.08,
            0,
            0.000045,
            0.00006,
            *([0.00012] * 9),
        ]
    )
    models = {}
    scores = {}
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        for g in range(6):
            ids = []
            for j in range(160):
                a, b = parents[rng.integers(len(parents), size=2)]
                mix = rng.uniform(0, 1)
                p = (
                    mix * a
                    + (1 - mix) * b
                    + rng.normal(size=len(a)) * perturb * max(0.48, 0.85**g)
                )
                p[:9] = np.clip(
                    p[:9],
                    [0.08, 0.00005, 0.00065, 0.0007, -0.95, -0.95, 0.0002, 0.4, 0.72],
                    [0.08, 0.0004, 0.002, 0.004, 0.95, 0.95, 0.0005, 1.1, 1.24],
                )
                p[10:12] = np.clip(p[10:12], -0.00032, 0.00032)
                peak = np.max(np.abs(p[12:] @ shapes))
                p[12:] *= min(1, 0.0005 / max(peak, 1e-10))
                i = f"{g}-{j:03d}"
                ids.append(i)
                models[i] = p.tolist()
            jobs = [(rec[n], models[i], s) for i in ids for n, s in train]
            rows = list(pool.map(cpu, jobs, chunksize=4))
            for j, i in enumerate(ids):
                sub = rows[len(train) * j : len(train) * (j + 1)]
                delay = sum(timing(r, n) for r, (n, s) in zip(sub, train, strict=True))
                errs = [sub[k]["rmse"] for k in (0, 2, 3)]
                scores[i] = float(max(errs) + 0.25 * sum(errs) + 14 * delay)
            ranked = sorted(scores, key=scores.get)
            parents = np.array([models[i] for i in ranked[:18]])
            print(g, ranked[0], scores[ranked[0]], flush=True)
    check = ranked[:48]
    full = collect(
        [
            (i, n, s)
            for i in check
            for n in (RIGHT, LIFTED, DIAGONAL, SIDE, EARLY, GRADE)
            for s in ([omega] if n == LIFTED else [0, 1])
        ],
        rec,
        models,
        workers,
    )
    quiet = collect(
        [(i, n, 1) for i in check for n, r in rec.items() if "quiet_s" in r],
        rec,
        models,
        workers,
    )
    passed = qualify(check, rec, full, quiet)
    for i in check:
        for n in (EARLY, GRADE):
            lo, hi = rec[n]["bounds"]
            for b in ("cpu", "gpu"):
                r = [r[b] for r in full if r["id"] == i and r["record"] == n]
                passed[i][n + "/" + b] = all(x["fell"] for x in r) and bool(
                    lo - 0.5 <= np.mean([x["duration"] for x in r]) <= hi + 0.5
                )
    accepted = [i for i in check if all(passed[i].values())]
    save(
        out / "three-fit.json",
        {
            "seed": seed,
            "models": models,
            "scores": scores,
            "check": check,
            "pass": passed,
            "accepted": accepted,
        },
    )
    write_rows(out / "three-paths.jsonl.gz", full)
    write_rows(out / "three-quiet.jsonl.gz", quiet)
    print("passed", accepted, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=20)
    a = p.parse_args()
    main(a.out, a.workers)
