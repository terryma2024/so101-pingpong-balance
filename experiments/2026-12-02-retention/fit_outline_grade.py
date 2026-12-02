"""Calibrate one physical surface across the three optically registered fan poses."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from fit_interior_tilt import LIFTED, RIGHT, cpu, init
from fit_outline_paths import check_models
from right_side_paths import EARLY, GRADE
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_empty_level import PRIOR


def main(out, workers):
    old = json.loads((out / "physics.json").read_bytes())
    mix = json.loads((out / "mixtures.json").read_bytes())
    scenarios = json.loads((out / "relative-replay.json").read_bytes())["scenarios"]
    rec = json.loads((out / "records.json").read_bytes())
    for n in (EARLY, GRADE):
        optical = scenarios["both/" + n]
        rec[n] = dict(optical["record"], observed_grade_delta=optical["delta_deg"])
    save(out / "observed-grade-records.json", rec)
    omega = json.loads((PRIOR.parent / "printed-spin6/launch.json").read_bytes())[
        "omega"
    ]["print"]
    train = [(n, s) for n in (RIGHT, EARLY, GRADE) for s in (0, 1)] + [(LIFTED, omega)]
    models = old["models"] | mix["models"]
    parents = list(models)
    scores = {}
    rng = np.random.default_rng(354889)
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        for g in range(7):
            if not g:
                ids = list(models)
            else:
                ids = []
                for j in range(144):
                    a, b = [np.array(models[k]) for k in rng.choice(parents, 2)]
                    w = rng.uniform()
                    p = (1 - w) * a + w * b
                    scale = max(0.35, 0.8 ** (g - 1))
                    p[1:6] += (
                        rng.normal(size=5)
                        * np.array([0.000022, 0.00015, 0.00017, 0.12, 0.12])
                        * scale
                    )
                    p[1:6] = np.clip(
                        p[1:6],
                        [0.00005, 0.00065, 0.0007, -0.95, -0.95],
                        [0.0004, 0.002, 0.004, 0.95, 0.95],
                    )
                    i = f"opt-{g}-{j}"
                    ids.append(i)
                    models[i] = p.tolist()
            jobs = [(rec[n], models[i], s) for i in ids for n, s in train]
            rows = list(pool.map(cpu, jobs, chunksize=7))
            for j, i in enumerate(ids):
                rs = rows[7 * j : 7 * j + 7]
                errors = []
                paths = []
                for n, sub in (
                    (RIGHT, rs[:2]),
                    (EARLY, rs[2:4]),
                    (GRADE, rs[4:6]),
                    (LIFTED, rs[6:]),
                ):
                    lo, hi = rec[n]["bounds"]
                    t = np.mean([r["duration"] for r in sub])
                    errors.append(
                        max(0, lo + 0.10 - t, t - hi - 0.20)
                        + sum(not r["fell"] for r in sub)
                    )
                    paths.append(sub[-1]["rmse"])
                scores[i] = [
                    float(max(errors)),
                    float(sum(errors)),
                    float(max(paths)),
                    float(np.mean(paths)),
                ]

            def rank(i):
                a, b, c, d = scores[i]
                return 100 * a + 45 * b + 0.5 * c + d

            parents = sorted(scores, key=rank)[:22]
    check = list(
        dict.fromkeys(
            [
                *sorted(scores, key=rank)[:36],
                *sorted(scores, key=lambda i: scores[i])[:18],
            ]
        )
    )
    passed, metrics, rows, quiet = check_models(rec, models, check, omega, workers)
    accepted = [i for i in check if all(passed[i].values())]
    save(
        out / "observed-grade-fit.json",
        {
            "seed": 354889,
            "models": {i: models[i] for i in check},
            "scores": scores,
            "passed": passed,
            "metrics": metrics,
            "accepted": accepted,
            "check": check,
        },
    )
    write_rows(out / "observed-grade-paths.jsonl.gz", rows)
    write_rows(out / "observed-grade-quiet.jsonl.gz", quiet)
    print("accepted", accepted, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    main(a.out, a.workers)
