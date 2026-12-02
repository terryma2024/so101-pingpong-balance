"""Search between independently fitted trajectory and timing models, then cross-check both engines."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from fit_interior_tilt import LIFTED, RIGHT, cpu, init
from fit_outline_paths import check_models
from right_side_paths import EARLY
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_empty_level import PRIOR


def main(out, workers):
    fit = json.loads((out / "physics.json").read_bytes())
    rec = json.loads((out / "records.json").read_bytes())
    omega = json.loads((PRIOR.parent / "printed-spin6/launch.json").read_bytes())[
        "omega"
    ]["print"]
    rng = np.random.default_rng(762453)
    models = dict(fit["models"])

    # Choose seed models without consulting the new low-angle release.
    def training_rank(i):
        flags = fit["passed"][i]
        misses = sum(
            not v for k, v in flags.items() if k.startswith((RIGHT, EARLY, LIFTED))
        )
        return misses, sum(fit["scores"][i])

    parents = sorted(models, key=training_rank)[:12]
    train = [(RIGHT, 0), (RIGHT, 1), (EARLY, 0), (EARLY, 1), (LIFTED, omega)]
    scores = {}
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        for g in range(5):
            ids = []
            for j in range(150):
                a, b, c = [np.array(models[k]) for k in rng.choice(parents, 3)]
                if g == 0 or j % 5 == 0:
                    a = np.array(models["5-155"])
                w = rng.uniform(0.02, 0.98)
                # A convex mixture stays inside each contributor's height and contact bounds.
                p = w * a + (1 - w) * b
                u = rng.uniform(0, 0.25)
                p = (1 - u) * p + u * c
                i = f"mix-{g}-{j}"
                ids.append(i)
                models[i] = p.tolist()
            jobs = [(rec[n], models[i], s) for i in ids for n, s in train]
            rows = list(pool.map(cpu, jobs, chunksize=5))
            for j, i in enumerate(ids):
                sub = rows[5 * j : 5 * j + 5]
                timing, path = [], []
                for n, rs in ((RIGHT, sub[:2]), (EARLY, sub[2:4]), (LIFTED, sub[4:])):
                    t = np.mean([r["duration"] for r in rs])
                    lo, hi = rec[n]["bounds"]
                    # CPU is typically slower to fall; retain cushion on both sides.
                    timing.append(
                        max(0, lo - t, t - hi) + sum(not r["fell"] for r in rs)
                    )
                    path.append(
                        rs[-1]["rmse"]
                        + 0.4
                        * abs(rs[-1]["peak_x"][0] - max(x for x, y in rec[n]["xy"]))
                    )
                scores[i] = [
                    float(max(timing)),
                    float(sum(timing)),
                    float(max(path)),
                    float(sum(path)),
                ]

            def rank(i):
                a, b, c, d = scores[i]
                return 60 * a + 25 * b + c + 0.25 * d

            parents = sorted(scores, key=rank)[:22]
    check = list(
        dict.fromkeys(
            [
                *sorted(scores, key=rank)[:34],
                *sorted(scores, key=lambda i: scores[i])[:16],
            ]
        )
    )
    passed, metrics, rows, quiet = check_models(rec, models, check, omega, workers)
    accepted = [i for i in check if all(passed[i].values())]
    save(
        out / "mixtures.json",
        {
            "seed": 762453,
            "models": {i: models[i] for i in check},
            "scores": scores,
            "passed": passed,
            "metrics": metrics,
            "accepted": accepted,
            "check": check,
        },
    )
    write_rows(out / "mixture-paths.jsonl.gz", rows)
    write_rows(out / "mixture-quiet.jsonl.gz", quiet)
    print("accepted", accepted, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=20)
    a = p.parse_args()
    main(a.out, a.workers)
