"""Search joint trajectory and fall-time fits near the multiple-shooting solution."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from fit_interior_tilt import DIAGONAL, LIFTED, RIGHT, SIDE, collect, cpu, init, records
from fit_printed_relief import parameters, qualify
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_empty_level import PRIOR


def main(out, workers):
    rec = records()
    old = PRIOR.parent / "printed-spin6"
    launch = json.loads((old / "launch.json").read_bytes())
    omega = launch["omega"]["print"]
    partial = json.loads((out / "physical-fit.json").read_bytes())
    seed = 718463
    rng = np.random.default_rng(seed)
    parent = launch["models"]["151/0/0"]
    initial = [
        partial["local_fit"][i]["delta"] for i in partial["checked"] if i != "parent"
    ]
    local = np.array(initial)
    centers = np.column_stack([local, np.zeros((len(local), 3))])
    # Last three coordinates vary the surveyed saddle amplitude, orientation and
    # interior handle-to-tip slope. Initial ranges come from previously qualified models.
    scale = np.array([0.35, 0.28, 0.4, *([0.25] * 9), 0.45, 0.35, 0.35])
    vectors = {}
    models = {}
    scores = {}
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        for generation in range(5):
            mean = centers[rng.integers(len(centers), size=160)]
            if generation == 0:
                mean *= rng.uniform(0.15, 1.1, (len(mean), 1))
            pop = mean + rng.normal(size=mean.shape) * scale * max(
                0.45, 0.8**generation
            )
            ids = []
            for j, v in enumerate(pop):
                i = f"{generation}-{j}"
                p = parameters(parent, v[:12])
                p[2:4] = [0.0014, 0.0015]
                p[6] = float(np.clip(p[6] * np.exp(v[12]), 0.0002, 0.0005))
                p[7] = float(np.clip(p[7] + v[13], 0.4, 1.1))
                p[11] = float(np.clip(0.00032 * v[14], -0.00032, 0.00032))
                models[i] = p
                vectors[i] = v
                ids.append(i)
            jobs = [
                (rec[n], models[i], s)
                for i in ids
                for n, s in [(RIGHT, 1), (RIGHT, 0), (LIFTED, omega)]
            ]
            rows = list(pool.map(cpu, jobs, chunksize=3))
            for j, i in enumerate(ids):
                right, slide, wrist = rows[3 * j : 3 * j + 3]
                error = 0
                for n, rs in [(RIGHT, [right, slide]), (LIFTED, [wrist])]:
                    lo, hi = rec[n]["bounds"]
                    t = np.mean([r["duration"] for r in rs])
                    error += max(0, lo - t, t - hi)
                    error += sum(not r["fell"] for r in rs)
                paths = [right["rmse"], wrist["rmse"]]
                scores[i] = float(max(paths) + 0.35 * sum(paths) + 28 * error)
            order = sorted(scores, key=scores.get)
            centers = np.stack([vectors[i] for i in order[:20]])
            print(generation, order[0], scores[order[0]], flush=True)
    checked = order[:40] + ["parent"]
    models["parent"] = parent
    jobs = [
        (i, n, s)
        for i in checked
        for n in (RIGHT, LIFTED, DIAGONAL, SIDE)
        for s in ([omega] if n == LIFTED else [0, 1])
    ]
    rows = collect(jobs, rec, models, workers)
    still = collect(
        [(i, n, 1) for i in checked for n, r in rec.items() if "quiet_s" in r],
        rec,
        models,
        workers,
    )
    tests = qualify(checked, rec, rows, still)

    def errs(i):
        return [
            r[b]["rmse"]
            for n in (RIGHT, LIFTED)
            for b in ("cpu", "gpu")
            for r in rows
            if r["id"] == i and r["record"] == n and r["spin"] != 0
        ]

    accepted = sorted(
        (i for i in checked if all(tests[i].values())),
        key=lambda i: max(errs(i)) + 0.35 * sum(errs(i)),
    )
    write_rows(out / "fit-paths.jsonl.gz", rows)
    write_rows(out / "fit-quiet.jsonl.gz", still)
    save(
        out / "fit.json",
        {
            "seed": seed,
            "models": models,
            "cpu_scores": scores,
            "checked": checked,
            "pass": tests,
            "whole_track_errors": {i: errs(i) for i in checked},
            "accepted": accepted,
        },
    )
    print("accepted", [(i, errs(i)) for i in accepted[:4]], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    main(a.out, a.workers)
