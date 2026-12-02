"""Identify one fan on both complete roll excursions, with rest and moving ball states constrained by film."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import check_moving_paths as replay
import fit_interior_tilt as still
import numpy as np
from fit_outline_paths import check_models
from fit_rest_return import PRIOR, metrics, prepare, records
from settled_roll_study import write_rows
from train_camera_feedback import save


def features(row, record):
    t = np.array(record["times"]) + record["start_s"]
    x = np.array(row["prediction"][1:])
    real = np.array(record["xy"])
    err = np.linalg.norm(x - real, axis=1)
    err[t - record["start_s"] > row["duration"]] = 120.0
    parts = []
    for a, b in [
        (-0.4, 0),
        (0, 0.6),
        (0.6, 1.15),
        (1.15, 1.65),
        (1.65, 2.25),
        (2.25, 3.0),
        (3.0, 6.15),
    ]:
        use = (t > a) & (t <= b)
        parts.append(float(np.mean(err[use] ** 2) ** 0.5))
    return parts


def params(v, base):
    gx, gy, roll, brk, scale, tx, ty, xx, yy, mix, even = v
    p = np.array(base)
    p[4:6] = [gx, gy]
    p[1] *= roll
    p[2] *= brk
    p[6] *= scale
    p[9:] *= scale
    p[10:12] += np.array([tx, ty]) * 0.001
    field = p[12:].reshape(3, 3)
    field[1, 2] += xx * 0.001
    field[2, 2] += yy * 0.001
    field[:, 2] += np.array([-1, 0, 1]) * mix * 0.001
    field[1, 1] += even * 0.001
    return p.tolist()


def init(tracks):
    global TRACKS
    still.init()
    TRACKS = tracks


def trial(p):
    shots = []
    for c, r in TRACKS.values():
        row = replay.cpu((c, p, "fit", 0, r), prepare)
        err = features(row, r)
        if r["bounds"]:
            lo, hi = r["bounds"]
            miss = max(0, lo - row["duration"], row["duration"] - hi) + int(
                not row["fell"]
            )
        else:
            miss = max(0, r["times"][-1] - row["duration"])
        shots.append([err, float(miss), row["duration"]])
    weights = np.array([2.2, 2.0, 1.5, 1.5, 0.9, 0.65, 0.65])
    cell = [weights @ a / weights.sum() + 5 * b for a, b, _ in shots]
    return [float(np.mean(cell) + 0.5 * max(cell)), shots]


def main(out, workers):
    tracks = records()
    old = json.loads((PRIOR / "observed-grade-fit.json").read_bytes())
    rec = json.loads((PRIOR / "observed-grade-records.json").read_bytes())
    first = json.loads((out / "rest-fit.json").read_bytes())
    base = old["models"][first["parent"]]
    prev = first["parameters"][first["selected"]]
    seed = 529661
    rng = np.random.default_rng(seed)
    low = np.array([-1.2, -1.4, 0.15, 0.12, -1, -0.9, -0.9, -1.4, -1.4, -1.0, -1.3])
    high = np.array([1.15, 1.35, 2.2, 1.7, 1.4, 0.9, 0.9, 1.4, 1.4, 1.0, 1.3])
    center = np.array([prev[1], prev[2], prev[3], prev[4], prev[0], 0, 0, 0, 0, 0, 0])
    sigma = np.array([0.25, 0.3, 0.35, 0.28, 0.35, 0.20, 0.20, 0.38, 0.35, 0.35, 0.32])
    seeds = [center, [*base[4:6], 1, 1, 1, 0, 0, 0, 0, 0, 0]]
    pop = []
    ranking = []
    generation = []
    with ProcessPoolExecutor(workers, initializer=init, initargs=(tracks,)) as pool:
        for g in range(11):
            if g == 0:
                draws = np.vstack(
                    (
                        seeds,
                        rng.uniform(low, high, (180, len(low))),
                        center + rng.normal(size=(120, len(low))) * sigma,
                    )
                )
            else:
                ranked = np.argsort([m[0] for m in ranking])
                # Keep both low aggregate loss and fits that carry either ball into the right lobe.
                ea = sorted(ranked[:100], key=lambda i: ranking[i][1][0][0][4])[:6]
                eb = sorted(ranked[:100], key=lambda i: ranking[i][1][1][0][4])[:6]
                elite = np.array([pop[i] for i in [*ranked[:20], *ea, *eb]])
                anchors = elite[rng.integers(len(elite), size=176)]
                a, b = elite[rng.integers(len(elite), size=(2, 176))]
                draws = (
                    anchors
                    + rng.uniform(0, 0.55, (176, 1)) * (a - b)
                    + rng.normal(size=anchors.shape) * sigma * max(0.13, 0.78**g)
                )
            draws = np.clip(draws, low, high)
            rows = list(pool.map(trial, [params(x, base) for x in draws], chunksize=3))
            pop.extend(draws.tolist())
            ranking.extend(rows)
            best = int(np.argmin([m[0] for m in ranking]))
            generation.append([best, ranking[best][0]])
            print(g, best, ranking[best], flush=True)
    scored = np.argsort([m[0] for m in ranking])
    ids = list(dict.fromkeys([0, 1, *map(int, scored[:12])]))
    models = {str(i): params(pop[i], base) for i in ids}
    save(
        out / "excursion-fit.json",
        {
            "seed": seed,
            "models": models,
            "generations": generation,
            "selected": str(scored[0]),
            "objective": {str(i): ranking[i] for i in ids},
            "total": len(pop),
        },
    )
    still.init()
    jobs = [(c, p, k, 0, r) for c, r in tracks.values() for k, p in models.items()]
    gpu = replay.gpu(jobs, prepare)
    rows = []
    for job, b in zip(jobs, gpu, strict=True):
        a = replay.cpu(job, prepare)
        for x in [a, b]:
            x["segments"] = metrics(x, job[-1])
        rows.append({"name": job[0]["name"], "model": job[2], "cpu": a, "gpu": b})
    write_rows(out / "excursion-paths.jsonl.gz", rows)
    omega = json.loads((PRIOR.parent / "printed-spin6/launch.json").read_bytes())[
        "omega"
    ]["print"]
    passed, m, full, quiet = check_models(rec, models, list(models), omega, workers)
    save(out / "excursion-archive.json", {"passed": passed, "metrics": m})
    write_rows(out / "excursion-archive-paths.jsonl.gz", full)
    write_rows(out / "excursion-quiet.jsonl.gz", quiet)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    main(a.out, a.workers)
