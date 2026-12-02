"""Separate local dissipation from slope using measured approach, turn and stationary segments."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import check_moving_paths as replay
import fit_interior_tilt as still
import numpy as np
from check_outline_rim import RimEnv
from fit_deceleration_surface import height
from fit_rest_return import MOVING, STEP, metrics, prepare, records
from settled_roll_study import write_rows
from train_camera_feedback import save

TRAIN = [f"{STEP}/{v}" for v in (1.5, 2.1, 3.0)]


def init(coef):
    still.ENV = RimEnv(0, None, right_surface=partial(height, coef=coef))


def cpu(job):
    return still.cpu(job)["rmse"]


def main(out, workers):
    slope = json.loads((out / "inferred-slope.json").read_bytes())
    key = "step-0.34-0.016"
    coef = np.array(slope["models"][key])
    fit = json.loads((MOVING.parent / "rest-roll6/excursion-fit.json").read_bytes())
    core = fit["models"][fit["selected"]]
    shots = json.loads((MOVING / "lobe-shots.json").read_bytes())
    tracks = records()
    rng = np.random.default_rng(470371)
    patches = [
        None,
        *[
            [
                rng.uniform(73, 92),
                rng.uniform(4, 23),
                rng.uniform(5, 21),
                1.0,
                np.exp(rng.uniform(0, np.log(14))),
            ]
            for _ in range(56)
        ],
    ]
    scales = (0.0, 0.2, 0.45, 0.7, 1.0)
    ranking = {}
    scores = {}
    rows = []
    for scale in scales:
        surf = coef * scale
        with ProcessPoolExecutor(workers, initializer=init, initargs=(surf,)) as pool:
            tasks = [
                (dict(shots[n], slip_patch=p), core, s)
                for p in patches
                for n in TRAIN
                for s in (0.65, 1.0)
            ]
            rr = np.array(list(pool.map(cpu, tasks, chunksize=3))).reshape(
                len(patches), len(TRAIN), 2
            )
        cp = rr.mean(axis=(1, 2))
        top = list(dict.fromkeys([0, *np.argsort(cp)[:4].tolist()]))
        init(surf)
        jobs = [
            (dict(shots[n], slip_patch=patches[i]), core, s)
            for i in top
            for n in TRAIN
            for s in (0.65, 1.0)
        ]
        gp = np.array([r["rmse"] for r in still.gpu(jobs)]).reshape(
            len(top), len(TRAIN), 2
        )
        for j, i in enumerate(top):
            label = f"{scale}/{i}"
            ranking[label] = max(cp[i], gp[j].mean()) + 0.25 * (cp[i] + gp[j].mean())
            scores[label] = [rr[i].tolist(), gp[j].tolist()]
        print("scale", scale, min(ranking, key=ranking.get), flush=True)
    best = min(ranking, key=ranking.get)
    save(
        out / "outer-brake-fit.json",
        {
            "seed": 470371,
            "patches": patches,
            "outer": key,
            "ranking": ranking,
            "training": TRAIN,
            "scores": scores,
            "selected": best,
        },
    )
    for label in dict.fromkeys(["0.0/0", "1.0/0", best]):
        a, b = label.split("/")
        p = patches[int(b)]
        init(coef * float(a))
        jobs = [(c, core, label, 0, dict(r, slip_patch=p)) for c, r in tracks.values()]
        gp = replay.gpu(jobs, prepare)
        for j, b in zip(jobs, gp, strict=True):
            a = replay.cpu(j, prepare)
            for v in (a, b):
                v["segments"] = metrics(v, j[-1])
            rows.append({"model": label, "name": j[0]["name"], "cpu": a, "gpu": b})
        jobs = [
            (n, (dict(r, slip_patch=p), core, s), s)
            for n, r in shots.items()
            for s in (0.65, 1.0)
        ]
        gg = still.gpu([j for _, j, _ in jobs])
        for (n, j, s), b in zip(jobs, gg, strict=True):
            rows.append(
                {"model": label, "name": n, "spin": s, "cpu": still.cpu(j), "gpu": b}
            )
    write_rows(out / "outer-brake-check.jsonl.gz", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", default=14, type=int)
    a = p.parse_args()
    main(a.out, a.workers)
