"""Fit the recorded roll excursion from the observed stationary ball before the first command."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import check_moving_paths as replay
import fit_interior_tilt as still
import numpy as np
from moving_anchors import DATA, EARLY, PRIOR, STEP
from settled_roll_study import write_rows
from train_camera_feedback import save

MOVING = PRIOR.parent / "moving-roll6"
START = -0.4


def records():
    sides = json.loads((MOVING / "moving-side.json").read_bytes())
    anchors = json.loads((MOVING / "moving-anchors.json").read_bytes())
    tracks = {}
    for n in (EARLY, STEP):
        rows = sides[n]["rows"]
        visible = [r for r in rows if -0.9 <= r["t"] - 0.04 <= START]
        with np.load(DATA / (n + ".npz")) as z:
            q = z["launch_q_deg"].tolist()
            mt, enc = replay.registers(n)
            j = np.searchsorted(mt, START, side="right") - 1
            initial = enc[j].tolist()
        c = {
            "name": n,
            "receipt_s": START,
            "position": np.median([r["xy"] for r in visible], axis=0).tolist(),
        }
        r = replay.reference(MOVING, n, c)
        r.update(
            q=q,
            v=[0, 0],
            initial=initial,
            observed_grade_delta=anchors[n]["grade_delta"],
            start_s=START,
            prefix_frames=[x["frame"] for x in visible],
        )
        tracks[n] = (c, r)
    return tracks


def prepare(job):
    c, p, _, s, r = job
    still.reset(r, p, s)
    e = still.ENV
    e.start = np.array(r["initial"])
    e.enc = e.start.astype(float)
    e.plateau = e.enc.copy()
    e.capture_start = r["start_s"]
    e.capture_source = c["name"]
    return e


def metrics(row, r):
    t = np.array(r["times"]) + r["start_s"]
    pred = np.array(row["prediction"][1:])
    truth = np.array(r["xy"])
    dist = np.linalg.norm(pred - truth, axis=1)
    dist[t - r["start_s"] > row["duration"]] = 120
    return {
        k: float(np.mean(dist[mask] ** 2) ** 0.5)
        for k, mask in (
            ("rest", t <= 0),
            ("drive", (t > 0) & (t <= 0.6)),
            ("return", (t > 0.6) & (t <= 1.4)),
            ("approach", (t > 1.4) & (t <= 2.4)),
            ("late", t > 2.4),
        )
    }


def one(job):
    row = replay.cpu(job, prepare)
    row["segments"] = metrics(row, job[-1])
    return row


def blended(parent, scale, grade_x, grade_y, roll, breakaway):
    p = np.array(parent).copy()
    p[4:6] = [grade_x, grade_y]
    p[[6, 9]] *= scale
    p[10:] *= scale
    p[1] *= roll
    p[2] *= breakaway
    return p.tolist()


def search(item):
    job, old = item
    row = one(job)
    g = row["segments"]
    # Preserve the recorded sequence: an initial hold, rightward acceleration, and loss past the tip.
    r = job[-1]
    lo, hi = r["bounds"]
    miss = max(0, lo - row["duration"], row["duration"] - hi) + (not row["fell"])
    p = job[1]
    aux = still.cpu((old, p, 1))
    lo, hi = old["bounds"]
    push_miss = max(0, lo - aux["duration"], aux["duration"] - hi) + (not aux["fell"])
    cost = (
        3 * g["rest"]
        + 1.5 * g["drive"]
        + g["return"]
        + g["approach"]
        + 0.45 * g["late"]
        + 14 * miss
        + 8 * push_miss
        + 0.20 * aux["rmse"]
    )
    return [cost, g, miss, push_miss, aux["rmse"]]


def main(out, workers):
    out.mkdir(parents=True, exist_ok=True)
    tracks = records()
    save(out / "rest-tracks.json", tracks)
    prior = json.loads((PRIOR / "observed-grade-fit.json").read_bytes())
    arch = json.loads((PRIOR / "observed-grade-records.json").read_bytes())
    base = prior["models"]["opt-6-43"]
    rng = np.random.default_rng(398317)
    pop = []
    models = {}
    scores = {}

    def add(x):
        i = f"rest-{len(pop)}"
        pop.append(x)
        models[i] = blended(base, *x)
        return i

    start = [1, *base[4:6], 1, 1]
    c, r = tracks[EARLY]
    lower = np.array([-0.35, -1.3, -1.3, 0.12, 0.24])
    upper = np.array([1.45, 1.3, 1.3, 2.6, 1.5])
    with ProcessPoolExecutor(workers, initializer=still.init) as pool:
        for gen in range(5):
            if gen == 0:
                ids = [
                    add(start),
                    *[add(v.tolist()) for v in rng.uniform(lower, upper, (160, 5))],
                ]
            else:
                ranks = sorted(scores, key=lambda k: scores[k][0])[:16]
                elite = np.array([pop[int(k[5:])] for k in ranks])
                v = (
                    elite[rng.integers(len(elite), size=112)]
                    + rng.normal(size=(112, 5))
                    * np.maximum(elite.std(0), (0.3, 0.25, 0.22, 0.32, 0.18))
                    * 0.75**gen
                )
                ids = [add(x.tolist()) for x in np.clip(v, lower, upper)]
            tasks = [((c, models[i], i, 0, r), arch["center-brake-push"]) for i in ids]
            scores.update(zip(ids, pool.map(search, tasks, chunksize=3), strict=True))
            best = min(scores, key=lambda k: scores[k][0])
            print(gen, best, scores[best], flush=True)
    top = sorted(scores, key=lambda k: scores[k][0])[:12]
    check = list(dict.fromkeys(["rest-0", *top]))
    save(
        out / "rest-fit.json",
        {
            "seed": 398317,
            "parent": "opt-6-43",
            "models": {k: models[k] for k in check},
            "parameters": {k: pop[int(k[5:])] for k in check},
            "ranking": scores,
            "selected": top[0],
        },
    )
    jobs = [(c, models[i], i, 0, r) for c, r in tracks.values() for i in check]
    still.init()
    a = [one(j) for j in jobs]
    b = replay.gpu(jobs, prepare)
    for row, j in zip(b, jobs, strict=True):
        row["segments"] = metrics(row, j[-1])
    write_rows(
        out / "rest-check.jsonl.gz",
        [
            {"model": j[2], "name": j[0]["name"], "cpu": x, "gpu": y}
            for j, x, y in zip(jobs, a, b, strict=True)
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=14)
    a = p.parse_args()
    main(a.out, a.workers)
