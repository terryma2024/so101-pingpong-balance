"""Fit approach position and velocity before the outer-lobe turn, then test the withheld continuation."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import check_moving_paths as replay
import fit_interior_tilt as still
import numpy as np
from check_outline_rim import RimEnv
from fit_deceleration_surface import height, smooth
from fit_rest_return import MOVING, metrics, prepare, records
from settled_roll_study import write_rows
from train_camera_feedback import save


def init(tracks, coef):
    global TRACKS, TARGET
    still.ENV = RimEnv(0, None, right_surface=partial(height, coef=coef))
    TRACKS = tracks
    TARGET = {}
    for n, (c, r) in tracks.items():
        t = np.array(r["times"]) + r["start_s"]
        xy = np.array(r["xy"])
        use = t <= 1.58
        pick = []
        for at in (0.0, 0.4, 0.70, 0.94, 1.18, 1.38):
            pt, v = smooth(t[use], xy[use], at, 0.23)
            pick.append([*pt, *v])
        TARGET[n] = np.array(pick)


def trajectory_cost(n, r, row):
    t = np.array(r["times"]) + r["start_s"]
    xy = np.array(row["prediction"][1:])
    use = t <= 1.58
    est = []
    for at in (0.0, 0.4, 0.70, 0.94, 1.18, 1.38):
        pt, v = smooth(t[use], xy[use], at, 0.23)
        est.append([*pt, *v])
    d = (np.array(est) - TARGET[n]) * [1.0, 1.8, 0.15, 0.29]
    return float(np.mean(np.sum(d * d, axis=1)) ** 0.5)


def cpu_loss(p):
    cells = []
    for n, (c, r) in TRACKS.items():
        t = np.array(r["times"]) + r["start_s"]
        use = t <= 1.58
        short = dict(
            r, horizon=2.0, times=np.array(r["times"])[use], xy=np.array(r["xy"])[use]
        )
        row = replay.cpu((c, p, n, 0, short), prepare)
        cells.append(trajectory_cost(n, short, row))
    return max(cells) + 0.5 * np.mean(cells)


def params(base, v):
    v = np.asarray(v)
    p = np.array(base)
    p[1:4] *= np.exp(v[:3])
    p[4:6] += v[3:5]
    p[10:12] += v[5:7] / 1000
    g = p[12:].reshape(3, 3)
    g[:, 1:] += v[7:].reshape(3, 2) / 1000
    return p.tolist()


def main(out, workers):
    raw = json.loads((out / "inferred-slope.json").read_bytes())
    # Use the later return alone for the outer-lobe coefficients. Keep the earlier turn and fall for checking.
    key = "step-0.34-0.016"
    coef = raw["models"][key]
    old = json.loads((MOVING.parent / "rest-roll6/excursion-fit.json").read_bytes())
    base = old["models"][old["selected"]]
    tracks = records()
    seed = 639153
    rng = np.random.default_rng(seed)
    sigma = np.array(
        [0.45, 0.55, 0.30, 0.22, 0.24, 0.09, 0.12, 0.17, 0.26, 0.20, 0.30, 0.21, 0.30]
    )
    pop = []
    scores = []
    log = []
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(tracks, coef)
    ) as pool:
        for g in range(8):
            if not g:
                draws = np.vstack(
                    [np.zeros(len(sigma)), rng.normal(size=(159, len(sigma))) * sigma]
                )
            else:
                elite = np.array(pop)[np.argsort(scores)[:16]]
                x = elite[rng.integers(len(elite), size=144)]
                a, b = elite[rng.integers(len(elite), size=(2, 144))]
                draws = (
                    x
                    + rng.uniform(0, 0.5, (len(x), 1)) * (a - b)
                    + rng.normal(size=x.shape) * sigma * 0.74**g
                )
            draws = np.clip(draws, -3 * sigma, 3 * sigma)
            sc = list(pool.map(cpu_loss, [params(base, v) for v in draws], chunksize=4))
            scores.extend(sc)
            pop.extend(draws.tolist())
            i = int(np.argmin(scores))
            log.append([i, scores[i]])
            print(g, log[-1], flush=True)
    ids = list(dict.fromkeys([0, *np.argsort(scores)[:20].tolist()]))
    models = {str(i): params(base, pop[i]) for i in ids}
    init(tracks, coef)
    jj = [(c, p, k, 0, r) for k, p in models.items() for c, r in tracks.values()]
    gg = replay.gpu(jj, prepare)
    rows = []
    dual = {}
    for j, b in zip(jj, gg, strict=True):
        a = replay.cpu(j, prepare)
        n = j[0]["name"]
        k = j[2]
        for v in (a, b):
            v["segments"] = metrics(v, j[-1])
            v["prefix_score"] = trajectory_cost(n, j[-1], v)
        dual.setdefault(k, []).extend([a["prefix_score"], b["prefix_score"]])
        rows.append({"name": n, "model": k, "cpu": a, "gpu": b})
    selected = min(dual, key=lambda k: max(dual[k]) + 0.5 * np.mean(dual[k]))
    save(
        out / "entry-core-fit.json",
        {
            "seed": seed,
            "outer": key,
            "models": models,
            "total": len(pop),
            "generations": log,
            "shortlist_scores": dual,
            "selected": selected,
        },
    )
    write_rows(out / "entry-core-paths.jsonl.gz", rows)
    print("best", selected, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=14)
    a = p.parse_args()
    main(a.out, a.workers)
