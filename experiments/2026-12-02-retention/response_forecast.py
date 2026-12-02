"""Check transferable shape and contact hypotheses, with causal wrist-camera updates."""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from current_motion_fit import BASE, TRAIN, init, parameters, replay
from train_camera_feedback import save

# Deliberately simple, submillimetre, two-sided alternatives in the unmeasured centre.
SHAPES = (
    (0.0, 0.0, 0.0),
    (0.00035, 0.0, 0.0),
    (-0.00035, 0.0, 0.0),
    (0.00035, 0.0, -1.0),
    (-0.00035, 0.0, -1.0),
)


def trace(task):
    return replay(task, include_track=True)


def distances(delta):
    return np.nan_to_num(np.linalg.norm(delta, axis=-1), nan=120.0)


def forecast(clips, paths, params):
    rmse = {}
    before = {}
    for name, c in clips.items():
        t = np.array(c["camera_s"])
        error = distances(paths[name] - np.array(c["camera_mm"]))
        rmse[name] = np.sqrt((error[:, t > 0] ** 2).mean(axis=1))
        before[name] = np.sqrt((error[:, t <= 0] ** 2).mean(axis=1))
    train = np.mean([rmse[n] + before[n] for n in TRAIN], axis=0)
    order = np.argsort(train, kind="stable")
    best = int(order[0])
    base = params.index((*BASE, *SHAPES[0]))
    # Distinct relief/contact families, frozen from the three training movies.
    ensemble = []
    for j in order:
        p = params[j]
        if all(p[1:4] + p[6:] != params[k][1:4] + params[k][6:] for k in ensemble):
            ensemble.append(int(j))
        if len(ensemble) == 5:
            break
    test = [n for n in clips if n not in TRAIN]
    measures = {}
    for name in test:
        t = np.array(clips[name]["camera_s"])
        xy = np.array(clips[name]["camera_mm"])
        bank = paths[name]
        cut_rows = []
        for at in (0.65, 1.0):
            end = np.flatnonzero(t <= at)[-1]
            ids = (t > t[end]) & (t <= t[end] + 0.45)
            if ids.sum() < 4:
                raise ValueError("insufficient future frames")
            # Score relative to the last actual camera fix so all candidates share the same anchor.
            prefix = (t >= 0) & (t <= t[end])
            error = distances(bank[:, prefix] - xy[prefix])
            # RMS is used rather than independent frame likelihoods, as errors over time are correlated.
            cost = (error**2).mean(axis=1) / (2 * 2.0**2) + (train - train.min()) / 2
            w = np.exp(-(cost - cost.min()))
            w /= w.sum()
            delta = bank[:, ids] - bank[:, end, None, :]
            # Models losing support cannot contribute a fabricated stationary future.
            valid = np.isfinite(delta).all(axis=(1, 2))
            # Use the same weights at every future frame: no removal of failed
            # hypotheses using future observations or simulation survival.
            pred = np.einsum("i,ijk->jk", w, np.nan_to_num(delta))
            miss = float(w[~valid].sum())
            truth = xy[ids] - xy[end]
            v = np.polyfit(t[end - 2 : end + 1] - t[end], xy[end - 2 : end + 1], 1)[0]
            candidate = {
                "no_motion": np.zeros_like(truth),
                "linear": (t[ids] - t[end])[:, None] * v,
                "baseline": delta[base],
                "frozen": delta[best],
                "updated": pred,
            }
            scores = {
                k: float(np.sqrt(np.mean(distances(a - truth) ** 2)))
                for k, a in candidate.items()
            }
            # Invalid future mass has a fixed 120 mm missing-support cost, in addition to the trajectory score.
            scores["updated"] = float(np.sqrt(scores["updated"] ** 2 + miss * 120**2))
            cut_rows.append(
                {
                    "last_prefix_s": float(t[end]),
                    "last_future_s": float(t[ids][-1]),
                    "rmse_mm": scores,
                    "lost_mass": miss,
                }
            )
        measures[name] = cut_rows
    return {
        "training": TRAIN,
        "validation": test,
        "selected": params[best],
        "ensemble": [params[j] for j in ensemble],
        "shared_model_mm": {
            n: {"baseline": float(rmse[n][base]), "selected": float(rmse[n][best])}
            for n in clips
        },
        "conditional": measures,
    }


def main(out, workers):
    clips = json.loads((out / "recordings.json").read_bytes())
    params = [(*p, *shape) for p, shape in itertools.product(parameters(), SHAPES)]
    paths = {}
    with ProcessPoolExecutor(workers, initializer=init, initargs=(clips,)) as pool:
        for name in clips:
            paths[name] = np.stack(
                list(pool.map(trace, ((name, p) for p in params), chunksize=8))
            )
    save(out / "response.json", forecast(clips, paths, params))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=20)
    args = p.parse_args()
    main(args.out, args.workers)
