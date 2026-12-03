"""Fit smooth between-transect relief to one recorded release and forecast the other."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from check_tip_mobility import forecast, init
from fit_wrist_response import load
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_return_axis import read

from sim.retention_surface import HALF, surface_height


def basis(x, y):
    return np.stack(
        [surface_height(x, y, 0, 0, 0, local_relief=eye) for eye in np.eye(9)], axis=-1
    )


def hypotheses(prior):
    # Off-transect additions vanish at the three interior ruler points. The other
    # four points are outside the 60 mm half-width and stay on the surveyed rim.
    knots = basis(np.zeros(2), np.array([-0.04, 0.04]))
    _, _, vt = np.linalg.svd(knots, full_matrices=True)
    null = vt[2:].T
    grid = np.linspace(-HALF, HALF, 81)
    b = basis(*np.meshgrid(grid, grid))
    rng = np.random.default_rng(280481)
    bank = {}
    parents = ["0,0,0", "0,1,-1", "1,1,-1"]
    for key in parents:
        bank["parent-" + key] = prior[key]
    for i in range(96):
        direction = null @ rng.normal(size=null.shape[1])
        limit = (0.0005, 0.001, 0.0015, 0.002)[(i // 3) % 4]
        delta = direction * (limit / np.abs(b @ direction).max())
        np.testing.assert_allclose(knots @ delta, 0, atol=1e-12)
        key = parents[i % 3]
        bank[f"local-{i:02d}"] = dict(prior[key], local_relief_m=delta.tolist())
    return bank


def main(out, workers):
    out.mkdir(exist_ok=True, parents=True)
    last = out.parent / "position-opening6"
    clips = read(out.parent / "cross-profile6/clips.json")
    clips = [c for c in clips if c["measured_profile"] == "tip-low"]
    bank = hypotheses(read(last / "rounded-shapes.json"))
    save(out / "shapes.json", bank)
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        jobs = [
            (c, k, v, "low", mu, spin)
            for c in clips
            for k, v in bank.items()
            for mu, spin in product((0.04, 0.06), (0, 1))
        ]
        rows = list(pool.map(forecast, jobs, chunksize=4))
    write_rows(out / "forecasts.jsonl.gz", rows)
    scores = {}
    for rep, k in product((1, 2), bank):
        losses = [r["rmse"] for r in rows if (r["repeat"], r["key"]) == (rep, k)]
        assert len(losses) == 4
        scores[rep, k] = float(np.mean(losses)) if None not in losses else None
    result = {}
    for tr in (1, 2):
        best = min(
            (k for k in bank if scores[tr, k] is not None), key=lambda k: scores[tr, k]
        )
        original = read(last / "mobile-tip-selection.json")[str(tr)]
        parent = "parent-" + original["shape"]
        for rep in (1, 2):
            old = [
                r
                for r in load(last / "mobile-tip-tracks.jsonl.gz")
                if (r["repeat"], r["key"], r["regime"])
                == (rep, original["shape"], "low")
            ]
            np.testing.assert_allclose(
                scores[rep, parent], np.mean([r["rmse"] for r in old]), atol=1e-8
            )
        result[tr] = {
            "shape": best,
            "train_mm": scores[tr, best],
            "held_mm": scores[3 - tr, best],
            "parent_held_mm": scores[3 - tr, parent],
        }
    save(out / "surface-selection.json", result)
    save(out / "surface-scores.json", {k: [scores[1, k], scores[2, k]] for k in bank})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=20)
    a = p.parse_args()
    main(a.out, a.workers)
