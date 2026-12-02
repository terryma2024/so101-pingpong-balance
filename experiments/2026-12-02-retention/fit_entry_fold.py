"""Test a narrow, shared deformation in the central height field against divergent real wrist returns."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import check_moving_paths as replay
import fit_interior_tilt as still
import mujoco
import numpy as np
from check_excursion_lobe import LIFTED, archive_rows
from check_outline_rim import RimEnv
from fit_deceleration_surface import height
from fit_rest_return import MOVING, PRIOR, metrics, prepare, records
from settled_roll_study import write_rows
from train_camera_feedback import save

from sim.retention_surface import GRID, HALF, RELIEF


def fold_height(x, y, pars):
    cx, cy, along, width, angle, amount = pars
    dx = x - cx
    dy = y - cy
    a, b = np.cos(angle), np.sin(angle)
    # Compact central modification with smooth height and slope at both ends.
    taper = (
        np.maximum(0, 1 - (x / (HALF * 1000)) ** 2)
        * np.maximum(0, 1 - (y / (HALF * 1000)) ** 2)
    ) ** 2
    return (
        amount
        * 0.001
        * taper
        * np.exp(
            -0.5
            * (((a * dx + b * dy) / along) ** 2 + ((-b * dx + a * dy) / width) ** 2)
        )
    )


class FoldEnv(RimEnv):
    def __init__(self, terrain, *, right_surface=None, outer_surface=None):
        self.fold = None
        self.grid = np.meshgrid(*([np.linspace(-HALF * 1000, HALF * 1000, GRID)] * 2))
        super().__init__(
            0,
            None,
            right_surface=right_surface
            if right_surface is not None or outer_surface is not None
            else partial(height, coef=terrain),
            outer_surface=outer_surface,
        )

    def central_delta(self):
        return None if self.fold is None else fold_height(*self.grid, self.fold)

    def reset(self, *, seed=None, options=None):
        result = super().reset(seed=seed, options=options)
        delta = self.central_delta()
        if delta is None:
            return result
        heights = self.m.hfield_data.copy() + delta.ravel() / (2 * RELIEF)
        if heights.min() <= 0 or heights.max() >= 1:
            raise ValueError("fold outside available height field")
        self.m.hfield_data[:] = heights
        # Move by the interpolated height on the actual triangular grid, keeping the rest gap unchanged.
        x, y = self.initial_xy
        if max(abs(x), abs(y)) < HALF * 1000:
            gx, gy = (self.initial_xy / (HALF * 1000) + 1) * (GRID - 1) / 2
            ix, iy = np.floor([gx, gy]).astype(int)
            fx, fy = gx - ix, gy - iy
            lo, hi = delta[iy, ix], delta[iy + 1, ix + 1]
            h = (1 - max(fx, fy)) * lo + min(fx, fy) * hi
            h += (
                max(fx - fy, 0) * delta[iy, ix + 1]
                + max(fy - fx, 0) * delta[iy + 1, ix]
            )
            self.d.qpos[self.ball_qadr : self.ball_qadr + 3] += (
                self.blade_frame()[1] * h
            )
        mujoco.mj_forward(self.m, self.d)
        return result


def init(coef, tracks, patch):
    global TRACKS, PATCH
    still.ENV = FoldEnv(coef)
    TRACKS = tracks
    PATCH = patch


def field_score(j, row):
    m = metrics(row, j[-1])
    bounds = j[-1]["bounds"]
    if bounds:
        miss = max(
            0, bounds[0] - row["duration"], row["duration"] - bounds[1]
        ) + 2 * int(not row["fell"])
    else:
        miss = max(0, j[-1]["times"][-1] - row["duration"]) + 2 * int(row["fell"])
    return (
        2 * m["rest"]
        + m["drive"]
        + 0.8 * m["return"]
        + 0.8 * m["approach"]
        + 0.5 * m["late"]
        + 8 * miss
    )


def trial(arg):
    core, fold = arg
    still.ENV.fold = fold
    cells = []
    for n, (c, r) in TRACKS.items():
        j = (c, core, n, 0, dict(r, slip_patch=PATCH))
        cells.append(field_score(j, replay.cpu(j, prepare)))
    return cells


def rank(s):
    return float(np.mean(s) + 0.6 * np.max(s))


def main(out, workers):
    read = lambda p: json.loads(p.read_bytes())
    tracks = records()
    rest = MOVING.parent / "rest-roll6"
    current = read(out / "entry-core-fit.json")
    older = read(rest / "excursion-fit.json")
    old = read(PRIOR / "observed-grade-fit.json")
    bank = {
        "prior": old["models"]["opt-6-43"],
        "broad": older["models"][older["selected"]],
        "prefix": current["models"][current["selected"]],
        "cpu-prefix": current["models"][str(current["generations"][-1][0])],
    }
    brake = read(out / "outer-brake-fit.json")
    sc, idx = brake["selected"].split("/")
    patch = brake["patches"][int(idx)]
    coef = float(sc) * np.array(
        read(out / "inferred-slope.json")["models"][brake["outer"]]
    )
    seed = 488023
    rng = np.random.default_rng(seed)
    low = [6, -2, 10, 5, -0.75, -0.85]
    high = [47, 22, 42, 15, 0.75, 0.85]
    pop = [(k, None) for k in bank]
    scores = []
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(coef, tracks, patch)
    ) as pool:
        for g in range(5):
            fresh = []
            if g == 0:
                fresh = pop + [
                    (k, v.tolist())
                    for k in bank
                    for v in rng.uniform(low, high, (78, 6))
                ]
                pop = []
            else:
                ranks = np.argsort([rank(s) for s in scores])
                elite = [i for i in ranks if pop[i][1] is not None][:18]
                for i in rng.choice(elite, 112):
                    k, v = pop[i]
                    q = (
                        np.asarray(v)
                        + rng.normal(size=6)
                        * np.array([5, 3, 5, 2, 0.17, 0.15])
                        * 0.8**g
                    )
                    fresh.append((k, np.clip(q, low, high).tolist()))
            scs = list(pool.map(trial, [(bank[k], v) for k, v in fresh], chunksize=4))
            scores.extend(scs)
            pop.extend(fresh)
            best = int(np.argmin([rank(s) for s in scores]))
            print(g, best, scores[best], flush=True)
    ids = list(
        dict.fromkeys(
            [0, 1, 2, 3, *np.argsort([rank(s) for s in scores])[:22].tolist()]
        )
    )
    init(coef, tracks, patch)
    pairs = []
    dual = {}
    jj = [
        (dict(c, fold=pop[i][1]), bank[pop[i][0]], str(i), 0, dict(r, slip_patch=patch))
        for i in ids
        for c, r in tracks.values()
    ]

    def setup(j):
        still.ENV.fold = j[0]["fold"]
        return prepare(j)

    gpu = replay.gpu(jj, setup)
    for j, b in zip(jj, gpu, strict=True):
        a = replay.cpu(j, setup)
        for z in (a, b):
            z["segments"] = metrics(z, j[-1])
        dual.setdefault(j[2], []).extend([field_score(j, a), field_score(j, b)])
        pairs.append({"id": j[2], "name": j[0]["name"], "cpu": a, "gpu": b})
    selected = min(dual, key=lambda k: rank(dual[k]))
    k, v = pop[int(selected)]
    still.ENV.fold = v
    rec = read(PRIOR / "observed-grade-records.json")
    spin = read(rest / "ink-audit.json")[LIFTED]["all_pairs_omega_local"]
    passed, hist = archive_rows(
        {n: dict(r, slip_patch=patch) for n, r in rec.items()}, bank[k], spin
    )
    save(
        out / "fold-fit.json",
        {
            "seed": seed,
            "total": len(pop),
            "candidates": pop,
            "cpu": scores,
            "dual": dual,
            "selected": selected,
            "core": k,
            "physics": bank[k],
            "fold": v,
            "patch": patch,
            "terrain": coef.tolist(),
            "archive": passed,
        },
    )
    write_rows(out / "fold-paths.jsonl.gz", pairs)
    write_rows(out / "fold-archive.jsonl.gz", hist)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=14)
    a = p.parse_args()
    main(a.out, a.workers)
