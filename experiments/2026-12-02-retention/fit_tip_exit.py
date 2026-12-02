"""Fit distal cross-lobe grade from the late EARLY roll, using a common continuous surface for all releases."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import check_moving_paths as replay
import check_return_corridors as prev
import fit_cross_lobe as outer
import fit_interior_tilt as still
import fit_launch_twist as twist
import numpy as np
from check_excursion_lobe import LIFTED, archive_rows
from fit_rest_return import EARLY, MOVING, PRIOR, metrics, prepare
from settled_roll_study import write_rows
from train_camera_feedback import save


def bend(x, y, params):
    start, width, right, tip = params
    u = np.clip((y - start) / width, 0, 1)
    w = u**2 * (3 - 2 * u)
    # The integral of the smoothstep ramps the tip slope without an impulse at either join.
    length = np.maximum(y - start - width, 0) + width * (u**3 - 0.5 * u**4)
    v = np.clip((x + 4) / 26, 0, 1)
    return 0.001 * v**2 * (3 - 2 * v) * (tip * length + right * (x - 64) * w)


def late_bend(x, y, params):
    start, width, tip, lateral, centre = params
    u = np.clip((y - start) / width, 0, 1)
    w = u**2 * (3 - 2 * u)
    length = np.maximum(y - start - width, 0) + width * (u**3 - 0.5 * u**4)
    # A shallow trough follows the heading in the terminal side-camera track.
    distance = x - (centre - 0.85 * (y - 65))
    # Limit the transverse rise away from the observed corridor.
    rise = lateral * (1 - np.exp(-0.5 * (distance / 18) ** 2))
    q = np.clip((x + 15) / 25, 0, 1)
    return 0.001 * q**2 * (3 - 2 * q) * (2.15 * np.tanh(tip * length / 2.15) + rise * w)


class TipEnv(twist.TwistEnv):
    def __init__(self, width, coef, tip):
        self.tip = tip
        self.bend = late_bend if len(tip) == 5 else bend
        super().__init__(width, coef)
        self.tip_grid = self.bend(*self.grid, tip)

    def outer(self, point):
        return super().outer(point) + self.bend(*(point * 1000), self.tip)

    def central_delta(self):
        return super().central_delta() + self.tip_grid


def init(out, prior):
    global OUTER, TWIST
    outer.init(prior)
    old = json.loads((out / "twist-fit.json").read_bytes())
    cfg = old["finalists"][old["selected"]]
    OUTER = json.loads((out / "surface-fit.json").read_bytes())["params"][cfg["outer"]]
    TWIST = cfg["params"]


def environment(params):
    still.ENV = TipEnv(*OUTER, params)
    return twist.set_trial(TWIST)


def trial(params, dual=False):
    core = environment(params)
    jobs = [
        (c, core, 0, 0, dict(r, slip_patch=prev.PATCH)) for c, r in prev.TRACK.values()
    ]
    gpu = replay.gpu(jobs, prepare) if dual else [None, None]
    rows = []
    for j, b in zip(jobs, gpu, strict=True):
        a = replay.cpu(j, prepare)
        r = j[-1]
        n = j[0]["name"]
        pair = {"cpu": a}
        if b is not None:
            pair["gpu"] = b
        for v in pair.values():
            v["segments"] = metrics(v, r)
            # All candidates share the same near-centre geometry. Rank terminal direction and support.
            end = r["times"][-1]
            valid = np.flatnonzero(np.asarray(r["times"]) <= min(end, v["duration"]))
            final = np.asarray(v["prediction"])[1:][valid[-1]]
            dist = float(np.linalg.norm(final - np.asarray(r["xy"])[-1]))
            if n == EARLY:
                lo, hi = r["bounds"]
                miss = (
                    max(0, lo - v["duration"], v["duration"] - hi) if v["fell"] else 3
                )
            else:
                miss = max(0, end - v["duration"]) + int(v["fell"])
            v["cost"] = 0.55 * v["segments"]["late"] + 0.25 * dist + 16 * miss
        rows.append({"name": n, **pair})
    return rows


def main(out, prior, workers, late=False):
    rng = np.random.default_rng(519097)
    controls = [35.0, 15.0, 0.0, 0.0]
    low = [26, 7, -0.004, -0.030]
    high = [45, 24, 0.025, -0.002]
    scale = [3, 3, 0.003, 0.003]
    prefix = "tip"
    if late:
        prefix = "late"
        controls = [55, 10, 0, 0, 55]
        low = [42, 3, -0.145, 0, 40]
        high = [69, 18, -0.017, 1.4, 72]
        scale = [3, 2, 0.012, 0.16, 4]
    pop = [controls, *rng.uniform(low, high, (69, len(low))).tolist()]
    with ProcessPoolExecutor(workers, initializer=init, initargs=(out, prior)) as pool:
        responses = list(pool.map(trial, pop))
        score = [sum(r["cpu"]["cost"] for r in rr) for rr in responses]
        elite = np.array(pop)[np.argsort(score)[:12]]
        extra = np.clip(
            elite[rng.integers(12, size=42)] + rng.normal(size=(42, len(low))) * scale,
            low,
            high,
        )
        pop.extend(extra.tolist())
        responses.extend(pool.map(trial, extra))
    scores = [sum(r["cpu"]["cost"] for r in rr) for rr in responses]
    # Check more than one CPU trajectory regime on the second solver.
    ids = list(
        dict.fromkeys(
            [0, *np.argsort(scores)[:11].tolist(), *np.argsort(scores)[11::10].tolist()]
        )
    )
    init(out, prior)
    paired = {}
    paths = []
    for i in ids:
        rr = trial(pop[i], True)
        paired[i] = sum(
            max(r[e]["cost"] for e in ("cpu", "gpu"))
            + 0.2 * min(r[e]["cost"] for e in ("cpu", "gpu"))
            for r in rr
        )
        paths.extend(dict(r, id=i) for r in rr)
    best = min(paired, key=paired.get)
    core = environment(pop[best])
    arch = json.loads((PRIOR / "observed-grade-records.json").read_bytes())
    spin = json.loads((MOVING.parent / "rest-roll6/ink-audit.json").read_bytes())[
        LIFTED
    ]["all_pairs_omega_local"]
    passed, historical = archive_rows(
        {n: dict(r, slip_patch=prev.PATCH) for n, r in arch.items()}, core, spin
    )
    save(
        out / f"{prefix}-fit.json",
        {
            "seed": 519097,
            "params": pop,
            "cpu_scores": scores,
            "paired_scores": paired,
            "selected": best,
            "archive": passed,
        },
    )
    write_rows(out / f"{prefix}-paths.jsonl.gz", paths)
    write_rows(out / f"{prefix}-archive.jsonl.gz", historical)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prior", type=Path, default=MOVING.parent / "entry-motion6")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--late", action="store_true")
    a = p.parse_args()
    main(a.out, a.prior, a.workers, a.late)
