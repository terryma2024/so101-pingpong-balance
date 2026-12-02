"""Estimate a continuous fan height correction from short measured rolls across the central square, right lobe and tip."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import check_moving_paths as replay
import check_return_corridors as prev
import fit_interior_tilt as still
import numpy as np
from check_excursion_lobe import LIFTED, archive_rows
from fit_deceleration_surface import smooth
from fit_entry_fold import FoldEnv, field_score
from fit_rest_return import EARLY, MOVING, PRIOR, STEP, metrics, prepare
from settled_roll_study import write_rows
from train_camera_feedback import save

DT = 0.30
CENTRES = np.array([(x, y) for x in (25, 50, 75, 97) for y in (-12, 8, 28, 50, 75, 96)])


def basis(xy, width):
    xy = np.asarray(xy)
    offsets = (xy[..., None, :] - CENTRES) / [width * 1.3, width]
    # Preserve the supported ball and previous calibration within 14 mm of the fan centre.
    t = np.clip((np.linalg.norm(xy, axis=-1) - 14) / 26, 0, 1)
    return (t * t * (3 - 2 * t))[..., None] * np.exp(-0.5 * np.sum(offsets**2, axis=-1))


def init(prior):
    global BAND, CORE, BASE
    prev.init(prior)
    fit = json.loads((prior / "corridor-fit.json").read_bytes())
    model, BAND = fit["items"][fit["selected"]]
    CORE = prev.CORES[model]
    BASE = partial(prev.surface, step=prev.TARGET[0], early=prev.TARGET[1], band=BAND)


class CrossLobeEnv(FoldEnv):
    def __init__(self, width, coef):
        self.width_mm = width
        self.coef = np.array(coef)
        super().__init__(None, outer_surface=self.outer)
        self.fold = prev.FOLD["fold"]
        xy = np.stack(self.grid, axis=-1)
        self.extra = basis(xy, width) @ self.coef / 1000

    def outer(self, point):
        return (
            BASE(point) + float(basis(point * 1000, self.width_mm) @ self.coef) / 1000
        )

    def central_delta(self):
        return super().central_delta() + self.extra


def shots():
    out = []
    for name, (_, r) in prev.TRACK.items():
        t = r["start_s"] + np.array(r["times"])
        xy = np.array(r["xy"])
        mt, enc = replay.registers(name)
        # Start after both wrists have stopped. Last STEP start tests the observed parked ball.
        cuts = np.arange(1.25, 4.11 if name == EARLY else 3.61, 0.25)
        for i, at in enumerate(cuts):
            mask = (mt >= at - 0.13) & (mt <= at + DT + 0.10)
            if np.ptp(enc[mask], axis=0).any():
                raise ValueError("moving wrist in stationary replay")
            pos, vel = smooth(t, xy, at, 0.26)
            q = np.asarray(r["q"]).copy()
            q[[4, 3]] += (enc[mask][0] - r["initial"]) * 360 / 4095
            ts = np.arange(1, 10) / 30
            points = np.stack([smooth(t, xy, at + tt, 0.26)[0] for tt in ts])
            out.append(
                {
                    "name": name,
                    "cut": float(at),
                    "split": "fit" if i % 2 == 0 else "check",
                    "pos": pos.tolist(),
                    "v": vel.tolist(),
                    "q": q.tolist(),
                    "times": ts.tolist(),
                    "xy": points.tolist(),
                    "horizon": DT,
                    "observed_grade_delta": r["observed_grade_delta"],
                    "slip_patch": prev.PATCH,
                }
            )
    return out


def local(rows, dual=False):
    jobs = [(r, CORE, 1.0) for r in rows]
    cpu = [still.cpu(j) for j in jobs]
    result = [
        {"name": r["name"], "cut": r["cut"], "split": r["split"], "cpu": a}
        for r, a in zip(rows, cpu, strict=True)
    ]
    if dual:
        for v, g in zip(result, still.gpu(jobs), strict=True):
            v["gpu"] = g
    return result


def increment(tracks, replayed, width, penalty):
    design = []
    target = []
    for r, run in zip(tracks, replayed, strict=True):
        if r["split"] != "fit":
            continue
        observed = np.array([r["pos"], *r["xy"]])
        predicted = np.asarray(run["cpu"]["prediction"])
        # Integrate the slope effect on displacement with weight (T-t). A hollow rolling
        # ball has effective tangential inertia 5m/3. Actual candidate ranking replays contacts.
        path = 0.5 * (observed + predicted)
        weights = np.linspace(1, 0, len(path))
        weights[[0, -1]] *= 0.5
        weights /= weights.sum()
        grad = np.stack(
            [
                (basis(path + d * 0.1, width) - basis(path - d * 0.1, width)) / 0.2
                for d in np.eye(2)
            ],
            axis=1,
        )
        design.extend(np.einsum("i,ijk->jk", weights, grad))
        target.extend(-(observed[-1] - predicted[-1]) * (5 / 3) / (0.5 * 9810 * DT**2))
    a = np.asarray(design)
    return np.linalg.solve(a.T @ a + np.eye(a.shape[1]) * penalty**2, a.T @ target)


def evaluate(item):
    width, coef = item
    still.ENV = CrossLobeEnv(width, coef)
    return local(shots())


def rank(rows, split, engine="cpu"):
    return float(
        np.mean(
            [
                np.mean(
                    [
                        r[engine]["rmse"]
                        for r in rows
                        if r["name"] == n and r["split"] == split
                    ]
                )
                for n in (EARLY, STEP)
            ]
        )
    )


def bound(coef, width):
    # Bound relief across the playable footprint, including regions away from the two tracks.
    g = np.arange(-100, 101, 4.0)
    xy = np.stack(np.meshgrid(g, g), axis=-1)
    peak = np.max(abs(basis(xy, width) @ coef))
    return coef * min(1.0, 2.4 / max(peak, 1e-12))


def main(out, prior, workers):
    out.mkdir(exist_ok=True, parents=True)
    init(prior)
    tracks = shots()
    save(out / "optical-shots.json", tracks)
    zero = [0.0] * len(CENTRES)
    params = [(22, zero)]
    rows = [evaluate(params[0])]
    with ProcessPoolExecutor(workers, initializer=init, initargs=(prior,)) as pool:
        for stage in range(2):
            population = []
            if stage == 0:
                parents = [(0, w) for w in (12, 20, 30)]
            else:
                parents = [
                    (int(i), params[i][0])
                    for i in np.argsort([rank(r, "fit") for r in rows])[:4]
                ]
            for idx, width in parents:
                for penalty in (0.012, 0.045):
                    dc = increment(tracks, rows[idx], width, penalty)
                    for gain in (0.55, 1.0, 1.55):
                        coeff = bound(np.array(params[idx][1]) + gain * dc, width)
                        population.append((width, coeff.tolist()))
            params.extend(population)
            rows.extend(pool.map(evaluate, population))
    scores = [rank(r, "fit") for r in rows]
    ids = list(dict.fromkeys([0, *np.argsort(scores)[:5].tolist()]))
    detailed = []
    full = []
    paired = {}
    for i in ids:
        still.ENV = CrossLobeEnv(*params[i])
        loc = local(tracks, True)
        detailed.extend(dict(r, id=i) for r in loc)
        paired[i] = max(rank(loc, "fit", k) for k in ("cpu", "gpu"))
        jobs = [
            (c, CORE, i, 0, dict(r, slip_patch=prev.PATCH))
            for c, r in prev.TRACK.values()
        ]
        for j, b in zip(jobs, replay.gpu(jobs, prepare), strict=True):
            a = replay.cpu(j, prepare)
            for v in (a, b):
                v["segments"] = metrics(v, j[-1])
                v["score"] = field_score(j, v)
            full.append({"id": i, "name": j[0]["name"], "cpu": a, "gpu": b})
    best = min(paired, key=paired.get)
    still.ENV = CrossLobeEnv(*params[best])
    arch = json.loads((PRIOR / "observed-grade-records.json").read_bytes())
    spin = json.loads((MOVING.parent / "rest-roll6/ink-audit.json").read_bytes())[
        LIFTED
    ]["all_pairs_omega_local"]
    passed, historical = archive_rows(
        {n: dict(r, slip_patch=prev.PATCH) for n, r in arch.items()}, CORE, spin
    )
    save(
        out / "surface-fit.json",
        {
            "params": params,
            "fit_scores": scores,
            "paired_fit": paired,
            "selected": best,
            "archive": passed,
        },
    )
    write_rows(out / "short-replays.jsonl.gz", detailed)
    write_rows(out / "from-rest.jsonl.gz", full)
    write_rows(out / "historical.jsonl.gz", historical)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prior", type=Path, default=MOVING.parent / "entry-motion6")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    main(a.out, a.prior, a.workers)
