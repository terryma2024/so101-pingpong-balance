"""Fit a shared central twist with full recorded wrist motion and an optical cross-lobe surface."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import check_moving_paths as replay
import check_return_corridors as prev
import fit_cross_lobe as outer
import fit_interior_tilt as still
import numpy as np
from check_excursion_lobe import LIFTED, archive_rows
from fit_rest_return import EARLY, MOVING, PRIOR, metrics, prepare
from settled_roll_study import write_rows
from train_camera_feedback import save


class TwistEnv(outer.CrossLobeEnv):
    def central_delta(self):
        return super().central_delta() + self.twist_height


def set_trial(params):
    cx, cy, sx, sy, amplitude, offset, grade, drag = params
    x, y = still.ENV.grid
    u, v = (x - cx) / sx, (y - cy) / sy
    taper = (np.maximum(0, 1 - (x / 60) ** 2) * np.maximum(0, 1 - (y / 60) ** 2)) ** 2
    still.ENV.twist_height = (
        amplitude * 0.001 * taper * (u + offset) * v * np.exp(-0.5 * (u * u + v * v))
    )
    p = outer.CORE.copy()
    p[5] += grade
    p[1] *= np.exp(drag)
    return p


def cell(n, r, v):
    s = metrics(v, r)
    t = np.asarray(r["times"]) + r["start_s"]
    y = np.asarray(v["prediction"])[1:, 1]
    entry = (t > 0.75) & (t < 1.58)
    dy = float(np.mean((y[entry] - np.asarray(r["xy"])[entry, 1]) ** 2) ** 0.5)
    if n == EARLY:
        lo, hi = r["bounds"]
        miss = max(0, lo - v["duration"], v["duration"] - hi) if v["fell"] else 2.5
    else:
        miss = (r["horizon"] - v["duration"] + 1.0) if v["fell"] else 0
    return (
        4 * s["rest"]
        + s["drive"]
        + 0.9 * s["return"]
        + 1.6 * dy
        + 0.55 * s["approach"]
        + 0.52 * s["late"]
        + 14 * miss
    )


def init(out, prior, key):
    outer.init(prior)
    f = json.loads((out / "surface-fit.json").read_bytes())
    still.ENV = TwistEnv(*f["params"][key])


def trial(params):
    core = set_trial(params)
    costs = []
    for c, r in prev.TRACK.values():
        job = (c, core, 0, 0, dict(r, slip_patch=prev.PATCH))
        costs.append(cell(c["name"], r, replay.cpu(job, prepare)))
    return 0.5 * sum(costs) + max(costs)


def main(out, prior, workers):
    import gzip

    with gzip.open(out / "from-rest.jsonl.gz", "rt") as f:
        previous = list(map(json.loads, f))
    orig = json.loads((out / "surface-fit.json").read_bytes())

    # Include reference, best short fit, and alternatives that trade EARLY accuracy against STEP.
    def loss(i, e):
        return sum(r[e]["score"] for r in previous if r["id"] == i)

    ids = list(
        dict.fromkeys(
            [
                0,
                orig["selected"],
                *(
                    min({r["id"] for r in previous}, key=lambda i: loss(i, e))
                    for e in ("cpu", "gpu")
                ),
                *sorted(orig["paired_fit"], key=lambda i: orig["paired_fit"][i])[:2],
            ]
        )
    )
    ids = list(dict.fromkeys(map(int, ids)))
    # Include the shortest EARLY trajectory error on either engine among the jointly checked surfaces.
    ids.extend(
        r["id"]
        for e in ("cpu", "gpu")
        for r in [
            min(
                (v for v in previous if v["name"] == EARLY),
                key=lambda v: v[e]["segments"]["late"],
            )
        ]
        if r["id"] not in ids
    )
    rng = np.random.default_rng(744731)
    low = np.array([-7, -5, 4, 4, -1.1, -1.5, -0.28, -0.4])
    high = np.array([41, 17, 28, 22, 1.1, 1.5, 0.28, 0.4])
    scale = np.array([5, 3, 3, 3, 0.15, 0.25, 0.04, 0.06])
    bank = {}
    paths = []
    order = {}
    for key in ids:
        pop = [np.array([12, 5, 12, 9, 0, 0, 0, 0])]
        score = []
        with ProcessPoolExecutor(
            workers, initializer=init, initargs=(out, prior, key)
        ) as pool:
            for generation in range(5):
                if not score:
                    fresh = pop + list(rng.uniform(low, high, (127, len(low))))
                    pop = []
                else:
                    elite = np.array(pop)[np.argsort(score)[:14]]
                    a, b, c = elite[rng.integers(len(elite), size=(3, 72))]
                    fresh = np.clip(
                        a
                        + rng.uniform(0, 0.65, (len(a), 1)) * (b - c)
                        + rng.normal(size=a.shape) * scale * (0.80 ** (generation - 1)),
                        low,
                        high,
                    )
                score.extend(pool.map(trial, fresh, chunksize=3))
                pop.extend(fresh)
        keep = list(dict.fromkeys([0, *np.argsort(score)[:10].tolist()]))
        # Run all finalists for one surface in a single GPU batch (each gets its own height field).
        init(out, prior, key)
        jobs = []
        for i in keep:
            for c, r in prev.TRACK.values():
                j = (c, set_trial(pop[i]), i, 0, dict(r, slip_patch=prev.PATCH))
                jobs.append(j)

        def setup(j, choices=pop):
            set_trial(choices[j[2]])
            return prepare(j)

        g = replay.gpu(jobs, setup)
        for i in keep:
            label = f"{key}/{i}"
            bank[label] = {
                "outer": key,
                "params": pop[i].tolist(),
                "cpu_score": score[i],
            }
            subs = []
            for j, b in zip(jobs, g, strict=True):
                if j[2] != i:
                    continue
                a = replay.cpu(j, setup)
                for v in (a, b):
                    v["segments"] = metrics(v, j[-1])
                    v["cost"] = cell(j[0]["name"], j[-1], v)
                subs.append(max(a["cost"], b["cost"]))
                paths.append({"name": j[0]["name"], "id": label, "cpu": a, "gpu": b})
            order[label] = 0.5 * sum(subs) + max(subs)
        print(
            "outer",
            key,
            "tested",
            len(pop),
            "best",
            min(order, key=order.get),
            flush=True,
        )
    best = min(order, key=order.get)
    choice = bank[best]
    init(out, prior, choice["outer"])
    core = set_trial(choice["params"])
    arch = json.loads((PRIOR / "observed-grade-records.json").read_bytes())
    spin = json.loads((MOVING.parent / "rest-roll6/ink-audit.json").read_bytes())[
        LIFTED
    ]["all_pairs_omega_local"]
    passed, hist = archive_rows(
        {n: dict(r, slip_patch=prev.PATCH) for n, r in arch.items()}, core, spin
    )
    save(
        out / "twist-fit.json",
        {
            "seed": 744731,
            "outer_ids": ids,
            "candidates_per_outer": len(pop),
            "finalists": bank,
            "scores": order,
            "selected": best,
            "archive": passed,
        },
    )
    write_rows(out / "twist-paths.jsonl.gz", paths)
    write_rows(out / "twist-archive.jsonl.gz", hist)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--prior", type=Path, default=MOVING.parent / "entry-motion6")
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    main(a.out, a.prior, a.workers)
