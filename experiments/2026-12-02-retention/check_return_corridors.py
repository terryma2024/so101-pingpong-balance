"""Test continuous interpolation of two trajectory-inferred right-lobe heights before the recorded paths separate."""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import check_moving_paths as replay
import fit_interior_tilt as still
import numpy as np
import recorded_takeover
from check_excursion_lobe import LIFTED, archive_rows
from check_outline_rim import RimEnv
from fit_deceleration_surface import basis
from fit_entry_fold import FoldEnv, field_score
from fit_rest_return import EARLY, MOVING, PRIOR, STEP, metrics, prepare, records
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_moving_return import draws
from train_printed_feedback import spec


def surface(point, step, early, band):
    x, y = point * 1000
    threshold, width, scale, inclination = band
    fraction = np.clip((y - threshold - inclination * (x - 70)) / width + 0.5, 0, 1)
    fraction = fraction**2 * (3 - 2 * fraction)
    # Blend actual heights to avoid introducing separate force laws for the two recordings.
    return float(basis((x, y)) @ (step + fraction * (scale * early - step))) / 1000


def init(out):
    global TARGET, TRACK, PATCH, CORES, FOLD
    fits = json.loads((out / "inferred-slope.json").read_bytes())["models"]
    brake = json.loads((out / "outer-brake-fit.json").read_bytes())
    scale, i = brake["selected"].split("/")
    PATCH = brake["patches"][int(i)]
    TARGET = (
        float(scale) * np.array(fits[brake["outer"]]),
        np.array(fits["early-0.34-0.016"]),
    )
    FOLD = json.loads((out / "fold-fit.json").read_bytes())
    old = json.loads((MOVING.parent / "rest-roll6/excursion-fit.json").read_bytes())
    CORES = {"original": old["models"][old["selected"]], "fold": FOLD["physics"]}
    TRACK = records()


def environment(core, band):
    shape = partial(surface, step=TARGET[0], early=TARGET[1], band=band)
    if core == "fold":
        still.ENV = FoldEnv(TARGET[0], right_surface=shape)
        still.ENV.fold = FOLD["fold"]
    else:
        still.ENV = RimEnv(0, None, right_surface=shape)


def run(item, dual=False):
    core, band = item
    environment(core, band)
    jobs = [
        (c, CORES[core], core, 0, dict(r, slip_patch=PATCH)) for c, r in TRACK.values()
    ]
    gpu = replay.gpu(jobs, prepare) if dual else [None] * len(jobs)
    rows = []
    for j, g in zip(jobs, gpu, strict=True):
        a = replay.cpu(j, prepare)
        result = {"name": j[0]["name"], "cpu": a}
        if g is not None:
            result["gpu"] = g
        for k in ("cpu", "gpu"):
            if k in result:
                result[k]["segments"] = metrics(result[k], j[-1])
                result[k]["score"] = field_score(j, result[k])
        rows.append(result)
    return rows


def score(rows, keys):
    return float(sum(max(r[k]["score"] for k in keys) for r in rows))


def main(out, workers):
    # The first threshold is outside the physical fan, preserving the STEP-only control.
    bands = [
        (200, 10, 1, 0),
        *itertools.product((9, 15, 21), (6, 15), (0.45, 1.0), (0, 0.45)),
    ]
    items = list(itertools.product(("original", "fold"), bands))
    with ProcessPoolExecutor(workers, initializer=init, initargs=(out,)) as pool:
        fits = list(pool.map(run, items))
    rank = [score(r, ("cpu",)) for r in fits]
    ids = list(dict.fromkeys([0, len(bands), *np.argsort(rank)[:8].tolist()]))
    init(out)
    paired = {i: run(items[i], True) for i in ids}
    best = min(ids, key=lambda i: score(paired[i], ("cpu", "gpu")))
    core, band = items[best]
    environment(core, band)
    arch = json.loads((PRIOR / "observed-grade-records.json").read_bytes())
    spin = json.loads((MOVING.parent / "rest-roll6/ink-audit.json").read_bytes())[
        LIFTED
    ]["all_pairs_omega_local"]
    gates, historical = archive_rows(
        {n: dict(r, slip_patch=PATCH) for n, r in arch.items()}, CORES[core], spin
    )
    save(
        out / "corridor-fit.json",
        {
            "items": items,
            "cpu_scores": rank,
            "paired_scores": {
                str(i): score(r, ("cpu", "gpu")) for i, r in paired.items()
            },
            "selected": best,
            "archive": gates,
        },
    )
    write_rows(
        out / "corridor-paths.jsonl.gz",
        [dict(r, id=i) for i, rr in paired.items() for r in rr],
    )
    write_rows(out / "corridor-archive.jsonl.gz", historical)


def active_init(out, core, band):
    init(out)
    recorded_takeover.init_worker()
    environment(core, band)
    recorded_takeover.ENV = still.ENV


def active(out, workers, horizon):
    init(out)
    fit = json.loads((out / "corridor-fit.json").read_bytes())
    core, band = fit["items"][fit["selected"]]
    seed = 725813
    cases = []
    for c, _, _, spin, delay in draws(
        MOVING, ["opt-6-43"], [EARLY, STEP], seed, [0, 1, 2, 3, 4, 5] * 2
    ):
        p = CORES[core].copy()
        p[4:6] = (np.array(p[4:6]) + c["grade_delta"]).tolist()
        cases.append((dict(c, slip_patch=PATCH), p, core, spin, delay))
    policy = json.loads((MOVING / "joint-policy.json").read_bytes())
    save(out / "corridor-control-inputs.json", {"seed": seed, "cases": spec(cases)})
    rows = paired(
        cases,
        [("fixed", None), ("joint", policy)],
        horizon,
        workers,
        initialize=partial(active_init, out, core, band),
    )
    file = "corridor-control.jsonl.gz" if horizon == 60 else "corridor-long.jsonl.gz"
    write_rows(out / file, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--controls", action="store_true")
    p.add_argument("--horizon", type=int, choices=(60, 300), default=60)
    a = p.parse_args()
    if a.controls:
        active(a.out, a.workers, a.horizon)
    else:
        main(a.out, a.workers)
