"""Vary the terminal slope around the frozen rolling-contact fit and check both recorded event windows."""

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import check_moving_paths as replay
import fit_return_contact as contact
import fit_tip_exit as tip
import numpy as np
from check_excursion_lobe import LIFTED, archive_rows
from fit_rest_return import MOVING, PRIOR, prepare
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_return_axis import read


def init(out, prior):
    global PATCH_PARAMS, START
    tip.init(out, prior)
    fit = read(out / "refined-contact-fit.json")
    PATCH_PARAMS = fit["params"][fit["selected"]]
    START = np.array(read(out / "late-fit.json")["params"][fit["late_surface"]])


def physics(params):
    contact.CORE = tip.environment(params)
    return contact.physics(PATCH_PARAMS)


def paired_trial(change):
    onset, width, slope = change
    params = START.copy()
    params[:3] += [onset, width, slope]
    physics(params)
    jobs = contact.jobs(PATCH_PARAMS)
    gpu = replay.gpu(jobs, prepare)
    rows = []
    for j, b in zip(jobs, gpu, strict=True):
        a = replay.cpu(j, prepare)
        for v in (a, b):
            v.update(contact.score(v, j))
        rows.append({"name": j[0]["name"], "gpu": b, "cpu": a})
    return rows


def main(out, prior, workers):
    init(out, prior)
    changes = [
        [0, 0, 0],
        *map(list, itertools.product((-7, -4, -2, 1), (-2, 2), (-0.019, 0.0, 0.015))),
    ]
    with ProcessPoolExecutor(
        workers,
        mp_context=get_context("spawn"),
        initializer=init,
        initargs=(out, prior),
    ) as pool:
        results = list(pool.map(paired_trial, changes))

    def score(i):
        return contact.rank([r[e] for r in results[i] for e in ("cpu", "gpu")])

    best = min(range(len(changes)), key=score)
    params = START.copy()
    params[:3] += changes[best]
    core, patch = physics(params)
    rec = read(PRIOR / "observed-grade-records.json")
    spin = read(MOVING.parent / "rest-roll6/ink-audit.json")[LIFTED][
        "all_pairs_omega_local"
    ]
    archive, hist = archive_rows(
        {n: dict(r, slip_patch=patch) for n, r in rec.items()}, core, spin
    )
    save(
        out / "terminal-fit.json",
        {
            "start": START.tolist(),
            "changes": changes,
            "selected": best,
            "params": params.tolist(),
            "patch_params": PATCH_PARAMS,
            "archive": archive,
        },
    )
    write_rows(
        out / "terminal-paths.jsonl.gz",
        [dict(id=i, **r) for i, rr in enumerate(results) for r in rr],
    )
    write_rows(out / "terminal-archive.jsonl.gz", hist)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prior", type=Path, default=MOVING.parent / "entry-motion6")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    main(a.out, a.prior, a.workers)
