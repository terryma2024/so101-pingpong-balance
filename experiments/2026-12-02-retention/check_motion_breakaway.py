"""Test a short-lived reduction of starting rolling resistance during recorded wrist motion."""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from dataclasses import replace
from functools import partial
from pathlib import Path

import check_moving_paths as replay
import fit_interior_tilt as still
import numpy as np
from check_outline_rim import RimEnv
from fit_deceleration_surface import height
from fit_entry_fold import field_score
from fit_rest_return import EARLY, PRIOR, metrics, prepare, records
from settled_roll_study import write_rows
from train_camera_feedback import save

from sim.retention_mjwarp import WarpRelease
from sim.train_retention_pulse import outcome


def response(record, params, start, count):
    rate, tau, factor = params
    t, enc = replay.registers(record)
    q = np.stack(
        [np.interp(start + np.arange(count + 1) / 30, t, v) for v in enc.T], axis=1
    )
    speed = 30 * np.max(abs(np.diff(q, axis=0)), axis=1)
    activity = 0.0
    scale = []
    for v in speed:
        activity = max(activity * np.exp(-1 / (30 * tau)), min(1.0, v / rate))
        scale.append(1 - activity * (1 - factor))
    return np.array(scale)


def init(terrain, tracks, spot):
    global TRACKS, SPOT
    still.ENV = RimEnv(0, None, right_surface=partial(height, coef=terrain))
    TRACKS = tracks
    SPOT = spot


def cpu(job):
    j, params = job
    e = prepare(j)
    r = j[-1]
    replay.impose(e)
    base = e.contact_model
    scale = response(j[0]["name"], params, r["start_s"], 300)
    path = [r["pos"]]
    try:
        while True:
            e.contact_model = replace(base, breakaway=base.breakaway * scale[e.tick])
            _, _, fell, end, _ = e.step((0, 0))
            path.append(e.truth[-1].copy())
            if fell or end:
                break
    finally:
        del e._wrist_motion
    return replay.summarize(r, path, e.fall_s if fell else e.horizon_s, bool(fell))


def job(n, p, k, params):
    c, r = TRACKS[n]
    return (c, p, k, 0, dict(r, slip_patch=SPOT)), params


def train(item):
    k, p, params = item
    j = job(EARLY, p, k, params)
    row = cpu(j)
    return field_score(j[0], row)


def main(out, workers):
    def read(f):
        return json.loads(f.read_bytes())

    fit = read(PRIOR / "observed-grade-fit.json")
    surf = read(out / "outer-brake-fit.json")
    a, i = surf["selected"].split("/")
    coef = float(a) * np.array(
        read(out / "inferred-slope.json")["models"][surf["outer"]]
    )
    spot = surf["patches"][int(i)]
    tracks = records()
    labels = fit["accepted"]
    pop = [
        (k, fit["models"][k], params)
        for k in labels
        for params in [
            (35.0, 0.15, 1.0),
            *itertools.product(
                (15.0, 50.0, 90.0), (0.07, 0.25, 0.65), (0.015, 0.14, 0.35)
            ),
        ]
    ]
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(coef, tracks, spot)
    ) as pool:
        scores = list(pool.map(train, pop, chunksize=3))
    ids = list(dict.fromkeys([0, *np.argsort(scores)[:24].tolist()]))
    init(coef, tracks, spot)
    jobs = [job(n, pop[i][1], str(i), pop[i][2]) for i in ids for n in tracks]
    cp = [cpu(j) for j in jobs]
    sources = []
    scales = []
    for j, pars in jobs:
        e = prepare(j)
        s = copy(e)
        s.m, s.d = copy(e.m), copy(e.d)
        sources.append(s)
        scales.append(response(j[0]["name"], pars, j[-1]["start_s"], 300))
    batch = WarpRelease(sources[0], 1, sources[1:])
    paths = [[j[0]["position"]] for j, _ in jobs]
    initial = batch.contacts.numpy()
    for w in batch.worlds:
        replay.impose(w)
    tick = 0
    scales = np.array(scales)
    while not batch.done.all():
        contact = initial.copy()
        contact[:, 2] *= scales[:, tick]
        batch.contacts.assign(contact)
        live = np.flatnonzero(~batch.done)
        batch.step([(0, 0)] * len(jobs), [False] * len(jobs))
        for k in live:
            paths[k].append(batch.worlds[k].truth[-1].copy())
        tick += 1
    rows = []
    rank = {}
    for k, ((j, pars), a, w) in enumerate(zip(jobs, cp, batch.worlds, strict=True)):
        o = outcome(w)
        b = replay.summarize(j[-1], paths[k], o["time_s"], not o["censored"])
        for z in (a, b):
            z["segments"] = metrics(z, j[-1])
        rows.append({"id": j[2], "name": j[0]["name"], "cpu": a, "gpu": b})
        if j[0]["name"] == EARLY:
            rank[j[2]] = max(field_score(j, a), field_score(j, b)) + 0.3 * (
                field_score(j, a) + field_score(j, b)
            )
    best = min(rank, key=rank.get)
    save(
        out / "breakaway-fit.json",
        {
            "hypotheses": [[k, v] for k, _, v in pop],
            "cpu": scores,
            "paired_early": rank,
            "selected": best,
        },
    )
    write_rows(out / "breakaway-paths.jsonl.gz", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=14)
    a = p.parse_args()
    main(a.out, a.workers)
