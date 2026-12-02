"""Replay measured angular state and compare time, path and subsequent ball-print motion."""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path

import fit_interior_tilt as replay
import numpy as np
from fit_interior_tilt import LIFTED, records, score
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_empty_level import PRIOR

from sim.retention_mjwarp import WarpRelease
from sim.train_retention_pulse import outcome


def states(out):
    data = json.loads((out / "measured-spin.json").read_bytes())[LIFTED]["fits"]
    causal = [r for r in data if r["interval"][1] == -0.04]
    central = next(
        r
        for r in causal
        if r["interval"][0] == -0.31 and r["focal"] is None and r["scale"] == 1
    )
    omega = {"print": central["all_pairs_omega_local"], "zero": 0.0, "rolling": 1.0}
    for i, r in enumerate(causal):
        omega[f"fit-{i}"] = r["all_pairs_omega_local"]
    return omega


def motion(env, world):
    _, n, u, w = env.blade_frame()
    return (np.array([u, w, n]) @ world).tolist()


def cpu(job):
    r, p, spin = job
    replay.reset(r, p, spin)
    e = replay.ENV
    path = [r["pos"]]
    omega = []
    while True:
        omega.append(
            motion(
                e,
                e.d.xmat[e.ball_body].reshape(3, 3)
                @ e.d.qvel[e.ball_vadr + 3 : e.ball_vadr + 6],
            )
        )
        _, _, fell, end, _ = e.step((0.0, 0.0))
        path.append(e.truth[-1].copy())
        if fell or end:
            break
    return dict(
        score(r, path, e.fall_s if fell else e.horizon_s, bool(fell)), omega=omega
    )


def gpu(jobs):
    src = []
    for r, p, spin in jobs:
        replay.reset(r, p, spin)
        env = replay.ENV
        e = copy(env)
        e.m, e.d = copy(env.m), copy(env.d)
        src.append(e)
    batch = WarpRelease(src[0], 1, src[1:])
    paths = [[r["pos"]] for r, _, _ in jobs]
    angular = [[] for r in jobs]
    bases = []
    for e in src:
        _, n, u, w = e.blade_frame()
        bases.append(np.array([u, w, n]))
    ball_body = src[0].ball_body
    angular_dofs = slice(src[0].ball_vadr + 3, src[0].ball_vadr + 6)
    while not batch.done.all():
        live = np.flatnonzero(~batch.done)
        mats = batch.data.xmat.numpy()[:, ball_body].reshape(-1, 3, 3)
        vel = batch.data.qvel.numpy()[:, angular_dofs]
        omegas = np.einsum("nij,njk,nk->ni", bases, mats, vel)
        for i in live:
            angular[i].append(omegas[i].tolist())
        batch.step([(0, 0)] * len(src), [False] * len(src))
        for i in live:
            paths[i].append(batch.worlds[i].truth[-1].copy())
    rows = []
    for (r, _, _), path, vec, w in zip(jobs, paths, angular, batch.worlds, strict=True):
        res = outcome(w)
        rows.append(dict(score(r, path, res["time_s"], not res["censored"]), omega=vec))
    return rows


def main(out, workers):
    old = PRIOR.parent / "interior-tilt6"
    ids = json.loads((old / "selection.json").read_bytes())["all_six"]
    models = json.loads((old / "models.json").read_bytes())
    r = records()[LIFTED]
    track = json.loads((out / "radius-track.json").read_bytes())["tracks"][LIFTED]
    vel = {"archive-3": r["v"]}
    for k in ("3", "4", "5", "6"):
        vel[f"radius-{k}"] = track["velocity"][k]["new"]
        vel[f"archive-{k}"] = track["velocity"][k]["old"]
    spins = states(out)
    manifest = [
        (m, v, k)
        for m, v, k in itertools.product(ids, vel, spins)
        if v in ("archive-3", "radius-3") or k == "print"
    ]
    jobs = [(dict(r, v=vel[v]), models[m], spins[k]) for m, v, k in manifest]
    with ProcessPoolExecutor(workers, initializer=replay.init) as pool:
        a = list(pool.map(cpu, jobs, chunksize=2))
    replay.init()
    b = []
    for j in range(0, len(jobs), 54):
        b.extend(gpu(jobs[j : j + 54]))
    write_rows(
        out / "fixed.jsonl.gz",
        [
            {"model": m, "velocity": v, "spin": k, "cpu": x, "gpu": y}
            for (m, v, k), x, y in zip(manifest, a, b, strict=True)
        ],
    )
    save(
        out / "launch.json",
        {
            "velocity": vel,
            "omega": spins,
            "models": {m: models[m] for m in ids},
            "record": r,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    main(a.out, a.workers)
