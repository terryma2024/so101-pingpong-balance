"""Fit rolling contact and limited relief against both centroid tracks and ball-print rotation."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from check_spin_physics import cpu, gpu
from fit_interior_tilt import DIAGONAL, LIFTED, RIGHT, SIDE, collect, init, records
from settled_roll_study import write_rows
from train_camera_feedback import save

from sim.retention_surface import HALF, surface_height


def parameters(base, vec):
    p = base.copy()
    p[1] = np.clip(base[1] * np.exp(vec[0]), 0.00005, 0.0004)
    p[4:6] = np.clip(base[4:6] + np.asarray(vec[1:3]), -0.95, 0.95).tolist()
    h = np.array(vec[3:])
    grid = np.linspace(-HALF, HALF, 41)
    peak = np.abs(
        surface_height(*np.meshgrid(grid, grid), 0, 0, 0, local_relief=h)
    ).max()
    return p + (h * (0.001 * min(1, 0.5 / max(peak, 1e-12)))).tolist()


def metrics(rec, sim, fit):
    lo, hi = rec["bounds"]
    miss = max(0, lo - sim["duration"], sim["duration"] - hi)
    peak = np.array(rec["xy"])[np.argmax(np.array(rec["xy"])[:, 0])]
    apex = float(np.linalg.norm(peak - sim["peak_x"]))
    vec = np.array(sim["omega"])
    angular = []
    for measurement in fit:
        start, end = measurement["centered_time"]
        ids = (np.arange(len(vec)) / 30 >= start) & (np.arange(len(vec)) / 30 <= end)
        if ids.any():
            angular.append(
                float(
                    np.linalg.norm(
                        vec[ids].mean(0) - measurement["all_pairs_omega_local"]
                    )
                )
            )
        else:
            angular.append(8.0)
    discrepancy = float(np.mean(angular))
    return {
        "rmse_mm": sim["rmse"],
        "peak_mm": apex,
        "fall_s": sim["duration"],
        "miss_s": miss,
        "omega_error": discrepancy,
        "loss": sim["rmse"] + 0.55 * apex + 24 * miss + 6 * discrepancy,
    }


def qualify(check, rec, full, still):
    passed = {}
    for i in check:
        ok = {}
        for n in (RIGHT, LIFTED, DIAGONAL, SIDE):
            lo, hi = rec[n]["bounds"]
            for b in ("cpu", "gpu"):
                sub = [r[b] for r in full if r["id"] == i and r["record"] == n]
                ok[n + "/" + b] = bool(
                    all(r["fell"] for r in sub)
                    and lo - 0.5 <= np.mean([r["duration"] for r in sub]) <= hi + 0.5
                )
        ok["quiet"] = all(
            not r[b]["fell"] for r in still if r["id"] == i for b in ("cpu", "gpu")
        )
        passed[i] = ok
    return passed


def main(out, workers):
    rec = records()
    launch = json.loads((out / "launch.json").read_bytes())
    measured = json.loads((out / "measured-spin.json").read_bytes())
    fits = {
        n: [
            f
            for f in measured[n]["fits"]
            if f["scale"] == 1 and f["focal"] is None and f["interval"][0] > 0
        ]
        for n in (RIGHT, LIFTED)
    }
    rng = np.random.default_rng(635071)
    base = launch["models"]["151/0/0"]
    sigma = np.array([0.5, 0.45, 0.45, *([0.25] * 9)])
    pop = np.vstack([np.zeros(12), rng.normal(size=(127, 12)) * sigma])
    models = {}
    scores = {}
    vectors = {}
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        for gen in range(5):
            ids = []
            for j, vec in enumerate(pop):
                key = f"{gen}-{j:03d}"
                models[key] = parameters(base, vec)
                vectors[key] = vec
                ids.append(key)
            jobs = [
                (rec[n], models[i], 1 if n == RIGHT else launch["omega"]["print"])
                for i in ids
                for n in (RIGHT, LIFTED)
            ]
            rows = list(pool.map(cpu, jobs, chunksize=2))
            for j, i in enumerate(ids):
                cells = [
                    metrics(rec[n], rows[2 * j + k], fits[n])
                    for k, n in enumerate((RIGHT, LIFTED))
                ]
                losses = [c["loss"] for c in cells]
                scores[i] = {
                    "cells": cells,
                    "score": max(losses) + 0.5 * np.mean(losses),
                }
            ranked = sorted(scores, key=lambda i: scores[i]["score"])
            elite = np.stack([vectors[i] for i in ranked[:14]])
            pop = (
                0.35 * elite.mean(0)
                + 0.65 * elite[rng.integers(len(elite), size=96)]
                + rng.normal(size=(96, 12))
                * np.maximum(elite.std(0), sigma * 0.6 ** (gen + 1))
            )
            print(gen, ranked[0], scores[ranked[0]]["score"], flush=True)
    old_ids = launch["models"]
    models.update(old_ids)
    # Rank on the two fit records first; independent records do not change the ranking.
    ordered = sorted(scores, key=lambda i: scores[i]["score"])
    check = list(dict.fromkeys([*ordered[:24], "0-000", *old_ids]))
    jobs = [
        (i, n, s)
        for i in check
        for n in (RIGHT, LIFTED, DIAGONAL, SIDE)
        for s in ([launch["omega"]["print"]] if n == LIFTED else [0, 1])
    ]
    full = collect(jobs, rec, models, workers)
    write_rows(out / "relief-paths.jsonl.gz", full)
    quiet = [n for n in rec if "quiet_s" in rec[n]]
    still = collect([(i, n, 1) for n in quiet for i in check], rec, models, workers)
    write_rows(out / "relief-quiet.jsonl.gz", still)
    passed = qualify(check, rec, full, still)
    accepted = [i for i in check if all(passed[i].values())]
    save(
        out / "relief-fit.json",
        {
            "seed": 635071,
            "models": models,
            "scores": scores,
            "checked": check,
            "pass": passed,
            "accepted": accepted,
        },
    )
    # Evaluate future angular motion for finalists on both engines as a separately inspectable series.
    finalists = list(dict.fromkeys([ordered[0], *accepted[:4], *old_ids]))
    jobs = [(rec[LIFTED], models[i], launch["omega"]["print"]) for i in finalists]
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        a = list(pool.map(cpu, jobs))
    init()
    b = gpu(jobs)
    write_rows(
        out / "relief-spin.jsonl.gz",
        [
            {"model": i, "cpu": x, "gpu": y}
            for i, x, y in zip(finalists, a, b, strict=True)
        ],
    )
    print("accepted", accepted, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=20)
    a = p.parse_args()
    main(a.out, a.workers)
