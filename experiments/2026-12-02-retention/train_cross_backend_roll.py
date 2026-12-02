"""Select roll during the recorded lift by worst CPU/GPU training retention."""

import argparse
import gzip
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path

import numpy as np
from fit_rolling_paths import LIFTED, PREVIOUS
from recorded_takeover import init_worker, prepare_takeover
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_rolling_feedback import simulate, variant

from sim import eval_retention as ev
from sim.retention_mjwarp import WarpRelease
from sim.train_retention_pulse import FixedWrist, finish_batch, outcome


def paired(cases, policies, horizon, workers, *, initialize=init_worker):
    tasks = [
        (anchor, p, m, s, d, label, cfg, horizon)
        for anchor, p, m, s, d in cases
        for label, cfg in policies
    ]
    with ProcessPoolExecutor(workers, initializer=initialize) as pool:
        cpu = list(pool.map(simulate, tasks))
    worlds, actors = gpu_rollouts(cases, policies, horizon, initialize)
    rows = []
    for r, w, actor in zip(cpu, worlds, actors, strict=True):
        result = outcome(w)
        if "approach_tick" in r:
            result.update(actor.guard_approach.report())
        if "lateral_tick" in r:
            result["lateral_tick"] = actor.lateral.started
        if "decision" in r:
            result["decision"] = actor.lateral.decision_values
        rows.append({"cpu": r, "gpu": result})
    return rows


def gpu_rollouts(cases, policies, horizon, initialize, run_batch=finish_batch):
    initialize()
    actors, sources = [], []
    for case in cases:
        anchor, p, m, s, d = case
        for j, (label, cfg) in enumerate(policies):
            e, a, o, _ = prepare_takeover(
                (anchor, p, m, s, d, label, cfg),
                condition_deadband=True,
                horizon=horizon,
            )
            np.testing.assert_allclose(e.obs(), o, atol=1e-6)
            if j == 0:
                src = copy(e)
                src.m, src.d = copy(e.m), copy(e.d)
                sources.append(src)
            actors.append(a if a is not None else FixedWrist())
    batch = WarpRelease(sources[0], len(policies), sources[1:])
    run_batch(batch, actors)
    return batch.worlds, actors


def main(out, workers):
    primary = json.loads((out / "loaded-stroke.json").read_bytes())["primary"]
    cfg = json.loads((out / f"guarded-{primary}.json").read_bytes())
    study = json.loads((out / f"selection-{primary}.json").read_bytes())
    with gzip.open(out / "refined/sweep.json.gz") as f:
        rows = json.load(f)["candidates"]
    params = {
        r["id"]: r["physics"]
        for r in rows
        if r.get("fixed_pass") and all(r["fixed_pass"].values())
    }
    (anchor,) = [
        r
        for r in json.loads((PREVIOUS / "takeover-states.json").read_bytes())
        if r["name"] == LIFTED
    ]
    policies = [("prior", cfg)] + [
        (f"{u}/{ticks}", dict(cfg, roll_during_pulse=[u, ticks]))
        for u, ticks in itertools.product((-8, 0, 6, 12, 18), (6, 12))
    ]
    rng = np.random.default_rng(226089)
    train = [
        (variant(anchor, rng), params[m], m, s, d)
        for m, s, d in itertools.product(study["training_physics"], (0.0, 1.0), (0, 2))
    ]
    results = paired(train, policies, 8.0, workers)
    scores = {}
    for label, _ in policies:
        sub = [r for r in results if r["cpu"]["policy"] == label]
        cells = [
            np.mean([r[k]["time_s"] for r in sub if r["cpu"]["model"] == m])
            for k in ("cpu", "gpu")
            for m in study["training_physics"]
        ]
        scores[label] = [
            sum(r[k]["latched_low"] for r in sub for k in ("cpu", "gpu")),
            -min(cells),
            -float(np.mean(cells)),
        ]
    best = min(scores, key=scores.get)
    selected = dict(policies)[best]
    save(out / "cross-backend-policy.json", selected)
    save(
        out / "cross-backend-fit.json",
        {
            "seed": 226089,
            "training_models": study["training_physics"],
            "cases": [
                {
                    "model": m,
                    "spin": s,
                    "delay": d,
                    "window": c["window"],
                    "velocity": c["velocity"],
                    "position": c["position"],
                    "camera_seed": c["camera_seed"],
                }
                for c, _, m, s, d in train
            ],
            "scores": scores,
            "selected": best,
            "training": results,
        },
    )
    val = [
        (anchor, params[m], m, s, d)
        for m, s, d in itertools.product(
            study["reserved_physics"], (0.0, 1.0), (0, 1, 2)
        )
    ]
    saved = paired(val, [("prior", cfg), ("selected", selected)], 60.0, workers)
    save(out / "cross-backend-validation.json", saved)
    path = out / "cross-backend-policy.json"
    gate = [
        c
        for c in ev.cases("dev6", 72, 60, True)
        if c["group"] == "combined" and c["moving"]
    ]
    with ProcessPoolExecutor(
        workers, initializer=ev.init_worker, initargs=([("selected", path)], True)
    ) as pool:
        write_rows(
            out / "cross-backend-gate.jsonl.gz",
            list(pool.map(ev.run_one, ((c, "selected") for c in gate), chunksize=2)),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=18)
    args = parser.parse_args()
    main(args.out, args.workers)
