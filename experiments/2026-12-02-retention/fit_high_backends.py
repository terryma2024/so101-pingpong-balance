"""Train ordinary high-pitch preparation and braking over two simulation backends."""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path

import numpy as np
from fit_high_release import task
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_empty_level import action, init, measured_models
from train_prepared_brake import AxisControl, simulate

from sim import eval_retention as ev
from sim.retention_contact import Contact
from sim.retention_mjwarp import WarpRelease
from sim.train_retention_pulse import finish_batch, outcome


def gpu_group(cases, configs):
    first = configs[0]
    sources = []
    for c in cases:
        opt = dict(
            c["options"],
            empty_level_policy=first["empty_level_policy"],
            step_high_empty_pitch=first.get("step_high_empty_pitch", False),
            contact=Contact(*c["contact"]),
        )
        e = ev.ENV
        e.reset(seed=c["seed"], options=opt)
        src = copy(e)
        src.m, src.d = copy(e.m), copy(e.d)
        sources.append(src)
    batch = WarpRelease(sources[0], len(configs), sources[1:])
    actors = [AxisControl(cfg) for _ in cases for cfg in configs]
    finish_batch(batch, actors)
    return [outcome(w) for w in batch.worlds]


def main(out, workers, validate):
    init()
    models = measured_models()
    if validate:
        if validate == "short-hold":
            fit = json.loads((out / "joint-fit.json").read_bytes())
            c = fit["cases"][0]
            # Among stepped preparations, rank by the original training score,
            # requiring release at 2319, whose ordinary dwell is recorded.
            eligible = [
                i
                for i, cfg in enumerate(fit["candidates"])
                if cfg["step_high_empty_pitch"]
                and action(c, cfg["empty_level_policy"])["empty_release_pitch"] == 2319
            ]
            best = min(eligible, key=fit["scores"].__getitem__)
            cfg = fit["candidates"][best]
            save(out / "short-hold-brake.json", cfg)
        else:
            cfg = json.loads((out / "joint-brake.json").read_bytes())
        data = [
            (task(m, models[m], s, d, 300, {}, window=w)[0], m, s, d, w)
            for m, s, d, w in itertools.product(
                (1317, 1318), (0, 1), range(3), (2, 3, 4)
            )
        ]
        cases = [x[0] for x in data]
        if validate == "axes":
            masks = {"fixed": [0, 0], "roll": [1, 0], "pitch": [0, 1]}
            configs = [dict(cfg, axis_mask=mask) for mask in masks.values()]
            with ProcessPoolExecutor(workers, initializer=init) as pool:
                cpu = list(
                    pool.map(simulate, ((c, actor) for c in cases for actor in configs))
                )
            gpu = gpu_group(cases, configs)
            indices = [(x, k) for x in data for k in masks]
            write_rows(
                out / "joint-axes.jsonl.gz",
                [
                    {
                        "case": c["id"],
                        "model": m,
                        "spin": s,
                        "delay": d,
                        "window": w,
                        "axes": k,
                        "cpu": a,
                        "gpu": b,
                    }
                    for ((c, m, s, d, w), k), a, b in zip(
                        indices, cpu, gpu, strict=True
                    )
                ],
            )
            return
        with ProcessPoolExecutor(workers, initializer=init) as pool:
            cpu = list(pool.map(simulate, [(c, cfg) for c in cases]))
        gpu = gpu_group(cases, [cfg])
        write_rows(
            out / f"{validate}-long.jsonl.gz",
            [
                {
                    "case": c["id"],
                    "model": m,
                    "spin": s,
                    "delay": d,
                    "window": w,
                    "cpu": a,
                    "gpu": b,
                }
                for (c, m, s, d, w), a, b in zip(data, cpu, gpu, strict=True)
            ],
        )
        return
    previous = json.loads((out / "prepared-brake-fit.json").read_bytes())
    # Preserve the fixed bias-only comparisons and include the highest CPU-ranked
    # parameter sets plus a reproducible independent subsample.
    rng = np.random.default_rng(392057)
    top = sorted(range(len(previous["scores"])), key=previous["scores"].__getitem__)[
        :10
    ]
    keep = list(
        dict.fromkeys(
            [*range(10), *top, *rng.choice(range(10, 130), 16, replace=False).tolist()]
        )
    )
    data = [
        (task(m, models[m], s, d, 8, {}, window=4)[0], m, s, d)
        for m, s, d in itertools.product((151, 1200), (0, 1), (0, 2))
    ]
    cases = [x[0] for x in data]
    population = []
    groups = []
    for level, stepped in (
        ([0, -12, -5, -9, -29, 1], False),
        ([0, -12, -5, -9, -29, 1], True),
        ([0, -12, -8, -9, -32, 0.01], True),
        ([0, -5, -6, 2, -27, 0.1], True),
        ([0, -12, -8, -9, -25, 1], True),
    ):
        group = [
            dict(
                previous["population"][i],
                empty_level_policy=level,
                step_high_empty_pitch=stepped,
            )
            for i in keep
        ]
        groups.append(group)
        population.extend(group)
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        cpu = list(
            pool.map(
                simulate, ((c, cfg) for cfg in population for c in cases), chunksize=3
            )
        )
    gpu = []
    for group in groups:
        rows = gpu_group(cases, group)
        gpu.extend(
            rows[j * len(group) + i]
            for i in range(len(group))
            for j in range(len(cases))
        )
    scores = []
    paired = []
    for i, cfg in enumerate(population):
        clouds = []
        for j, (c, m, s, d) in enumerate(data):
            k = i * len(cases) + j
            paired.append(
                {"candidate": i, "case": c["id"], "cpu": cpu[k], "gpu": gpu[k]}
            )
        sample = paired[-len(cases) :]
        for b, m in itertools.product(("cpu", "gpu"), (151, 1200)):
            clouds.append(
                [r[b]["time_s"] for r, x in zip(sample, data, strict=True) if x[1] == m]
            )
        scores.append(
            [
                sum(r[b]["latched_low"] for b in ("cpu", "gpu") for r in sample),
                -min(float(np.mean(cell)) for cell in clouds),
                -float(np.mean(clouds)),
            ]
        )
    best = min(range(len(scores)), key=scores.__getitem__)
    save(out / "joint-brake.json", population[best])
    save(
        out / "joint-fit.json",
        {
            "seed": 392057,
            "prior_indices": keep,
            "cases": cases,
            "candidates": population,
            "scores": scores,
            "selected": best,
        },
    )
    write_rows(out / "joint-training.jsonl.gz", paired)
    print(best, scores[best], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--validate", choices=("joint", "short-hold", "axes"))
    a = p.parse_args()
    main(a.out, a.workers, a.validate)
