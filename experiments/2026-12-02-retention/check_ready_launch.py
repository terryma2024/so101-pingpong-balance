"""Compare equal-angle pitch readiness and a two-frame pitch correction on archived launches and new releases."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from functools import partial
from pathlib import Path

from check_response_launch import init_scene
from settled_roll_study import write_rows
from train_empty_level import run
from train_pitch_ready import CHECK, evaluate, init, population
from train_return_axis import hard, read

from sim import eval_retention as ev
from sim.retention_contact import Contact
from sim.retention_edge_pulse import EdgePulseFeedback
from sim.retention_mjwarp import WarpRelease
from sim.train_retention_pulse import finish_batch, outcome


def main(out, workers):
    configs = population(out)
    pol = [(k, configs[k]) for k in ("base", "0-0", "0-1")]
    with ProcessPoolExecutor(workers, initializer=init, initargs=(dict(pol),)) as pool:
        for seed in CHECK:
            rs = evaluate(pool, hard(seed, 72, 60), [k for k, _ in pol])
            write_rows(out / f"ready-ablation-{seed}.jsonl.gz", rs)
    archived(out, workers, pol, "ready-archive-60.jsonl.gz")


def archived(out, workers, pol, filename, *, case_ids=None):
    configs = dict(pol)
    entries = [
        r
        for r in read(out.parent / "wrist-response6/archive-launch-inputs.json")
        if r["preparation"] == "prior"
        and (case_ids is None or r["case"]["id"] in case_ids)
    ]
    tasks = []
    for row in entries:
        for name, cfg in pol:
            recipe = row["recipe"].copy()
            for key in (
                "empty_pitch_ready_gap",
                "empty_release_roll",
                "empty_roll_waypoint",
                "empty_release_pitch",
            ):
                if key in cfg:
                    recipe[key] = cfg[key]
            tasks.append((row["case"], recipe, name))
    start = partial(init_scene, pol)
    with ProcessPoolExecutor(workers, initializer=start) as pool:
        cpu = list(pool.map(run, tasks))
    start()
    results = []
    for i in range(0, len(tasks), 12):
        worlds = []
        actors = []
        for j, (case, recipe, k) in enumerate(tasks[i : i + 12], i):
            if not cpu[j]["admitted"]:
                raise ValueError(f"Protected archived release {case['id']} with {k}")
            env = ev.ENV
            env.reset(
                seed=case["seed"],
                options=dict(
                    case["options"], **recipe, contact=Contact(*case["contact"])
                ),
            )
            world = copy(env)
            world.m, world.d = copy(env.m), copy(env.d)
            worlds.append(world)
            actors.append(EdgePulseFeedback(configs[k]))
        batch = WarpRelease(worlds[0], 1, worlds[1:])
        finish_batch(batch, actors)
        for j, w in enumerate(batch.worlds, i):
            results.append(
                {
                    "id": tasks[j][0]["id"],
                    "policy": tasks[j][2],
                    "cpu": cpu[j],
                    "gpu": outcome(w),
                }
            )
    write_rows(out / filename, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    main(a.out, a.workers)
