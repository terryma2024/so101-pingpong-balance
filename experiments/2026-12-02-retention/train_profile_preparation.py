"""Cross-fit empty wrist targets before the four recorded releases and check active versus fixed wrists."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from itertools import product
from pathlib import Path

import numpy as np
from fit_wrist_response import load
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_empty_level import run
from train_loaded_opening import initialize
from train_return_axis import read

from sim.retention_contact import Contact
from sim.retention_edge_pulse import EdgePulseFeedback
from sim.retention_mjwarp import WarpRelease
from sim.retention_pulse import PulseEnv
from sim.train_retention_pulse import FixedWrist, finish_batch, outcome


def recipes():
    bank = {"original": {}}
    for r, p in product((2097, 2090, 2083, 2076), (2352, 2330, 2322, 2315)):
        if (r, p) != (2097, 2352):
            bank[f"{r}-{p}"] = {
                "empty_wrist_directions": [0, 0],
                "empty_release_roll": r,
                "empty_release_pitch": p,
            }
    return bank


def task(c, recipe, tag, model, retained, actor):
    cases = dict(c, id=c["id"] + f"/{retained}")
    opt = (
        dict(recipe, empty_pitch_fit=model, empty_pitch_retained=retained)
        if recipe
        else {}
    )
    return cases, opt, actor, tag


def evaluate(job):
    c, opt, actor, tag = job
    return dict(run((c, opt, actor)), recipe=tag)


def preparation_score(rows, label):
    subset = [r for r in rows if r["recipe"] == label]
    if any(not r["admitted"] or r["latched_low"] for r in subset):
        return -1
    times = np.array([r["time_s"] for r in subset])
    return float(times.mean() + np.quantile(times, 0.25))


def main(out, workers):
    base = read(out / "base-policy.json")
    folds = read(out / "loaded-selection.json")
    model = read(out.parent / "preposition/empty-pitch-fit.json")["parameters"]
    cs = [
        dict(c, group="warp", moving=True, family=0)
        for c in load(out / "loaded-cases.jsonl.gz")
    ]
    bank = recipes()
    saved = {}
    work = []
    with ProcessPoolExecutor(
        workers, initializer=initialize, initargs=({"active": base},)
    ) as pool:
        for train in (1, 2):
            geometry = folds[str(train)]["geometry"]
            valid = [
                c
                for c in cs
                if c["id"].split("/")[2] in geometry[c["id"].split("/")[0]]
            ]
            tr = [
                dict(c, options=dict(c["options"], horizon=5))
                for c in valid
                if int(c["id"].split("/")[1]) == train
            ]
            te = [c for c in valid if int(c["id"].split("/")[1]) != train]
            jobs = [
                task(c, opt, tag, model, f, "active")
                for c in tr
                for f in (1, 0.5)
                for tag, opt in bank.items()
            ]
            rr = list(pool.map(evaluate, jobs, chunksize=4))
            write_rows(out / f"pretilt-train-{train}.jsonl.gz", rr)

            scores = {k: preparation_score(rr, k) for k in bank}
            best = max(scores, key=scores.get)
            saved[train] = {
                "chosen": best,
                "target": bank[best],
                "train_scores": scores,
            }
            for c in te:
                for f in (1, 0.5):
                    for tag in dict.fromkeys(["original", best]):
                        for actor in ("fixed", "active"):
                            work.append(task(c, bank[tag], tag, model, f, actor))
        checked = list(pool.map(evaluate, work, chunksize=2))
    save(out / "pretilt-selection.json", saved)
    write_rows(out / "pretilt-held-cpu.jsonl.gz", checked)
    write_rows(out / "pretilt-held-paired.jsonl.gz", gpu_checks(work, checked, base))


def gpu_checks(work, checked, base, batch_size=16, actor_configs=None):
    env = PulseEnv()
    result = []
    for i in range(0, len(work), batch_size):
        worlds = []
        actors = []
        idx = []
        for j, (c, opt, actor, tag) in enumerate(work[i : i + batch_size], i):
            if not checked[j]["admitted"]:
                continue
            env.reset(
                seed=c["seed"],
                options=dict(c["options"] | opt, contact=Contact(*c["contact"])),
            )
            w = copy(env)
            w.m, w.d = copy(env.m), copy(env.d)
            worlds.append(w)
            config = base if actor_configs is None else actor_configs[actor]
            actors.append(
                FixedWrist() if actor == "fixed" else EdgePulseFeedback(config)
            )
            idx.append(j)
        if worlds:
            batch = WarpRelease(worlds[0], 1, worlds[1:])
            finish_batch(batch, actors)
            result.extend(
                dict(checked[j], gpu=outcome(w))
                for j, w in zip(idx, batch.worlds, strict=True)
            )
    env.close()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    main(a.out, a.workers)
