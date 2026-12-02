"""Refit feedback jointly across blind and externally identified empty-tray preparations."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from settled_roll_study import FRESH, SEEDS, write_rows
from train_camera_feedback import PARENT, releases, save
from train_prepared_feedback import releases as mixed

from sim import eval_retention as ev
from sim.retention_feedback import HIGH, LOW

TUNE = (8160235, 9947105, 2679121)


def target_for(recipe, profile, known):
    if known and profile in recipe["known_setup"]:
        return recipe["known_setup"][profile]["target"]
    return recipe["fixed"]["target"]


def task_row(task):
    case, target, gains, label = task
    ev.POLICIES[label] = gains
    ev.PREPARATIONS[label] = [0, -1]
    opt = dict(case["options"], empty_release_roll=target)
    r = ev.run_one((dict(case, options=opt), label))
    if r["latched_low"] or r["low_ticks"] or r["pulse_tick"] is not None:
        raise ValueError("unexpected low target")
    return dict(
        r,
        seed=case["seed"],
        target=target,
        geometry=case.get("geometry", "nominal"),
        profile=opt.get("profile"),
    )


def fit(pool, seed, recipe, out, parent, occupied):
    rng = np.random.default_rng(seed)
    batch = mixed(seed, 0, 10)
    # Use a second independently drawn cohort for difficult moving releases.
    candidates = list(releases(seed + 913, 36, 10, right_only=False))
    for domain in ("dev6", "dev6-mobile"):
        for profile in ("left-low", "tip-low", "right-low", None):
            cell = [
                c
                for c in candidates
                if c["moving"]
                and c["id"].startswith(domain + "-0")
                and c["options"]["profile"] == profile
                and c["geometry"] == "nominal"
            ]
            batch.extend(cell[i] for i in rng.choice(len(cell), size=3, replace=False))
    seeds = {c["seed"] for c in batch}
    if len(seeds) != 72 or occupied.intersection(seeds):
        raise ValueError("training releases overlap")
    occupied.update(seeds)
    targets = []
    for i, c in enumerate(batch):
        c["options"].pop(
            "contact", None
        )  # The CPU evaluator rebuilds Contact from each case.
        profile = c["options"].get("profile")
        if profile == "right-low" and rng.random() < 0.5:
            c["options"].update(
                profile_relief_factor=0.5, chord_fraction=float(rng.integers(2))
            )
        targets.append([target_for(recipe, profile, known) for known in (False, True)])
    origin = np.array(parent["parameters"])
    offsets = rng.normal(size=(5, len(origin))) * (HIGH - LOW) * 0.15
    pop = np.clip(np.vstack((origin, origin + offsets, origin - offsets)), LOW, HIGH)
    scores = np.empty((len(pop), len(batch), 2))
    # Identical starting registers need just one rollout for both setup assumptions.
    tasks = (
        (c, t, p, str(j))
        for j, p in enumerate(pop)
        for c, ts in zip(batch, targets, strict=True)
        for t in dict.fromkeys(ts)
    )
    lookup = {
        (r["policy"], r["seed"], r["target"]): r["time_s"]
        for r in pool.map(task_row, tasks, chunksize=3)
    }
    for j in range(len(pop)):
        for i, (c, ts) in enumerate(zip(batch, targets, strict=True)):
            scores[j, i] = [lookup[str(j), c["seed"], t] for t in ts]
    # Balance difficult moving and all remaining cases; both setup assumptions get equal weight.
    hard = np.array([c["group"] == "combined" and c["moving"] for c in batch])
    rank = (scores[:, hard].mean(axis=(1, 2)) + scores[:, ~hard].mean(axis=(1, 2))) / 2
    best = int(rank.argmax())
    history = {
        "seed": seed,
        "cases": batch,
        "targets": targets,
        "population": pop.tolist(),
        "seconds": scores.tolist(),
        "score": rank.tolist(),
        "selected": best,
        "rollouts": len(lookup),
    }
    (out / f"fit-{seed}.json.gz").write_bytes(
        gzip.compress(json.dumps(history, allow_nan=False).encode(), mtime=0)
    )
    config = dict(
        parent,
        parameters=pop[best].tolist(),
        seed=seed,
        generation=1,
        empty_release_roll=recipe["fixed"]["target"],
    )
    save(out / f"feedback-{seed}.json", config)
    for profile in recipe["known_setup"]:
        save(
            out / f"feedback-{seed}-{profile}.json",
            dict(config, empty_release_roll=target_for(recipe, profile, True)),
        )
    print("fit", seed, len(lookup), best, float(rank[0]), float(rank[best]), flush=True)
    return pop[best]


def main(out, workers):
    recipes = json.loads((out / "recipes.json").read_bytes())
    parent = json.loads(PARENT.read_bytes())
    occupied = set()
    for seed in SEEDS:
        with gzip.open(out / f"train-{seed}.jsonl.gz") as f:
            occupied.update(json.loads(line)["seed"] for line in f)
    with ProcessPoolExecutor(
        workers, initializer=ev.init_worker, initargs=([], True)
    ) as pool:
        policies = []
        for s, k in zip(SEEDS, TUNE, strict=True):
            recipe = recipes[f"setup-{s}"]
            policies.append((k, recipe, fit(pool, k, recipe, out, parent, occupied)))
        for name, batch in (
            ("fresh-gains", list(releases(FRESH, 36, 60, right_only=False))),
            ("dev-gains", list(ev.cases("dev6", 72, 60, True))),
        ):
            seeds = {c["seed"] for c in batch}
            if occupied.intersection(seeds):
                raise ValueError("evaluation overlaps training")
            occupied.update(seeds)
            tasks = (
                (
                    c,
                    target_for(rec, c["options"].get("profile"), known),
                    params,
                    f"{k}-{'setup' if known else 'fixed'}",
                )
                for c in batch
                for k, rec, params in policies
                for known in (False, True)
                if not known
                or target_for(rec, c["options"].get("profile"), True)
                != target_for(rec, None, False)
            )
            rows = list(pool.map(task_row, tasks, chunksize=2))
            write_rows(out / f"{name}.jsonl.gz", rows)
            print(name, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=24)
    args = p.parse_args()
    main(args.out, args.workers)
