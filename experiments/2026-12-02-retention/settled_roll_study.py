"""Learn a pre-release roll register with frozen ordinary feedback on a measured fan."""

import argparse
import gzip
import hashlib
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from qualify_wrists import DATA, step
from train_camera_feedback import PARENT, STUDY, releases, save

from sim import eval_retention as ev

# Central hold first for deterministic ties. Every target has an empty-tray record.
TARGETS = (2093, 2078, 2102, 2076, 2106)
SEEDS = (179743, 290531, 5846783)
PROFILES = ("left-low", "right-low", "tip-low")
FRESH = 489287


def measured_holds():
    pars = json.loads((STUDY / "wrist-refit.json").read_bytes())["parameters"]["roll"]
    blocks = []
    for name in (
        "mid-excursion-empty",
        "nov30-countergrade-empty",
        "nov30-handle-paired-empty",
    ):
        path = DATA / (name + ".npz")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as z:
            sequences = (
                z["sequence"] if "sequence" in z else np.zeros(len(z["t"]), dtype=int)
            )
            for seq in np.unique(sequences):
                ix = sequences == seq
                t, goal = z["t"][ix], z["goal"][ix]
                y = z["present"][ix] if "present" in z else z["encoder"][ix, 0]
                if goal.ndim == 2:
                    goal = goal[:, 0]
                pos = plateau = float(y[0])
                pred = [pos]
                for i in range(1, len(t)):
                    pos, plateau = step(pos, plateau, goal[i], t[i] - t[i - 1], pars)
                    pred.append(float(pos))
                for level, ids in itertools.groupby(
                    range(len(t)), key=lambda j: int(goal[j])
                ):
                    ids = list(ids)
                    a, b = ids[0], ids[-1]
                    if level in TARGETS and t[b] - t[a] >= 0.13:
                        blocks.append(
                            {
                                "source": name,
                                "sha256": sha,
                                "sequence": int(seq),
                                "target": level,
                                "index": [a, b],
                                "duration_s": float(t[b] - t[a]),
                                "measured_start": int(y[a]),
                                "measured_end": int(y[b]),
                                "last_three_span": float(np.ptp(y[ids[-3:]])),
                                "model_end": pred[b],
                            }
                        )
    if set(TARGETS) != {b["target"] for b in blocks}:
        raise ValueError("missing measured hold")
    return blocks


def run(task):
    c, target = task
    opt = dict(c["options"], empty_release_roll=target)
    r = ev.run_one((dict(c, options=opt), "gain3"))
    if r["low_ticks"] or r["latched_low"] or r["pulse_tick"] is not None:
        raise ValueError("unexpected loaded low register")
    return dict(
        r,
        seed=c["seed"],
        geometry=c.get("geometry", "nominal"),
        target=target,
        profile=opt.get("profile"),
        encoder=ev.ENV.preparation["encoder"],
    )


def write_rows(path, rows):
    path.write_bytes(
        gzip.compress(
            ("\n".join(json.dumps(r, allow_nan=False) for r in rows) + "\n").encode(),
            mtime=0,
        )
    )


def select(rows):
    # Weight each physical release equally. For right-low give half the mass
    # to the nominal surface and half to the two camera-supported alternatives.
    def best(group):
        scores = {}
        for target in TARGETS:
            subset = [r for r in group if r["target"] == target]
            weights = [
                1
                if r["profile"] != "right-low"
                else 0.5
                if r["geometry"] == "nominal"
                else 0.25
                for r in subset
            ]
            scores[target] = float(
                np.average([r["time_s"] for r in subset], weights=weights)
            )
        return {"target": max(scores, key=scores.get), "scores": scores}

    return {
        "fixed": best(rows),
        "known_setup": {
            name: best([r for r in rows if r["profile"] == name]) for name in PROFILES
        },
    }


def evaluate(rows, recipes):
    summary = {}
    for label, recipe in recipes.items():
        chosen = []
        for r in rows:
            target = recipe["fixed"]["target"]
            if recipe.get("use_setup"):
                target = recipe["known_setup"].get(r["profile"], recipe["fixed"])[
                    "target"
                ]
            if r["target"] == target:
                chosen.append(r)
        if len(chosen) * len(TARGETS) != len(rows) or len(
            {(r["seed"], r["geometry"]) for r in chosen}
        ) != len(chosen):
            raise ValueError("release pairing changed")

        def stats(batch):
            return {
                "n": len(batch),
                "held": sum(r["censored"] for r in batch),
                "mean_s": float(np.mean([r["time_s"] for r in batch])),
            }

        groups = {}
        for domain, moving, geom in sorted(
            {(r["id"].split("-0")[0], r["moving"], r["geometry"]) for r in chosen}
        ):
            cell = [
                r
                for r in chosen
                if r["id"].startswith(domain + "-0")
                and r["moving"] == moving
                and r["geometry"] == geom
            ]
            groups[f"{domain}/{'moving' if moving else 'rest'}/{geom}"] = stats(cell)
        summary[label] = {
            "nominal": stats([r for r in chosen if r["geometry"] == "nominal"]),
            "cells": groups,
        }
    return summary


def save_controls(out, recipes):
    config = json.loads(PARENT.read_bytes())
    targets = {
        recipe["fixed"]["target"]
        for label, recipe in recipes.items()
        if label.startswith("setup-")
    }
    for label, recipe in recipes.items():
        if label.startswith("setup-"):
            targets.update(spec["target"] for spec in recipe["known_setup"].values())
    for target in sorted(targets):
        save(out / f"gain3-roll-{target}.json", dict(config, empty_release_roll=target))


def study(out, workers):
    out.mkdir(parents=True, exist_ok=True)
    save(out / "empty-records.json", measured_holds())
    recipes = {str(t): {"fixed": {"target": t}} for t in TARGETS}
    occupied = set()
    with ProcessPoolExecutor(
        workers, initializer=ev.init_worker, initargs=([("gain3", PARENT)], True)
    ) as pool:

        def simulate(name, batch):
            ids = {r["seed"] for r in batch}
            if occupied.intersection(ids):
                raise ValueError("release seed leakage")
            occupied.update(ids)
            rows = list(pool.map(run, itertools.product(batch, TARGETS), chunksize=2))
            write_rows(out / (name + ".jsonl.gz"), rows)
            print(name, len(rows), flush=True)
            return rows

        for seed in SEEDS:
            rows = simulate(
                f"train-{seed}", list(releases(seed, 36, 10, right_only=False))
            )
            selected = select(rows)
            recipes[f"fixed-{seed}"] = selected
            recipes[f"setup-{seed}"] = dict(selected, use_setup=True)
        save(out / "recipes.json", recipes)
        save_controls(out, recipes)
        for name, batch in (
            ("fresh", list(releases(FRESH, 36, 60, right_only=False))),
            (
                "dev",
                [c for c in ev.cases("dev6", 72, 60, True) if c["group"] == "combined"],
            ),
        ):
            rows = simulate(name, batch)
            save(out / (name + "-summary.json"), evaluate(rows, recipes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    study(args.out, args.workers)
