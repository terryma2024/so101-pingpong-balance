"""Train a camera-triggered ordinary two-wrist stroke on hand-clear rightward pushes."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from recorded_takeover import init_worker
from right_observation import anchor
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_empty_level import EDGE
from train_printed_feedback import spec
from train_projected_roll import generic
from train_rolling_feedback import simulate

from sim import eval_retention as ev

SEEDS = (813871, 275119, 504941)


def population(seed):
    base = json.loads(EDGE.read_bytes())
    rng = np.random.default_rng(seed)
    configs = [("base", base)]
    for j in range(58):
        distance = int(rng.choice([12, 16, 20, 24]))
        minimum = int(rng.choice([8, 14, 22]))
        ratio = float(rng.choice([0.8, 1.2, 1.8, 2.4]))
        first = int(rng.choice([3, 6, 9, 14, 20]))
        roll1 = int(rng.choice([-16, -8, 0, 8, 18]))
        pitch1 = int(rng.choice([2314, 2319, 2328, 2342, 2354]))
        second = int(rng.choice([3, 8, 16, 24, 35]))
        roll2 = int(rng.choice([-16, -8, 0, 8, 18]))
        pitch2 = int(rng.choice([2314, 2319, 2328, 2342, 2354]))
        if j < 10:
            first, roll1, pitch1 = (
                8,
                (-14, 16)[j % 2],
                (2314, 2318, 2324, 2342, 2354)[j // 2],
            )
            roll2, pitch2 = roll1, pitch1
        configs.append(
            (
                f"stroke-{j}",
                dict(
                    base,
                    lateral_stroke=[
                        distance,
                        minimum,
                        ratio,
                        first,
                        roll1,
                        pitch1,
                        second,
                        roll2,
                        pitch2,
                    ],
                ),
            )
        )
    return configs


def cases(models, seed, n, validation=False):
    rng = np.random.default_rng(seed)
    draws = []
    for j in range(n):
        count = (3, 4, 3, 4, 5, 3)[j % 6] if validation else (3, 4, 3)[j % 3]
        method = ("centroid", "radius")[j % 2]
        equal_latency = (j // 2) % 2 == 1
        c = anchor(
            count,
            method,
            min(count, 4) if validation and j % 3 == 1 else 3,
            equal_latency=equal_latency,
            camera_seed=int(rng.integers(2**29)),
        )
        s = float(rng.uniform(0, 1))
        delay = int(rng.integers(3))
        draws.extend((c, p, i, s, delay) for i, p in models.items())
    return draws


def score(rows, models, backend=None):
    groups = []
    for name in models:
        sub = [r for r in rows if (r["cpu"] if backend else r)["model"] == name]
        for b in ("cpu", "gpu") if backend else (None,):
            group = [r[b] if b else r for r in sub]
            groups.append(
                [
                    float(np.mean([r["time_s"] for r in group])),
                    float(
                        np.mean(
                            [
                                (r["held"] if "held" in r else r["censored"])
                                for r in group
                            ]
                        )
                    ),
                ]
            )
    return groups


def main(out, workers):
    fit = json.loads((out / "fit.json").read_bytes())
    models = {m: fit["models"][m] for m in ["parent", fit["accepted"][0]]}
    for seed in SEEDS:
        policies = population(seed)
        draws = cases(models, seed + 305, 6)
        with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
            rows = list(
                pool.map(
                    simulate,
                    (
                        (c, p, m, sp, d, label, cfg, 10.0)
                        for c, p, m, sp, d in draws
                        for label, cfg in policies
                    ),
                    chunksize=3,
                )
            )
        write_rows(out / f"training-cpu-{seed}.jsonl.gz", rows)
        ranks = {
            label: score([r for r in rows if r["policy"] == label], models)
            for label, _ in policies
        }
        ordered = sorted(
            ranks,
            key=lambda l: (
                min(x[1] for x in ranks[l]),
                min(x[0] for x in ranks[l]),
                np.mean(ranks[l], axis=0)[0],
            ),
            reverse=True,
        )
        finalists = list(dict.fromkeys(["base", *ordered[:10]]))
        pol = [(l, dict(policies)[l]) for l in finalists]
        dual = paired(draws, pol, 10, workers)
        hard = [
            c
            for c in ev.cases("dev6", 36, 10, True, release_seed=seed + 111)
            if c["moving"] and c["group"] == "combined"
        ]
        general = generic(hard, pol, workers)
        write_rows(out / f"training-paired-{seed}.jsonl.gz", dual)
        write_rows(out / f"training-general-{seed}.jsonl.gz", general)
        scores = {}
        for l, _ in pol:
            sub = [r for r in dual if r["cpu"]["policy"] == l]
            h = [r for r in general if r["policy"] == l]
            scores[l] = {
                "cells": score(sub, models, True),
                "general": float(np.mean([r["time_s"] for r in h])),
                "latched": sum(r[b]["latched_low"] for r in sub for b in ("cpu", "gpu"))
                + sum(r["latched_low"] for r in h),
            }
        base = scores["base"]
        eligible = [
            l
            for l in finalists
            if scores[l]["latched"] == 0
            and scores[l]["general"] >= base["general"] - 0.05
        ]

        def rank(l, scores=scores):
            g = np.array(scores[l]["cells"])
            return min(g[:, 1]), min(g[:, 0]), g[:, 0].mean(), scores[l]["general"]

        best = max(eligible, key=rank)
        save(out / f"stroke-{seed}.json", dict(policies)[best])
        save(
            out / f"fit-{seed}.json",
            {
                "seed": seed,
                "models": list(models),
                "training": spec(draws),
                "population": dict(policies),
                "cpu_scores": ranks,
                "scores": scores,
                "selected": best,
            },
        )
        print(seed, best, rank(best), rank("base"), flush=True)


def check(out, workers):
    fit = json.loads((out / "fit.json").read_bytes())
    # Choose the representative on training improvement over its matched baseline.
    fits = {s: json.loads((out / f"fit-{s}.json").read_bytes()) for s in SEEDS}

    def uplift(s):
        f = fits[s]["scores"]
        return float(
            (
                np.array(f[fits[s]["selected"]]["cells"])[:, 0]
                - np.array(f["base"]["cells"])[:, 0]
            ).mean()
        )

    primary = max(SEEDS, key=uplift)
    cfg = json.loads((out / f"stroke-{primary}.json").read_bytes())
    base = json.loads(EDGE.read_bytes())
    save(out / "stroke.json", cfg)
    train = set(fits[primary]["models"])
    available = [m for m in fit["accepted"] if m not in train]
    right_best = min(available, key=lambda m: max(fit["whole_track_errors"][m][:2]))
    ids = list(dict.fromkeys([right_best, available[0], available[1]]))
    models = {i: fit["models"][i] for i in ids}
    draws = cases(models, 270311, 12, True)
    save(
        out / "validation.json",
        {
            "seed": 270311,
            "primary": primary,
            "training_uplift": {str(s): uplift(s) for s in SEEDS},
            "held_models": ids,
            "cases": spec(draws),
        },
    )
    results = paired(
        draws, [("fixed", None), ("base", base), ("stroke", cfg)], 300, workers
    )
    write_rows(out / "right-long.jsonl.gz", results)
    gate = [
        c
        for c in ev.cases("dev6", 72, 60, True)
        if c["moving"] and c["group"] == "combined"
    ]
    pol = [
        ("base", base),
        *[(str(s), json.loads((out / f"stroke-{s}.json").read_bytes())) for s in SEEDS],
    ]
    write_rows(out / "gate.jsonl.gz", generic(gate, pol, workers))
    print(primary, ids, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    (check if a.check else main)(a.out, a.workers)
