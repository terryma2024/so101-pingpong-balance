"""Train ordinary post-pulse wrist commands with measured release spin and delayed camera feedback."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_empty_level import EDGE
from train_projected_roll import anchor, generic
from train_rolling_feedback import variant

from sim import eval_retention as ev


def releases(data, models, seed, count):
    rng = np.random.default_rng(seed)
    rows = []
    prefix = {k: v for k, v in anchor().items() if not k.startswith("future_")}
    for j in range(count):
        c = variant(prefix, rng)
        old = np.array(c["velocity"])
        method = ("archive", "radius")[j % 2]
        v = np.array(data["velocity"][f"{method}-{c['window']}"])
        c["position"] = (c["position"] - (v - old) * c["seen_t"][-1]).tolist()
        c["velocity"] = v.tolist()
        c["estimator"] = method
        key = "fit-" + str(rng.integers(10))
        spin = data["omega"][key]
        lag = int(rng.integers(3))
        rows.extend((c, p, name, spin, lag) for name, p in models.items())
    return rows


def spec(cases):
    return [{"anchor": c, "model": m, "spin": s, "delay": d} for c, _, m, s, d in cases]


def select(population, runs, broad, cells):
    cells = list(cells)
    scores = {}
    for label, _ in population:
        sub = [r for r in runs if r["cpu"]["policy"] == label]
        groups = [[r[b] for r in sub if r["cpu"]["model"] == m] for b, m in cells]
        ordinary = [r for r in broad if r["policy"] == label]
        scores[label] = {
            "cells": [float(np.mean([r["time_s"] for r in g])) for g in groups],
            "hard": float(np.mean([r["time_s"] for r in ordinary])),
            "latches": sum(
                int(r["latched_low"]) for g in [*groups, ordinary] for r in g
            ),
        }
    ref = scores["base"]
    eligible = [
        i
        for i, r in scores.items()
        if r["latches"] <= ref["latches"] and r["hard"] >= ref["hard"] - 1e-9
    ]
    best = max(
        eligible,
        key=lambda i: (
            min(scores[i]["cells"]),
            np.mean(scores[i]["cells"]),
            scores[i]["hard"],
        ),
    )
    return best, scores


def main(out, workers):
    data = json.loads((out / "launch.json").read_bytes())
    fit = json.loads((out / "relief-fit.json").read_bytes())
    models = {i: data["models"][i] for i in data["models"] if i in fit["accepted"]}
    train_ids = ["151/0/0", "1318/2/1"]
    train = releases(data, {i: models[i] for i in train_ids}, 138971, 6)
    base = json.loads(EDGE.read_bytes())
    rng = np.random.default_rng(714643)
    population = [("base", base), ("nine", dict(base, roll_during_pulse=[-8, 9]))]
    for j in range(30):
        duration = int(rng.choice([5, 9, 14, 20]))
        lead = float(rng.choice([0.15, 0.35, 0.5]))
        radius = int(rng.choice([3, 10, 18]))
        offset = int(rng.choice([-16, -8, 0, 8, 16]))
        pitch = int(rng.choice([2314, 2319, 2324, 2336, 2350]))
        early = [-8, int(rng.choice([4, 6, 9, 12]))]
        population.append(
            (
                f"brake-{j}",
                dict(
                    base,
                    return_brake=[duration, lead, radius, offset, pitch],
                    roll_during_pulse=early,
                ),
            )
        )
    hard = [
        c
        for c in ev.cases("dev6", 30, 8, True, release_seed=460031)
        if c["moving"] and c["group"] == "combined"
    ]
    broad = generic(hard, population, workers)
    write_rows(out / "policy-train-hard.jsonl.gz", broad)
    runs = []
    # Batch independent actors without excessive simultaneous contact buffers.
    for j in range(0, len(population), 8):
        runs.extend(paired(train, population[j : j + 8], 8, workers))
    write_rows(out / "policy-train-archive.jsonl.gz", runs)
    best, scores = select(
        population, runs, broad, itertools.product(("cpu", "gpu"), train_ids)
    )
    selected = dict(population)[best]
    save(out / "printed-policy.json", selected)
    save(
        out / "policy-selection.json",
        {
            "selected": best,
            "population": dict(population),
            "scores": scores,
            "training": spec(train),
            "hard_seed": 460031,
        },
    )
    print("selected", best, scores[best], scores["base"], flush=True)


def check(out, workers):
    data = json.loads((out / "launch.json").read_bytes())
    base = json.loads(EDGE.read_bytes())
    cfg = json.loads((out / "printed-policy.json").read_bytes())
    reserved = {m: data["models"][m] for m in ["1317/0/0", "1318/2/1"]}
    fit = json.loads((out / "breakaway-fit.json").read_bytes())
    if fit["accepted"]:
        m = fit["accepted"][0]
        reserved[m] = fit["models"][m]
    cases = releases(data, reserved, 603209, 12)
    pol = [("ordinary", dict(base, enabled=False)), ("base", base), ("selected", cfg)]
    res = paired(cases, pol, 300, workers)
    write_rows(out / "policy-long.jsonl.gz", res)
    # Same releases, camera and delays. Only initial ball angular velocity changes.
    controls = [(c, p, m, s, d) for c, p, m, _, d in cases for s in (0.0, 1.0)]
    alt = paired(controls, [("base", base)], 300, workers)
    write_rows(out / "spin-ablation.jsonl.gz", alt)
    save(
        out / "policy-holdout.json",
        {
            "cases": spec(cases),
            "comparison": spec(controls),
            "held_out_models": [m for m in reserved if m != "1318/2/1"],
            "seed": 603209,
        },
    )
    gate = [
        c
        for c in ev.cases("dev6", 72, 60, True)
        if c["moving"] and c["group"] == "combined"
    ]
    rows = generic(gate, [("base", base), ("selected", cfg)], workers)
    write_rows(out / "policy-gate.jsonl.gz", rows)
    print(
        "gate",
        [
            (i, sum(r["censored"] for r in rows if r["policy"] == i))
            for i in ("base", "selected")
        ],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    (check if a.check else main)(a.out, a.workers)
