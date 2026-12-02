"""Train a wrist-camera brake during the observed roll return and transfer it to a second recording."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from moving_anchors import EARLY, PRIOR, STEP, case
from recorded_takeover import init_worker
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired, simulate
from train_empty_level import EDGE
from train_printed_feedback import spec
from train_projected_roll import generic

from sim import eval_retention as ev

SEEDS = (377981, 671263, 801277)


def inputs(out):
    return (
        json.loads((out / "moving-anchors.json").read_bytes()),
        json.loads((out / "moving-motor.json").read_bytes())["models"],
        json.loads((PRIOR / "observed-grade-fit.json").read_bytes()),
    )


def draws(out, ids, sources, seed, stages):
    tracks, motors, fit = inputs(out)
    rng = np.random.default_rng(seed)
    jobs = []
    for n in sources:
        rows = {r["common"]["stage"]: r for r in tracks[n]["anchors"]}
        for j, stage in enumerate(stages):
            if stage not in rows:
                continue
            row = rows[stage]
            c = case(
                row,
                ("following", "prior")[j % 2],
                "history",
                ("wrist3", "wrist4", "side")[j % 3],
                rng.integers(2**29),
                motors,
            )
            s = float(rng.uniform())
            d = int(rng.integers(3))
            for i in ids:
                p = list(fit["models"][i])
                p[4:6] = (np.array(p[4:6]) + c["grade_delta"]).tolist()
                jobs.append((c, p, i, s, d))
    return jobs


def family(seed):
    base = json.loads(EDGE.read_bytes())
    prior = json.loads((PRIOR / "brake.json").read_bytes())
    policies = [("base", base), ("first", prior)]
    rng = np.random.default_rng(seed)
    for j in range(56):
        distance = int(rng.choice([1, 3, 5, 8, 12, 16]))
        vx = int(rng.choice([8, 15, 25]))
        t1 = int(rng.choice([4, 7, 10, 14, 19, 24]))
        t2 = int(rng.choice([5, 9, 16]))
        roll = int(rng.choice([-18, -9, 0, 10, 20, 26]))
        r2 = int(rng.choice([-18, 0, 12, 26]))
        p1 = int(rng.choice([2314, 2320, 2332, 2354]))
        p2 = int(rng.choice([2314, 2324, 2340, 2354]))
        cfg = dict(base, lateral_stroke=[distance, vx, 0.65, t1, roll, p1, t2, r2, p2])
        if j % 4:
            cfg["lateral_roll_lead"] = int(rng.choice([3, 6, 9, 11]))
        policies.append((f"moving-{j}", cfg))
    return policies


def score(rows, dual):
    cells = {}
    for r in rows:
        c = r["cpu"] if dual else r
        for b in ("cpu", "gpu") if dual else ("cpu",):
            v = r[b] if dual else r
            cells.setdefault((c["model"], b), []).append(v["time_s"])
    m = [np.mean(v) for v in cells.values()]
    return [float(min(m)), float(np.mean(m))]


def train(out, workers):
    ids = json.loads((PRIOR / "optical-inputs.json").read_bytes())["models"]
    result = []
    for seed in SEEDS:
        tr = draws(out, ids, [EARLY], seed, [0, 2, 4, 0, 2, 4])
        pop = family(seed)
        with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
            rows = list(
                pool.map(
                    simulate,
                    [
                        (c, p, m, s, d, l, cfg, 14)
                        for c, p, m, s, d in tr
                        for l, cfg in pop
                    ],
                    chunksize=4,
                )
            )
        write_rows(out / f"cpu-{seed}.jsonl.gz", rows)
        order = {l: score([r for r in rows if r["policy"] == l], False) for l, _ in pop}
        keep = list(
            dict.fromkeys(
                ["base", "first", *sorted(order, key=order.get, reverse=True)[:9]]
            )
        )
        pol = [(k, dict(pop)[k]) for k in keep]
        dual = paired(tr, pol, 20, workers)
        write_rows(out / f"paired-{seed}.jsonl.gz", dual)
        hard = [
            c
            for c in ev.cases("dev6", 48, 12, True, release_seed=seed + 19)
            if c["moving"] and c["group"] == "combined"
        ]
        gen = generic(hard, pol, workers)
        write_rows(out / f"hard-train-{seed}.jsonl.gz", gen)
        scores = {
            l: score([r for r in dual if r["cpu"]["policy"] == l], True) for l in keep
        }
        regular = {l: sum(r["censored"] for r in gen if r["policy"] == l) for l in keep}
        eligible = [
            l
            for l in keep
            if regular[l] >= regular["base"]
            and not any(r["latched_low"] for r in gen if r["policy"] == l)
            and not any(
                r[b]["latched_low"]
                for r in dual
                for b in ("cpu", "gpu")
                if r["cpu"]["policy"] == l
            )
        ]
        best = max(eligible, key=lambda l: (scores[l], regular[l]))
        result.append(
            {
                "seed": seed,
                "label": best,
                "scores": scores,
                "general": regular,
                "config": dict(pol)[best],
                "gain": scores[best][0] - scores["base"][0],
            }
        )
    chosen = max(result, key=lambda r: r["gain"])
    save(out / "training.json", {"models": ids, "runs": result, "seed": chosen["seed"]})
    save(out / "return.json", chosen["config"])
    print([(r["label"], r["gain"]) for r in result], flush=True)


def check(out, workers):
    _, _, fit = inputs(out)
    trained = json.loads((out / "training.json").read_bytes())
    other = [i for i in fit["accepted"] if i not in trained["models"]]

    def metric(i):
        return max(fit["metrics"][i][EARLY + "/" + b][1] for b in ("cpu", "gpu"))

    order = sorted(other, key=metric)
    ids = [order[0], order[len(order) // 2], order[-1]]
    tr = draws(out, ids, [EARLY, STEP], 791897, [0, 1, 2, 3, 4, 5, 0, 3])
    save(out / "held.json", {"cases": spec(tr), "models": ids})
    cfg = json.loads((out / "return.json").read_bytes())
    base = json.loads(EDGE.read_bytes())
    prior = json.loads((PRIOR / "brake.json").read_bytes())
    rs = paired(
        tr,
        [("fixed", None), ("base", base), ("first", prior), ("moving", cfg)],
        300,
        workers,
    )
    write_rows(out / "long.jsonl.gz", rs)


def development(out, workers):
    trained = json.loads((out / "training.json").read_bytes())
    base = json.loads(EDGE.read_bytes())
    cfg = json.loads((out / "return.json").read_bytes())
    dev = ev.cases("dev6", 72, 60, True)
    rest = [c for c in dev if not (c["moving"] and c["group"] == "combined")]
    write_rows(out / "dev.jsonl.gz", generic(rest, [("moving", cfg)], workers))
    for n, kwargs in (("dev6", {}), ("fresh", {"release_seed": 395129})):
        hard = [
            c
            for c in ev.cases("dev6", 72, 60, True, **kwargs)
            if c["moving"] and c["group"] == "combined"
        ]
        pol = [
            ("base", base),
            *[(str(r["seed"]), r["config"]) for r in trained["runs"]],
        ]
        write_rows(out / ("gate-" + n + ".jsonl.gz"), generic(hard, pol, workers))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--task", choices=["train", "check", "development"], default="train")
    a = p.parse_args()
    {"train": train, "check": check, "development": development}[a.task](
        a.out, a.workers
    )
