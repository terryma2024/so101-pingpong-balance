"""Refit ordinary wrist gains on both ruler and camera-supported right-low relief."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sim import eval_retention as ev
from sim.retention_feedback import HIGH, LOW

STUDY = Path(__file__).resolve().parent
PARENT = STUDY / "evaluation/wrist-policy/prepared-feedback6/gain3.json"
SEEDS = (434791, 635953, 818897)
VALIDATION = 923993


def releases(seed, n, horizon, *, right_only):
    for domain in ("dev6", "dev6-mobile"):
        for c in ev.cases(
            domain, n, horizon, True, release_seed=seed + (domain == "dev6-mobile")
        ):
            if c["group"] != "combined":
                continue
            right = c["options"]["profile"] == "right-low"
            if right_only and not right:
                continue
            for geom in (
                ("nominal", "weak-smooth", "weak-chord") if right else ("nominal",)
            ):
                opt = c["options"].copy()
                if geom != "nominal":
                    opt.update(
                        profile_relief_factor=0.5,
                        chord_fraction=float(geom == "weak-chord"),
                    )
                yield dict(c, options=opt, geometry=geom)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def main(out, workers):
    parent = json.loads(PARENT.read_bytes())
    origin = np.array(parent["parameters"])
    out.mkdir(exist_ok=True, parents=True)
    winners = []
    train_seeds = set()
    populations = {}
    batches = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        # Include the parent; each diagonal perturbation has an opposite perturbation.
        step = rng.normal(size=(5, len(origin))) * (HIGH - LOW) * 0.16
        populations[seed] = np.clip(
            np.vstack((origin, origin + step, origin - step)), LOW, HIGH
        )
        batch = list(releases(seed, 36, 8, right_only=True))
        batches[seed] = batch
        seeds = {c["seed"] for c in batch}
        assert len(seeds) == 36 and train_seeds.isdisjoint(seeds)
        train_seeds.update(seeds)

    def evaluate(pool, tasks):
        for r in pool.map(run, tasks, chunksize=2):
            if r["latched_low"] or r["low_ticks"] or r["pulse_tick"] is not None:
                raise ValueError("prepared ordinary policy issued a loaded low target")
            yield r

    validation = list(releases(VALIDATION, 36, 60, right_only=False))
    assert train_seeds.isdisjoint(c["seed"] for c in validation)
    with ProcessPoolExecutor(
        workers, initializer=ev.init_worker, initargs=([], True)
    ) as pool:
        for seed in SEEDS:
            pop = populations[seed]
            batch = batches[seed]
            tasks = ((c, p, str(i)) for i, p in enumerate(pop) for c in batch)
            rows = list(evaluate(pool, tasks))
            times = np.array([r["time_s"] for r in rows]).reshape(len(pop), len(batch))
            # Give equal weight to the ruler and the weaker relief, and average
            # the two equally supported interpolations within the latter.
            score = np.average(
                times,
                axis=1,
                weights=[2 if c["geometry"] == "nominal" else 1 for c in batch],
            )
            best = int(score.argmax())
            winners.append(pop[best])
            cfg = dict(parent, seed=seed, parameters=pop[best].tolist(), generation=1)
            save(out / f"gain-{seed}.json", cfg)
            save(
                out / f"train-{seed}.json",
                {
                    "population": pop.tolist(),
                    "cases": batch,
                    "seconds": times.tolist(),
                    "scores": score.tolist(),
                    "selected": best,
                },
            )
            print("trained", seed, best, score[0], score[best], flush=True)
        policies = [("parent", origin), *zip(map(str, SEEDS), winners)]
        tasks = ((c, p, label) for c in validation for label, p in policies)
        rows = list(evaluate(pool, tasks))
    (out / "validation.jsonl.gz").write_bytes(
        gzip.compress(
            ("\n".join(json.dumps(r, allow_nan=False) for r in rows) + "\n").encode(),
            mtime=0,
        )
    )
    save(out / "validation-cases.json", validation)


def run(task):
    c, p, label = task
    ev.POLICIES[label] = p
    ev.PREPARATIONS[label] = [0, -1]
    return dict(
        ev.run_one((c, label)),
        geometry=c["geometry"],
        profile=c["options"]["profile"],
        seed=c["seed"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    main(args.out, args.workers)
