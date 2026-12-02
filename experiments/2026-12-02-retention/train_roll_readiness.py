"""Train same-angle roll register readiness and measure time to physical wrist travel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_return_axis import hard, read
from train_visual_replan import PRIOR

from sim import eval_retention as ev
from sim.retention_contact import Contact

TARGETS = (2093, 2084, 2086, 2088, 2090, 2092, 2094, 2096)
TRAIN = (355321, 851071, 205547)
VALID = (359417, 625681)
CHECK = (915697, 515741, 795749)


def initialize():
    ev.init_worker([("base", PRIOR)], True)


def recipe(c, target):
    return dict(c, options=dict(c["options"], empty_release_roll=target))


def readiness(c):
    rows = []
    for target in TARGETS:
        for sign in (-1, 1):
            case = recipe(c, target)
            env = ev.ENV
            env.reset(
                seed=c["seed"],
                options=dict(
                    case["options"],
                    contact=Contact(*c["contact"]),
                    empty_wrist_directions=[0, -1],
                ),
            )
            initial = env.enc.copy()
            tick = None
            for j in range(1, 13):
                _, _, term, trunc, _ = env.step((sign, 0))
                if abs(np.rint(env.enc[0]) - np.rint(initial[0])) >= 1:
                    tick = j
                    break
                if term or trunc:
                    break
            rows.append(
                {
                    "id": c["id"],
                    "target": target,
                    "sign": sign,
                    "start": initial.tolist(),
                    "tick": tick,
                }
            )
    return rows


def run(job):
    c, target = job
    row = ev.run_one((recipe(c, target), "base"))
    row["policy"] = str(target)
    row["start_encoder"] = ev.ENV.preparation["encoder"]
    return row


def batch(pool, out, name, cases, targets):
    rows = list(pool.map(run, [(c, k) for c in cases for k in targets], chunksize=3))
    baseline = {r["id"]: r["start_encoder"] for r in rows if r["policy"] == "2093"}
    for r in rows:
        np.testing.assert_allclose(
            r["start_encoder"], baseline[r["id"]], rtol=0, atol=1e-6
        )
    write_rows(out / f"rollgap-{name}.jsonl.gz", rows)
    return {
        k: {
            "n": len(cases),
            "mean": float(
                np.mean([r["time_s"] for r in rows if r["policy"] == str(k)])
            ),
            "full": sum(r["censored"] for r in rows if r["policy"] == str(k)),
            "latches": sum(r["latched_low"] for r in rows if r["policy"] == str(k)),
        }
        for k in targets
    }


def freeze(out, picked):
    names = list(
        dict.fromkeys([2093, 2090, *(k for k in picked.values() if k is not None)])
    )
    for target in names:
        cfg = read(PRIOR)
        if target != 2093:
            cfg["empty_release_roll"] = target
        save(out / f"rollgap-{target}-policy.json", cfg)
    return names


def main(out, workers):
    with ProcessPoolExecutor(workers, initializer=initialize) as pool:
        mechanics = [
            r for block in pool.map(readiness, hard(964967, 12, 0.5)) for r in block
        ]
        save(out / "rollgap-travel.json", mechanics)
        train = {}
        short = {}
        for seed in TRAIN:
            stats = train[seed] = batch(
                pool, out, f"train-{seed}", hard(seed, 60, 6), TARGETS
            )
            good = sorted(
                (k for k in TARGETS if k != 2093 and not stats[k]["latches"]),
                key=lambda k: stats[k]["mean"],
                reverse=True,
            )
            short[seed] = [2093, *good[:2]]
        names = list(
            dict.fromkeys([2093, 2090, *(k for ks in short.values() for k in ks)])
        )
        val = {
            seed: batch(pool, out, f"select-{seed}", hard(seed, 60, 10), names)
            for seed in VALID
        }

        def score(k):
            d = [s[k]["mean"] - s[2093]["mean"] for s in val.values()]
            return float(np.mean(d) + 0.5 * min(d))

        picked = {}
        for seed, ks in short.items():
            good = [
                k
                for k in ks
                if all(s[k]["latches"] == 0 for s in (train[seed], *val.values()))
            ]
            picked[seed] = max(good, key=score) if good else None
        save(
            out / "rollgap-selection.json",
            {"train": train, "shortlists": short, "validation": val, "chosen": picked},
        )
        names = freeze(out, picked)
        results = {}
        for seed in (*CHECK, None):
            results[str(seed or "dev")] = batch(
                pool, out, f"check-{seed or 'dev'}", hard(seed, 72, 60), names
            )
        save(out / "rollgap-check.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=16)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--archive", action="store_true")
    mode.add_argument("--repeat-push", action="store_true")
    a = p.parse_args()
    if a.archive or a.repeat_push:
        from check_ready_launch import archived

        winners = read(a.out / "rollgap-selection.json")["chosen"]
        names = freeze(a.out, winners)
        policies = [(str(k), read(a.out / f"rollgap-{k}-policy.json")) for k in names]
        if a.repeat_push:
            ids = {"center-brake-push/1/0", "center-brake-push/1/2"}
            archived(
                a.out,
                a.workers,
                [*reversed(policies), ("parent-copy", read(PRIOR))],
                "rollgap-push-repeat.jsonl.gz",
                case_ids=ids,
            )
        else:
            archived(a.out, a.workers, policies, "rollgap-archive.jsonl.gz")
    else:
        main(a.out, a.workers)
