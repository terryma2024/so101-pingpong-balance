"""Train release pitch register readiness and visual interception on independent paired simulation seeds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_projected_roll import init_generic
from train_return_axis import hard, read

from sim import eval_retention as ev

TRAIN = (214943, 781117, 601247)
VALID = (279479, 384821)
CHECK = (334897, 705403, 982939)


def population(out):
    base = read(out.parent / "wrist-response6/moving-entry-policy.json")
    configs = {"base": base}
    for gap in (None, 0, 4, 10):
        prepared = dict(base) if gap is None else dict(base, empty_pitch_ready_gap=gap)
        for i, rule in enumerate((None, [0.25, 12, 4], [0.4, 8, 8], [0.55, 4, 14])):
            if gap is None and rule is None:
                continue
            key = f"{gap}-{i}"
            configs[key] = (
                prepared if rule is None else dict(prepared, pitch_intercept=rule)
            )
    return configs


def init(configs):
    init_generic(list(configs.items()))
    for n, cfg in configs.items():
        if "empty_pitch_ready_gap" in cfg:
            ev.LEVEL_POLICIES[n] = {
                "empty_pitch_ready_gap": cfg["empty_pitch_ready_gap"]
            }


class Travel:
    def __init__(self):
        self.two_ticks = None
        self.max_rise = 0

    def append(self, sample):
        e = ev.ENV
        if e.tick > 25:
            return
        delta = round(sample[6]) - round(e.preparation["encoder"][1])
        self.max_rise = max(self.max_rise, delta)
        if self.two_ticks is None and delta >= 2:
            self.two_ticks = e.tick


def run(job):
    travel = Travel()
    c, k = job
    row = ev.run_one(job, travel)
    return {
        "id": c["id"],
        "policy": k,
        "seconds": row["time_s"],
        "full": row["censored"],
        "latch": row["latched_low"],
        "stop": row["stop"],
        "stop_s": row["stop_s"],
        "pulse": row["pulse_tick"],
        "rise": travel.max_rise,
        "rise_tick": travel.two_ticks,
        "encoder": np.rint(ev.ENV.preparation["encoder"]).astype(int).tolist(),
    }


def evaluate(pool, cases, names):
    return list(pool.map(run, ((c, k) for c in cases for k in names), chunksize=3))


def summary(rows):
    result = {}
    for k in dict.fromkeys(r["policy"] for r in rows):
        group = [r for r in rows if r["policy"] == k]
        result[k] = {
            "count": len(group),
            "full": sum(r["full"] for r in group),
            "mean": float(np.mean([r["seconds"] for r in group])),
            "latches": sum(r["latch"] for r in group),
            "rises": sum(r["rise_tick"] is not None for r in group),
            "uninterrupted": sum(r["full"] and r["stop"] is None for r in group),
        }
    return result


def main(out, workers):
    configs = population(out)
    save(out / "ready-policies.json", configs)
    with ProcessPoolExecutor(workers, initializer=init, initargs=(configs,)) as pool:
        train = {}
        shortlists = {}
        for seed in TRAIN:
            rr = evaluate(pool, hard(seed, 72, 8), configs)
            write_rows(out / f"ready-train-{seed}.jsonl.gz", rr)
            cell = train[seed] = summary(rr)
            seq = sorted(
                (k for k in configs if not cell[k]["latches"] and k != "base"),
                key=lambda k: cell[k]["mean"],
                reverse=True,
            )
            shortlists[seed] = ["base", *seq[:4]]
        validation = {}
        valid_names = list(
            dict.fromkeys(k for names in shortlists.values() for k in names)
        )
        for seed in VALID:
            rr = evaluate(pool, hard(seed, 72, 12), valid_names)
            write_rows(out / f"ready-validation-{seed}.jsonl.gz", rr)
            validation[seed] = summary(rr)
        winners = {}
        for seed, names in shortlists.items():

            def score(k):
                gains = [c[k]["mean"] - c["base"]["mean"] for c in validation.values()]
                return float(np.mean(gains) + min(gains))

            valid = [
                k
                for k in names
                if all(not c[k]["latches"] for c in (train[seed], *validation.values()))
            ]
            winners[seed] = max(valid, key=score) if valid else None
        save(
            out / "ready-selection.json",
            {
                "train": train,
                "shortlist": shortlists,
                "validation": validation,
                "winners": winners,
            },
        )
        names = list(dict.fromkeys(["base", *(k for k in winners.values() if k)]))
        for k in names:
            save(out / f"ready-{k}.json", configs[k])
        checks = {}
        for seed in (*CHECK, None):
            rr = evaluate(pool, hard(seed, 72, 60), names)
            write_rows(out / f"ready-check-{seed or 'dev'}.jsonl.gz", rr)
            checks[seed or "dev"] = summary(rr)
        save(out / "ready-check.json", checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=20)
    a = p.parse_args()
    main(a.out, a.workers)
