"""Fit a shared loaded-wrist opening across right/tip recordings; withhold a repeat of each."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from check_profile_launch import cases
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_return_axis import read

from sim import eval_retention as ev
from sim.retention_edge_pulse import EdgePulseFeedback
from sim.retention_replan import COMMANDS


def initialize(bank):
    ev.init_worker([], True)
    ev.PULSES.update({k: (EdgePulseFeedback, cfg) for k, cfg in bank.items()})


def score(rows, label):
    r = [x for x in rows if x["policy"] == label]
    times = np.array([x["time_s"] for x in r])
    return (
        np.mean(times) + np.quantile(times, 0.25)
        if not any(x["latched_low"] for x in r)
        else -1
    )


def main(out, workers):
    _, cs = cases(out)
    base = read(out / "base-policy.json")
    bank = {"base": base}
    for tick in (4, 12, 32):
        for a in range(1, len(COMMANDS)):
            bank[f"{tick}-{a}"] = dict(
                base,
                position_opening={"action": a},
                position_opening_settings={"ticks": tick},
            )
    for c in cs:
        c.update(group="warp", moving=True, family=0)
    right = read(out / "profile-tracks.json")["right-low"]["folds"]
    tip = read(out / "rounded-fit.json")["tip-low"]["folds"]
    results = []
    selection = {}
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(bank,)) as pool:
        for train_rep in (1, 2):
            geometries = {
                "right-low": ["smooth-measured", right[train_rep - 1]["selected"]],
                "tip-low": ["0,0,0", tip[train_rep - 1]["selected"]],
            }
            valid = [
                c
                for c in cs
                if c["id"].split("/")[2] in geometries[c["id"].split("/")[0]]
            ]
            tr = [
                dict(c, options=dict(c["options"], horizon=5))
                for c in valid
                if int(c["id"].split("/")[1]) == train_rep
            ]
            te = [c for c in valid if int(c["id"].split("/")[1]) != train_rep]
            assert len(tr) == len(te) == 32
            short = list(
                pool.map(ev.run_one, [(c, k) for c in tr for k in bank], chunksize=3)
            )
            write_rows(out / f"loaded-train-{train_rep}.jsonl.gz", short)
            best = max(bank, key=lambda k: score(short, k))
            selection[train_rep] = {
                "chosen": best,
                "geometry": geometries,
                "trained_on": train_rep,
                "test_on": 3 - train_rep,
                "policy": bank[best],
                "scores": {k: score(short, k) for k in bank},
            }
            rs = list(
                pool.map(
                    ev.run_one,
                    [(c, k) for c in te for k in dict.fromkeys(["base", best])],
                    chunksize=2,
                )
            )
            results.extend(dict(r, trained_on=train_rep) for r in rs)
    save(out / "loaded-selection.json", selection)
    write_rows(out / "loaded-held.jsonl.gz", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    main(a.out, a.workers)
