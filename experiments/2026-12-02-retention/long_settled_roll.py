"""Separate setup preparation from continuing wrist feedback on new 300-second releases."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from settled_roll_study import SEEDS, write_rows
from train_camera_feedback import PARENT, releases, save
from train_settled_feedback import target_for

from sim import eval_retention as ev


def run(task):
    c, label, target = task
    actor = "fixed" if label == "passive-setup" else "gain3"
    opt = dict(c["options"], empty_release_roll=target, empty_wrist_directions=[0, -1])
    r = ev.run_one((dict(c, options=opt), actor))
    if r["latched_low"] or r["low_ticks"]:
        raise ValueError("unexpected low pitch")
    return dict(r, policy=label, seed=c["seed"], profile=opt["profile"], target=target)


def main(out, workers):
    seed = 930137
    rng = np.random.default_rng(106463)
    cells = defaultdict(list)
    for c in releases(seed, 36, 300, right_only=False):
        if c["geometry"] == "nominal":
            cells[c["id"].split("-0")[0], c["moving"], c["options"]["profile"]].append(
                c
            )
    assert len(cells) == 16 and all(len(group) == 9 for group in cells.values())
    batch = [
        group[i]
        for group in cells.values()
        for i in rng.choice(len(group), 2, replace=False)
    ]
    recipes = json.loads((out / "recipes.json").read_bytes())
    # First training seed, fixed before the held-out launches. The third seed
    # independently picked the same register for each measured setup.
    rec = recipes[f"setup-{SEEDS[0]}"]
    tasks = []
    for c in batch:
        known = target_for(rec, c["options"]["profile"], True)
        tasks.extend(
            (c, label, t)
            for label, t in (
                ("parent", 2093),
                ("uniform", rec["fixed"]["target"]),
                ("setup", known),
                ("passive-setup", known),
            )
        )
    with ProcessPoolExecutor(
        workers, initializer=ev.init_worker, initargs=([("gain3", PARENT)], True)
    ) as pool:
        rows = list(pool.map(run, tasks, chunksize=1))
    write_rows(out / "long.jsonl.gz", rows)
    save(
        out / "long-summary.json",
        {
            label: {
                "n": len(batch),
                "held": sum(r["censored"] for r in rows if r["policy"] == label),
                "mean_s": float(
                    np.mean([r["time_s"] for r in rows if r["policy"] == label])
                ),
            }
            for label in ("parent", "uniform", "setup", "passive-setup")
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    main(args.out, args.workers)
