"""Learn a single camera-conditioned decision from matched MJWarp survival returns."""

import argparse
import json
from copy import copy
from pathlib import Path

import branch_replay as replay
import numpy as np

from sim.eval_retention import cases
from sim.retention_contact import Contact
from sim.retention_mjwarp import WarpRelease
from sim.train_retention_pulse import finish_batch, outcome


def collect(seed, out, per_cell):
    replay.init()
    candidates = [None, *replay.bank.values()]
    env = replay.env
    manifest = list(cases("dev5", per_cell, 8.0, True, release_seed=seed))
    with out.open("x") as stream:
        for offset in range(0, len(manifest), 8):
            groups = {}
            for case in manifest[offset : offset + 8]:
                env.reset(
                    seed=case["seed"],
                    options=dict(case["options"], contact=Contact(*case["contact"])),
                )
                source = copy(env)
                source.m, source.d = copy(env.m), copy(env.d)
                groups.setdefault(frozenset(source.support_ids), []).append(
                    (case, source)
                )
            for group in groups.values():
                batch = WarpRelease(
                    group[0][1], len(candidates), [source for _, source in group[1:]]
                )
                actors = [
                    replay.BranchController(replay.gains, seq, 6)
                    for _ in group
                    for seq in candidates
                ]
                finish_batch(batch, actors)
                for i, (case, _) in enumerate(group):
                    j = i * len(candidates)
                    worlds = batch.worlds[j : j + len(candidates)]
                    row = {
                        "release_seed": case["seed"],
                        "group": case["group"],
                        "moving": case["moving"],
                        "features": actors[j].features,
                        "seconds": [outcome(w)["time_s"] for w in worlds],
                        "locked": [bool(w.latched_low) for w in worlds],
                    }
                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)


def fit(rows, min_leaf=24):
    valid = [r for r in rows if r["features"] is not None]
    x = np.asarray([r["features"] for r in valid])
    returns = np.asarray([r["seconds"] for r in valid])
    locks = np.asarray([r["locked"] for r in valid])
    differences = returns - returns[:, :1]

    def choose(ids):
        d = differences[ids]
        lower = d.mean(0) - d.std(0) / np.sqrt(len(ids))
        lower[locks[ids].any(axis=0)] = -np.inf
        best = int(lower.argmax()) if np.isfinite(lower).any() else 0
        return best, float(lower[best] * len(ids)) if np.isfinite(
            lower[best]
        ) else -8.0 * len(ids)

    def tree(ids, depth):
        action, score = choose(ids)
        node = {"action": action}
        split = None
        if depth:
            for f in range(x.shape[1]):
                for threshold in np.unique(
                    np.quantile(x[ids, f], np.arange(1, 10) / 10)
                ):
                    mask = x[ids, f] <= threshold
                    if min(mask.sum(), (~mask).sum()) < min_leaf:
                        continue
                    left, right = ids[mask], ids[~mask]
                    value = choose(left)[1] + choose(right)[1]
                    if value > score + 1.0e-6:
                        score = value
                        split = (f, threshold, left, right)
        if split:
            f, t, left, right = split
            node = {
                "feature": f,
                "threshold": float(t),
                "left": tree(left, depth - 1),
                "right": tree(right, depth - 1),
            }
        return node

    return tree(np.arange(len(x)), 3)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--per-cell", default=36, type=int)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    collect(args.seed, args.out, args.per_cell)
    rows = [json.loads(l) for l in args.out.read_text().splitlines()]
    model = {
        "seed": args.seed,
        "decision_tick": 6,
        "options": [None, *replay.bank],
        "tree": fit(rows),
    }
    args.out.with_suffix(".json").write_text(
        json.dumps(model, indent=2, allow_nan=False) + "\n"
    )
