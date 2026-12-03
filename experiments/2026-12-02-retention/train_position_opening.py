"""Learn eight-tick wrist openings for identical initial views across opposite and static releases."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from fit_wrist_response import load, tree
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_projected_roll import generic, init_generic
from train_return_axis import hard, read
from train_visual_replan import PRIOR

from sim import eval_retention as ev
from sim.retention_contact import Contact
from sim.retention_replan import COMMANDS
from sim.retention_wrist_response import select

TRAIN = (352951, 603881, 838349)
VALID = (144731, 798443)
CHECK = (417017, 653521, 398467)
MODES = (1, -1, 0)


def init():
    base = read(PRIOR)
    pol = [
        (str(a), dict(base, position_opening={"action": a}))
        for a in range(len(COMMANDS))
    ]
    init_generic(pol)


def counterfactual(case):
    view = None
    vel = np.array(case["options"]["velocity_mm_s"])
    times, latches = [], []
    for mode in MODES:
        opt = dict(case["options"], velocity_mm_s=(mode * vel).tolist())
        obs, _ = ev.ENV.reset(
            seed=case["seed"],
            options=dict(
                opt,
                contact=Contact(*case["contact"]),
                empty_wrist_directions=ev.PREPARATIONS["0"],
            ),
        )
        if view is None:
            view = obs
        if (
            not np.array_equal(view, obs)
            or obs[9] <= 0
            or not 0 <= obs[8] <= 0.20
            or np.any(obs[2:4])
        ):
            raise ValueError(
                "matched starts must have identical fresh stationary views"
            )
        runs = [
            ev.run_one((dict(case, options=opt), str(a))) for a in range(len(COMMANDS))
        ]
        times.append([r["time_s"] for r in runs])
        latches.append([r["latched_low"] for r in runs])
    return {
        "id": case["id"],
        "seed": case["seed"],
        "view": (view[:2] * 40).tolist(),
        "velocity": vel.tolist(),
        "seconds": times,
        "latches": latches,
    }


def collect(out, workers):
    out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        for seed in TRAIN:
            rows = list(pool.map(counterfactual, hard(seed, 96, 4), chunksize=1))
            write_rows(out / f"triples-{seed}.jsonl.gz", rows)


def candidates(rows, base):
    x = np.array([r["view"] for r in rows])
    t = np.array([r["seconds"] for r in rows])
    bad = np.array([r["latches"] for r in rows]).any(axis=1)
    gain = t - t[:, :, :1]
    options = {"base": base}
    for depth, leaf, risk in ((1, 12, 0.4), (2, 12, 0.7), (3, 9, 1.0)):
        for penalty in (0.0, 0.7):
            # Only rewards are paired. A tree sees the same two coordinates for all three releases.
            y = (gain[:, 0] + gain[:, 1] + gain[:, 2]) / 3 + penalty * np.minimum(
                gain.min(axis=1), 0
            )
            tr = tree(x, y, bad, np.ones(len(x)), depth, leaf, risk)
            if all(select(tr, v) == 0 for v in x):
                continue
            cfg = dict(base, position_opening=tr)
            if cfg not in options.values():
                options[f"d{depth}-p{penalty}"] = cfg
    return options


def cells(seed, n, horizon):
    return [
        c
        for c in ev.cases("dev6", n, horizon, True, release_seed=seed)
        if c["group"] == "combined"
    ]


def fit(out, workers):
    base = read(PRIOR)
    pol = {"base": base}
    choices = {}
    for seed in TRAIN:
        opts = candidates(load(out / f"triples-{seed}.jsonl.gz"), base)
        keys = ["base"]
        for name, cfg in opts.items():
            if name == "base":
                continue
            key = next((k for k, v in pol.items() if v == cfg), f"{seed}-{name}")
            pol[key] = cfg
            keys.append(key)
        choices[seed] = keys
    save(out / "candidates.json", pol)
    panels = []
    for seed in VALID:
        rr = generic(cells(seed, 60, 8), list(pol.items()), workers)
        write_rows(out / f"select-{seed}.jsonl.gz", rr)
        panels.extend(
            [[r for r in rr if r["moving"] == moving] for moving in (True, False)]
        )
    score = {}
    for k in pol:
        delta = []
        latches = 0
        for panel in panels:
            rows = [r for r in panel if r["policy"] == k]
            ref = [r for r in panel if r["policy"] == "base"]
            assert [r["id"] for r in rows] == [r["id"] for r in ref]
            delta.append(
                float(
                    np.mean(
                        [
                            a["time_s"] - b["time_s"]
                            for a, b in zip(rows, ref, strict=True)
                        ]
                    )
                )
            )
            latches += sum(r["latched_low"] for r in rows)
        score[k] = {
            "deltas": delta,
            "latches": latches,
            "score": float(np.average(delta, weights=[2, 1, 2, 1]) + 0.5 * min(delta)),
        }
    picked = {}
    diagnostic = {}
    for seed, keys in choices.items():
        allowed = [k for k in keys if not score[k]["latches"]]
        rank = lambda k: score[k]["score"]
        picked[seed] = max(allowed, key=rank) if allowed else None
        alternatives = [k for k in allowed if k != "base"]
        diagnostic[seed] = max(alternatives, key=rank) if alternatives else None
    save(
        out / "selection.json",
        {
            "choices": choices,
            "scores": score,
            "selected": picked,
            "best_nonbase": diagnostic,
        },
    )


def main(out, workers):
    collect(out, workers)
    fit(out, workers)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=28)
    a = p.parse_args()
    main(a.out, a.workers)
