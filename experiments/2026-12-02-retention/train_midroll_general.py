"""Train intermediate empty-roll waypoints on fresh broad releases under both recorded roll-response fits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
from fit_wrist_response import load
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_position_opening import cells
from train_return_axis import read

from sim import eval_retention as ev

TRAIN = (613243, 438091, 824531)
SCREEN = (207491, 237859)
CHECK = (732163, 638717)


def population(base):
    bank = {"base": base}
    for seed in TRAIN:
        rng = np.random.default_rng(seed)
        for j in range(14):
            config = dict(
                base,
                empty_roll_waypoint=int(
                    rng.choice([2079, 2081, 2083, 2085, 2087, 2089, 2091])
                ),
                empty_release_roll=int(
                    rng.choice([2085, 2088, 2090, 2092, 2094, 2096, 2098])
                ),
                empty_release_pitch=int(rng.choice([2315, 2317, 2319, 2321])),
                ordinary_pitch_rise_limit=12,
            )
            act = int(rng.choice([0, 1, 2, 9]))
            if act:
                config.update(
                    position_opening={"action": act},
                    position_opening_settings={"ticks": int(rng.choice([4, 8, 12]))},
                )
            bank[f"{seed}-{j}"] = config
    return bank


def cases(seed, n, horizon, fit):
    result = []
    for c in cells(seed, n, horizon):
        for name, opt in [
            ("prior", {}),
            (
                "refit",
                {"roll_motor_fit": fit["refit"], "roll_delay_ticks": fit["delay"]},
            ),
        ]:
            result.append(dict(c, id=c["id"] + "/" + name, options=c["options"] | opt))
    return result


def scores(rows):
    labels = list(dict.fromkeys(r["policy"] for r in rows))
    base = {r["id"]: r["time_s"] for r in rows if r["policy"] == "base"}
    result = {}
    for k in labels:
        rs = [r for r in rows if r["policy"] == k]
        if any(r["latched_low"] or r["stop"] in ("encoder", "tracking") for r in rs):
            continue
        means = [
            np.mean(
                [
                    r["time_s"] - base[r["id"]]
                    for r in rs
                    if r["moving"] == m and r["id"].endswith("/" + motor)
                ]
            )
            for m, motor in product((True, False), ("prior", "refit"))
        ]
        result[k] = float(0.5 * min(means) + np.mean(means))
    return result


def main(out, workers):
    base = read(out.parent / "surveyed-tip6/general-base-policy.json")
    fit = read(out / "high-roll-records.json")
    train_population(
        out, workers, population(base), partial(cases, fit=fit), TRAIN, SCREEN, CHECK
    )


def train_population(
    out, workers, bank, sample, train_seeds, screen_seeds, check_seeds
):
    directory = out / "general"
    directory.mkdir(exist_ok=True)
    for k, v in bank.items():
        save(directory / (k + ".json"), v)
    with ProcessPoolExecutor(
        workers,
        initializer=ev.init_worker,
        initargs=([(k, directory / (k + ".json")) for k in bank], True),
    ) as pool:

        def batch(cs, ks, name):
            rows = list(
                pool.map(ev.run_one, [(c, k) for c in cs for k in ks], chunksize=3)
            )
            write_rows(directory / (name + ".jsonl.gz"), rows)
            return rows

        short = {}
        for seed in train_seeds:
            labels = ["base", *(k for k in bank if k.startswith(str(seed) + "-"))]
            sc = scores(batch(sample(seed, 36, 5), labels, f"train-{seed}"))
            short[seed] = [
                "base",
                *sorted([k for k in sc if k != "base"], key=sc.get, reverse=True)[:3],
            ]
        keys = list(dict.fromkeys(k for ks in short.values() for k in ks))
        val = [
            scores(batch(sample(seed, 36, 8), keys, f"select-{seed}"))
            for seed in screen_seeds
        ]
        chosen = {}
        for seed, ks in short.items():
            valid = [k for k in ks if all(k in s for s in val)]
            chosen[seed] = (
                max(
                    valid,
                    key=lambda k: (
                        min(v[k] for v in val) + 0.25 * np.mean([v[k] for v in val])
                    ),
                )
                if valid
                else None
            )
        save(
            directory / "frozen.json",
            {"chosen": chosen, "shortlist": short, "screen": val},
        )
        final = list(dict.fromkeys(["base", *(k for k in chosen.values() if k)]))
        for seed in check_seeds:
            batch(sample(seed, 36, 60), final, f"check-{seed}")
        dev = [
            c
            for c in ev.cases("dev6", 72, 60, True)
            if c["group"] in ("combined", "slippery")
            or (c["group"] == "nominal" and not c["moving"])
        ]
        # The baseline's five cells were replayed with the standard policy loader in the previous study.
        prior = load(out.parent / "surveyed-tip6/general-dev-core.jsonl.gz")
        rows = [r for r in prior if r["policy"] == "base"]
        assert {r["id"] for r in rows} == {c["id"] for c in dev}
        others = final[1:]
        if others:
            rows += list(
                pool.map(ev.run_one, [(c, k) for c in dev for k in others], chunksize=3)
            )
        write_rows(directory / "dev-core.jsonl.gz", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--archive", action="store_true")
    a = p.parse_args()
    if a.archive:
        from check_ready_launch import archived

        directory = a.out / "general"
        chosen = read(directory / "frozen.json")["chosen"]
        labels = dict.fromkeys(["base", *(k for k in chosen.values() if k)])
        archived(
            a.out,
            a.workers,
            [(k, read(directory / (k + ".json"))) for k in labels],
            "general/archive.jsonl.gz",
        )
    else:
        main(a.out, a.workers)
