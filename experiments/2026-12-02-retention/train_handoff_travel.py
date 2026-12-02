"""Fit the timing and finite encoder travel of an ordinary roll correction across calibrated pitch models."""

import argparse
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
from check_wrist_response import install_motor
from recorded_takeover import DATA, stop_time
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_printed_feedback import spec
from train_return_axis import read
from train_wrist_response import calibrated, constant


def population(out):
    prior = read(out.parent / "wrist-response6/moving-entry-policy.json")
    fixed = constant(0, 1)
    fixed["wrist_response"]["entry_speed_mm_s"] = prior["wrist_response"][
        "entry_speed_mm_s"
    ]
    policies = {"incumbent": prior, "timed": fixed}
    for start, length, travel in product((2, 6, 9), (10, 20), (5, 11)):
        policies[f"{start}-{length}-{travel}"] = dict(
            fixed,
            wrist_response=dict(
                fixed["wrist_response"],
                ticks=[start, start + length],
                roll_travel_counts=travel,
            ),
        )
    return policies


def group(
    out,
    name,
    seed,
    stages,
    method,
    hz,
    motor,
    configs,
    horizon,
    workers,
    *,
    require_pre_stop=False,
):
    cases, info, initialize = calibrated(seed, stages, hz, method)
    if require_pre_stop:
        for anchor, *_ in cases:
            meta = read(DATA / (anchor["name"] + ".json"))
            stop = stop_time(meta)
            if not np.isfinite(stop) or not anchor["receipt_s"] < stop:
                raise ValueError(f"missing or expired actual stop for {anchor['name']}")
    if motor != "mixed":
        pars, delay = read(out.parent / "wrist-response6/pitch-response.json")[
            "models"
        ][motor]
        cases = [(*c[:4], delay) for c in cases]
        initialize = partial(install_motor, initialize, pars)
    save(
        out / f"roll-{name}-inputs.json",
        {
            "cases": spec(cases),
            "meta": info,
            "hz": hz,
            "method": method,
            "motor": motor,
            "seed": seed,
        },
    )
    res = paired(cases, list(configs.items()), horizon, workers, initialize=initialize)
    rows = [dict(info[i // len(configs)], **r) for i, r in enumerate(res)]
    write_rows(out / f"roll-{name}.jsonl.gz", rows)
    result = {policy: [] for policy in configs}
    recordings = sorted({r["name"] for r in rows})
    for policy, backend, recording in product(configs, ("cpu", "gpu"), recordings):
        cell = [
            r[backend]
            for r in rows
            if r["cpu"]["policy"] == policy and r["name"] == recording
        ]
        result[policy].append(
            {
                "backend": backend,
                "record": recording,
                "mean": float(np.mean([r["time_s"] for r in cell])),
                "full": sum(r["time_s"] >= horizon for r in cell),
                "latches": sum(r["latched_low"] for r in cell),
                "uninterrupted": sum(
                    r["time_s"] >= horizon and r["stop"] is None for r in cell
                ),
            }
        )
    return result


def rank(groups, policies):
    def score(k):
        diffs = [
            r["mean"] - b["mean"]
            for g in groups
            for r, b in zip(g[k], g["incumbent"], strict=True)
        ]
        return float(np.mean(diffs) + 0.5 * min(diffs))

    return sorted(
        (k for k in policies if all(not r["latches"] for g in groups for r in g[k])),
        key=score,
        reverse=True,
    )


def main(out, workers):
    pol = population(out)
    save(out / "roll-policies.json", pol)
    training = []
    for name, seed, method, motor in (
        ("train-side", 797473, "old-early", "prior-2"),
        ("train-wrist", 478723, "wrist-late", "fitted"),
        ("train-mixed", 236293, "old-early", "mixed"),
    ):
        training.append(
            group(out, name, seed, [1, 3, 4], method, 480, motor, pol, 8, workers)
        )
    order = rank(training, pol)
    shortlist = {k: pol[k] for k in dict.fromkeys(["incumbent", "timed", *order[:5]])}
    valid = []
    for name, seed, method, motor in (
        ("select-side", 616589, "old-early", "fitted"),
        ("select-wrist", 878663, "wrist-late", "prior-2"),
    ):
        valid.append(
            group(
                out, name, seed, [0, 3, 5], method, 480, motor, shortlist, 12, workers
            )
        )
    order2 = rank(valid, shortlist)
    winner = order2[0]
    challenger = next((k for k in order2 if k not in ("incumbent", "timed")), None)
    save(
        out / "roll-selection.json",
        {
            "training": training,
            "order": order,
            "validation": valid,
            "order2": order2,
            "winner": winner,
            "challenger": challenger,
        },
    )
    chosen = {
        k: pol[k]
        for k in dict.fromkeys(["incumbent", "timed", winner, challenger])
        if k
    }
    save(out / "roll-selected.json", pol[winner])
    checks = []
    for name, seed, method, hz, motor in (
        ("check-side", 380713, "old-early", 480, "mixed"),
        ("check-wrist", 188137, "wrist-late", 480, "prior-2"),
        ("check-fine", 483863, "wrist-late", 1920, "fitted"),
    ):
        checks.append(
            group(out, name, seed, [0, 2, 5], method, hz, motor, chosen, 60, workers)
        )
    save(out / "roll-check.json", checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    main(a.out, a.workers)
