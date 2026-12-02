"""Train the empty-wrist starting posture for the frozen response controller without observing the future release."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_empty_level import action, recipes, run
from train_projected_roll import init_generic
from train_return_axis import hard, read
from train_wrist_response import base

from sim import eval_retention as ev


def candidates():
    return [None, *recipes(919393), *recipes(347273)[3:]]


def collect(cases, levels, cfg, workers):
    policies = [("response", cfg)]
    init_generic(policies)
    poses = {}
    tasks = []
    indexes = []
    for c in cases:
        opt = c["options"]
        key = (
            tuple(opt["joints_deg"])
            + tuple(opt["start_counts"])
            + tuple(opt.get("hold_counts", []))
        )
        if key not in poses:
            poses[key] = [action(c, v) if v is not None else {} for v in levels]
        positions = {}
        row = []
        for recipe in poses[key]:
            code = json.dumps(recipe, sort_keys=True)
            if code not in positions:
                positions[code] = len(tasks)
                tasks.append((c, recipe, "response"))
            row.append(positions[code])
        indexes.append(row)
    with ProcessPoolExecutor(
        workers, initializer=init_generic, initargs=(policies,)
    ) as pool:
        rr = list(pool.map(run, tasks, chunksize=3))
    return [
        {
            "id": c["id"],
            "seconds": [rr[i]["time_s"] for i in ids],
            "full": [rr[i]["censored"] for i in ids],
            "rejected": [not rr[i]["admitted"] for i in ids],
            "latch": [rr[i]["latched_low"] for i in ids],
        }
        for c, ids in zip(cases, indexes, strict=True)
    ]


def rank(cells):
    ts = np.stack([np.array([r["seconds"] for r in rs]) for rs in cells])
    gains = (ts - ts[:, :, :1]).mean(1)
    blocks = np.array(
        [
            [
                np.any(np.array([r[k] for r in rs]), axis=0)
                for k in ("latch", "rejected")
            ]
            for rs in cells
        ]
    ).any(axis=(0, 1))
    return np.where(blocks, -1e5, gains.mean(0) + 0.7 * gains.min(0))


def main(out, workers):
    cfg = read(out / "policy.json")
    levels = candidates()
    groups = []
    for seed in (283711, 439849):
        rs = collect(hard(seed, 48, 8), levels, cfg, workers)
        write_rows(out / f"prepare-train-{seed}.jsonl.gz", rs)
        groups.append(rs)
    scores = rank(groups)
    # Distinct return columns are a cheap way to avoid rechecking identical preparation recipes.
    order = [0]
    seen = set()
    for i in np.argsort(-scores, kind="stable"):
        if scores[i] < -1e4:
            continue
        signature = tuple(r["seconds"][i] for group in groups for r in group)
        if signature in seen:
            continue
        seen.add(signature)
        if i != 0:
            order.append(int(i))
        if len(order) >= 9:
            break
    short = [levels[i] for i in order]
    groups = []
    for seed in (246719, 762371):
        rs = collect(hard(seed, 72, 12), short, cfg, workers)
        write_rows(out / f"prepare-select-{seed}.jsonl.gz", rs)
        groups.append(rs)
    ss = rank(groups)
    best = int(np.argmax(ss))
    config = dict(cfg)
    if best:
        config["empty_level_policy"] = short[best]
    save(out / "prepared-policy.json", config)
    save(
        out / "prepare-fit.json",
        {
            "levels": levels,
            "score": scores.tolist(),
            "shortlist": order,
            "selection": ss.tolist(),
            "chosen": order[best],
        },
    )


def init_checked(pol):
    init_generic(pol)
    for k, cfg in pol:
        if "empty_level_policy" in cfg:
            ev.LEVEL_POLICIES[k] = {"empty_level_policy": cfg["empty_level_policy"]}


def check(out, workers):
    tuned = read(out / "prepared-policy.json")
    pol = [
        ("base", base()),
        ("response", read(out / "policy.json")),
        ("prepared", tuned),
    ]
    init_checked(pol)
    for seed in (None, 862373, 528391, 396773):
        rs = hard(seed, 72, 60)
        with ProcessPoolExecutor(
            workers, initializer=init_checked, initargs=(pol,)
        ) as pool:
            rr = list(
                pool.map(run, [(c, {}, k) for c in rs for k, _ in pol], chunksize=3)
            )
        write_rows(out / f"prepared-check-{seed or 'dev'}.jsonl.gz", rr)
    if "empty_level_policy" not in tuned:
        return
    others = [
        c
        for c in ev.cases("dev6", 72, 60, True)
        if not (c["group"] == "combined" and c["moving"])
    ]
    with ProcessPoolExecutor(
        workers, initializer=init_checked, initargs=(pol,)
    ) as pool:
        rr = list(pool.map(run, [(c, {}, "prepared") for c in others], chunksize=3))
    write_rows(out / "prepared-other.jsonl.gz", rr)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    (check if a.check else main)(a.out, a.workers)
