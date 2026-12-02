"""Learn when to keep the ordinary brake from paired delayed-camera counterfactuals."""

import argparse
import json
from pathlib import Path

import numpy as np
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_empty_level import EDGE
from train_printed_feedback import spec
from train_projected_roll import generic
from train_right_stroke import cases

from sim import eval_retention as ev


def matrix(rows, n):
    time = np.array([[r[b]["time_s"] for b in ("cpu", "gpu")] for r in rows])
    held = np.array([[r["cpu"]["held"], r["gpu"]["censored"]] for r in rows])
    low = np.array([[r[b]["latched_low"] for b in ("cpu", "gpu")] for r in rows])
    return time.reshape(-1, n, 2), held.reshape(-1, n, 2), low.reshape(-1, n, 2)


def main(out, workers):
    fit = json.loads((out / "fit.json").read_bytes())
    motor = json.loads((out / "roll-servo.json").read_bytes())["local"]
    ids = ["3-108", "0-158", "4-50"]
    tr = cases({i: fit["models"][i] for i in ids}, 637183, 10, True)
    tr = [
        (dict(c, roll_parameters=motor) if j // len(ids) % 2 else c, p, i, s, d)
        for j, (c, p, i, s, d) in enumerate(tr)
    ]
    base = json.loads(EDGE.read_bytes())
    family = [
        json.loads((out / f"stroke-{s}.json").read_bytes()) for s in (275119, 504941)
    ]
    for roll, pitch in ((16, 2314), (0, 2314), (16, 2354), (-12, 2354)):
        family.append(
            dict(base, lateral_stroke=[18, 14, 1.2, 9, roll, pitch, 12, roll, pitch])
        )
    choices = [("base", base)]
    for i, cfg in enumerate(family):
        choices.extend(
            (f"{i}/{tick}", dict(cfg, lateral_decision={"tick": tick}))
            for tick in (0, 4, 7, 10)
        )
    allrows = {}
    for j in range(0, len(choices), 5):
        subset = choices[j : j + 5]
        rows = paired(tr, subset, 14, workers)
        for k, (label, cfg) in enumerate(subset):
            allrows[label] = rows[k :: len(subset)]
    write_rows(
        out / "decision-train.jsonl.gz",
        [r for label, _ in choices for r in allrows[label]],
    )
    n = len(ids)
    bt, bh, bl = matrix(allrows["base"], n)

    def fitness(t, h, l):
        difference = h.sum(axis=0) - bh.sum(axis=0)
        return (
            int(l.sum()),
            int(np.maximum(-difference, 0).sum()),
            -int(h.sum()),
            -float(t.mean()),
        )

    pool = [(fitness(bt, bh, bl), "base", {}, bt, bh)]
    for label, cfg in choices[1:]:
        rows = allrows[label]
        t, h, l = matrix(rows, n)
        features = np.array(
            [
                [
                    r[b]["decision"] if r[b]["decision"] is not None else [np.nan] * 8
                    for b in ("cpu", "gpu")
                ]
                for r in rows
            ]
        ).reshape(-1, n, 2, 8)
        best = None
        for index in range(8):
            x = features[:, :, :, index]
            good = x[np.isfinite(x)]
            if len(good) == 0:
                continue
            for cutoff in np.unique(
                np.quantile(good, [0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95])
            ):
                for above in (False, True):
                    use = np.isfinite(x) & ((x > cutoff) == above)
                    times = np.where(use, t, bt)
                    holds = np.where(use, h, bh)
                    rank = fitness(times, holds, np.where(use, l, bl))
                    if best is None or rank < best[0]:
                        predicate = {
                            "tick": cfg["lateral_decision"]["tick"],
                            "feature": index,
                            "threshold": float(cutoff),
                            "above": above,
                        }
                        best = (rank, label, predicate, times, holds)
        if best:
            pool.append(best)
    pool.sort(key=lambda v: v[0])
    finalists = []
    for rank, label, pred, t, h in pool[:8]:
        cfg = dict(dict(choices)[label])
        if label != "base":
            cfg["lateral_decision"] = pred
        finalists.append((label, cfg))
    if "base" not in dict(finalists):
        finalists.append(("base", base))
    hard = [
        c
        for c in ev.cases("dev6", 60, 12, True, release_seed=151429)
        if c["moving"] and c["group"] == "combined"
    ]
    general = generic(hard, finalists, workers)
    write_rows(out / "decision-general-train.jsonl.gz", general)

    def hard_metrics(label):
        a = [r for r in general if r["policy"] == label]
        return (
            sum(r["latched_low"] for r in a),
            sum(r["censored"] for r in a),
            float(np.mean([r["time_s"] for r in a])),
        )

    ref = hard_metrics("base")
    eligible = [
        p
        for p in pool
        if p[1] in dict(finalists)
        and hard_metrics(p[1])[0] == 0
        and hard_metrics(p[1])[1] >= ref[1]
        and hard_metrics(p[1])[2] >= ref[2] - 0.05
    ]
    rank, label, pred, t, h = eligible[0]
    cfg = dict(finalists)[label]
    save(out / "decision.json", cfg)
    # Re-evaluate the instantiated policy, including the camera gate, to test the offline switch.
    actual = paired(tr, [("decision", cfg)], 14, workers)
    tt, hh, ll = matrix(actual, n)
    write_rows(out / "decision-replay.jsonl.gz", actual)
    agreement = float(np.mean(h == hh))
    save(
        out / "decision-selection.json",
        {
            "selected": label,
            "params": pred,
            "training": spec(tr),
            "reference_rank": fitness(bt, bh, bl),
            "selected_rank": rank,
            "actual_rank": fitness(tt, hh, ll),
            "replay_cap_agreement": agreement,
            "max_time_difference_s": float(np.abs(tt - t).max()),
            "branches": [
                {"id": i, "rank": sc, "params": params} for sc, i, params, _, _ in pool
            ],
            "generic": {l: hard_metrics(l) for l, _ in finalists},
        },
    )
    print(
        label,
        pred,
        "replay",
        agreement,
        fitness(bt, bh, bl),
        fitness(tt, hh, ll),
        flush=True,
    )


def check(out, workers):
    fit = json.loads((out / "fit.json").read_bytes())
    ids = ["4-86", "3-9", "4-68"]
    models = {i: fit["models"][i] for i in ids}
    nine = json.loads((out / "three-fit.json").read_bytes())
    if nine["accepted"]:
        i = nine["accepted"][0]
        models["nine/" + i] = nine["models"][i]
    tr = cases(models, 317539, 12, True)
    servo = json.loads((out / "roll-servo.json").read_bytes())["local"]
    tr = [
        (dict(c, roll_parameters=servo) if j // len(models) % 2 else c, p, m, s, d)
        for j, (c, p, m, s, d) in enumerate(tr)
    ]
    base = json.loads(EDGE.read_bytes())
    cfg = json.loads((out / "decision.json").read_bytes())
    prior = json.loads((out / "stroke.json").read_bytes())
    save(out / "decision-held.json", {"cases": spec(tr), "models": list(models)})
    rows = paired(
        tr, [("base", base), ("stroke", prior), ("decision", cfg)], 300, workers
    )
    write_rows(out / "decision-long.jsonl.gz", rows)
    for key, seed in (("dev6", None), ("fresh", 459091)):
        kwargs = {} if seed is None else {"release_seed": seed}
        hard = [
            c
            for c in ev.cases("dev6", 72, 60, True, **kwargs)
            if c["moving"] and c["group"] == "combined"
        ]
        write_rows(
            out / f"decision-gate-{key}.jsonl.gz",
            generic(hard, [("base", base), ("decision", cfg)], workers),
        )


def development(out, workers):
    cfg = json.loads((out / "decision.json").read_bytes())
    rest = [
        c
        for c in ev.cases("dev6", 72, 60, True)
        if not (c["moving"] and c["group"] == "combined")
    ]
    write_rows(
        out / "decision-dev.jsonl.gz", generic(rest, [("decision", cfg)], workers)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    task = p.add_mutually_exclusive_group()
    task.add_argument("--check", action="store_true")
    task.add_argument("--development", action="store_true")
    a = p.parse_args()
    run = development if a.development else check if a.check else main
    run(a.out, a.workers)
