"""Fit the follow-up wrist decision first, then train the opening decision on out-of-fold follow-up returns."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_printed_feedback import spec
from train_projected_roll import generic
from train_return_axis import hard
from train_wrist_response import SELECT, TRAIN, base, calibrated

from sim.retention_wrist_response import FEATURES, STROKES, select


def load(p):
    with gzip.open(p, "rt") as f:
        return list(map(json.loads, f))


def tree(x, y, bad, weight, depth, min_leaf, risk):
    # Compare counterfactuals within release. Action zero is the fallback on uncertainty.
    valid = np.flatnonzero(np.isfinite(x).all(axis=1))

    def best(ids):
        w = weight[ids]
        gains = y[ids] - y[ids, :1]
        avg = np.average(gains, axis=0, weights=w)
        var = np.average((gains - avg) ** 2, axis=0, weights=w)
        score = avg - risk * np.sqrt(var * (w @ w) / w.sum() ** 2)
        score[bad[ids].any(axis=0)] = -1e4
        k = int(score.argmax())
        return k, float(score[k] * w.sum())

    def grow(ids, levels):
        if not len(ids):
            return {"action": 0}
        action, score = best(ids)
        node = {"action": action}
        split = None
        if levels and len(ids) >= 2 * min_leaf:
            for j in range(x.shape[1]):
                for t in np.unique(np.quantile(x[ids, j], [0.15, 0.3, 0.5, 0.7, 0.85])):
                    mask = x[ids, j] <= t
                    a, b = ids[mask], ids[~mask]
                    if min(len(a), len(b)) < min_leaf:
                        continue
                    value = best(a)[1] + best(b)[1]
                    if value > score + 1e-5:
                        score = value
                        split = j, float(t), a, b
        if split is not None:
            j, t, a, b = split
            return {
                "feature": j,
                "threshold": t,
                "left": grow(a, levels - 1),
                "right": grow(b, levels - 1),
            }
        return node

    return grow(valid, depth)


def apply_tree(tr, x):
    return np.array([select(tr, v) if np.isfinite(v).all() else 0 for v in x])


def fit(rows, domains, depth, leaf, reg, opening, physical_weight):
    n = len(rows)
    missing = [np.nan] * len(FEATURES)
    first = np.array([r["first"] or missing for r in rows])
    second = np.array([[v or missing for v in r["second"]] for r in rows])
    count = len(STROKES)
    times = np.array([r["seconds"] for r in rows]).reshape(n, count, count)
    low = np.array([r["low"] for r in rows], dtype=bool).reshape(times.shape)
    w = np.where(domains, physical_weight, 1.0)
    folds = np.arange(n) % 3
    trees = []
    future = np.empty((n, count))
    locks = np.zeros((n, count), bool)
    for i in range(count):
        x = second[:, i]

        def make(ids, i=i, x=x):
            return tree(x[ids], times[ids, i], low[ids, i], w[ids], depth, leaf, reg)

        trees.append(make(np.arange(n)))
        for fold in range(3):
            hold = np.flatnonzero(folds == fold)
            pred = apply_tree(make(np.flatnonzero(folds != fold)), x[hold])
            future[hold, i] = times[hold, i, pred]
            locks[hold, i] = low[hold, i, pred]
    start = (
        tree(first, future, locks, w, depth, leaf, reg) if opening else {"action": 0}
    )
    return dict(
        base(), wrist_response={"ticks": [6, 21], "first": start, "second": trees}
    )


def main(out, workers):
    rows = []
    domains = []
    for k in [*TRAIN, "side", "wrist"]:
        part = load(out / f"train-{k}.jsonl.gz")
        rows += part
        domains += [isinstance(k, str)] * len(part)
    policies = [("base", base())]
    for depth, leaf, reg, opening, weight in (
        (1, 12, 1, True, 1),
        (2, 12, 1, True, 1),
        (2, 12, 1, False, 1),
        (2, 8, 0.4, True, 3),
        (2, 10, 1.5, True, 4),
        (1, 12, 1, False, 4),
    ):
        cfg = fit(rows, np.array(domains), depth, leaf, reg, opening, weight)
        if cfg not in [p for _, p in policies]:
            policies.append((str(len(policies)), cfg))
    save(out / "policies.json", dict(policies))
    cells = []
    for seed in SELECT:
        rr = generic(hard(seed, 72, 12), policies, workers)
        write_rows(out / f"select-{seed}.jsonl.gz", rr)
        cells.append([(r["policy"], r) for r in rr])
    cs, meta, init = calibrated(731279, [1, 3, 4], method="wrist-late")
    save(out / "select-record-inputs.json", {"cases": spec(cs), "meta": meta})
    rr = paired(cs, policies, 12, workers, initialize=init)
    write_rows(out / "select-record.jsonl.gz", rr)
    for engine in ("cpu", "gpu"):
        cells.append([(r["cpu"]["policy"], r[engine]) for r in rr])
    scores = {}
    for label, _ in policies:
        means = []
        latches = 0
        for cell in cells:
            b = [r for k, r in cell if k == "base"]
            a = [r for k, r in cell if k == label]
            means.append(
                float(
                    np.mean(
                        [v["time_s"] - u["time_s"] for u, v in zip(b, a, strict=True)]
                    )
                )
            )
            latches += sum(r.get("latched_low", False) for r in a)
        scores[label] = {
            "delta_seconds": means,
            "latches": latches,
            "score": float(np.mean(means) + 0.65 * min(means)),
        }
    key = max(
        (k for k in scores if scores[k]["latches"] <= scores["base"]["latches"]),
        key=lambda k: scores[k]["score"],
    )
    save(out / "selection.json", {"selected": key, "scores": scores})
    save(out / "policy.json", dict(policies)[key])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=20)
    a = p.parse_args()
    main(a.out, a.workers)
