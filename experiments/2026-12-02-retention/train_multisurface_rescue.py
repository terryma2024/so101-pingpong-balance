"""Fit pitch trigger and lateral braking across measured early and later rolling states."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from check_grade_takeover import make_anchor
from fit_interior_tilt import LIFTED, RIGHT, SIDE, records
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_empty_level import EDGE
from train_projected_roll import anchor, generic, inputs
from train_rolling_feedback import variant

from sim import eval_retention as ev


def controls():
    base = json.loads(EDGE.read_bytes())
    rng = np.random.default_rng(279831)
    policies = [("base", base)]
    for j in range(36):
        cfg = dict(base)
        p = base["parameters"].copy()
        if j >= 12:
            p[1] = np.clip(p[1] + rng.normal(0, 0.17), 0, 0.8)
            p[2] = np.clip(p[2] + rng.normal(0, 0.14), 0, 0.8)
            p[10] += rng.uniform(-4, 4)
            p[11] += rng.uniform(-3, 3)
        gate = base["pulse_gate"].copy()
        gate[3] = rng.uniform(-10, 8)
        if j >= 24:
            gate[0] += rng.uniform(-6, 4)
            gate[1] = rng.uniform(0.24, 0.44)
        cfg.update(
            parameters=p,
            pulse_gate=gate,
            roll_during_pulse=[
                int(rng.choice([-15, -12, -8, -4, 0, 4, 8, 12])),
                int(rng.choice([3, 5, 7, 9, 12])),
            ],
        )
        policies.append((str(j), cfg))
    return policies


def main(out, workers):
    ids, models = inputs(out)
    rec = records()
    train = ids[:2]
    if len(ids) < 3:
        raise ValueError("need one jointly qualified model outside training")
    ref = anchor()
    rng = np.random.default_rng(561139)
    pol = controls()
    draws = []
    for tag in ("early", LIFTED, RIGHT):
        for spin, delay in ((0.0, 0), (1.0, 2)):
            c = (
                variant(ref, rng)
                if tag == "early"
                else make_anchor(tag, rec[tag], 0.25, 3)
            )
            draws.extend((c, models[m], m, spin, delay) for m in train)
    hard = [
        c
        for c in ev.cases("dev6", 30, 8, True, release_seed=381795)
        if c["group"] == "combined" and c["moving"]
    ]
    hr = generic(hard, pol, workers)
    write_rows(out / "rescue-hard-training.jsonl.gz", hr)
    rows = paired(draws, pol, 8, workers)
    for j, r in enumerate(rows):
        r["start"] = ["early", LIFTED, RIGHT][j // (len(pol) * 2 * len(train))]
    write_rows(out / "rescue-training.jsonl.gz", rows)
    scores = {}
    for label, _ in pol:
        h = [r for r in hr if r["policy"] == label]
        sub = [r for r in rows if r["cpu"]["policy"] == label]
        cells = [
            float(np.mean([r[b]["time_s"] for r in sub if r["cpu"]["model"] == m]))
            for b, m in itertools.product(("cpu", "gpu"), train)
        ]
        scores[label] = {
            "hard": float(np.mean([r["time_s"] for r in h])),
            "min_cell": min(cells),
            "mean": float(np.mean(cells)),
            "latches": sum(r["latched_low"] for r in h)
            + sum(r[b]["latched_low"] for r in sub for b in ("cpu", "gpu")),
        }
    eligible = [
        key
        for key, x in scores.items()
        if x["latches"] == 0 and x["hard"] >= scores["base"]["hard"] - 0.10
    ]
    best = max(eligible, key=lambda k: (scores[k]["min_cell"], scores[k]["mean"]))
    save(out / "rescue.json", dict(pol)[best])
    save(
        out / "rescue-fit.json",
        {
            "train_models": train,
            "reserved": ids[2:],
            "selected": best,
            "population": dict(pol),
            "scores": scores,
            "draws": [
                {"anchor": c, "model": m, "spin": s, "delay": d}
                for c, _, m, s, d in draws
            ],
        },
    )
    print(best, scores[best], scores["base"], flush=True)


def check(out, workers):
    ids, models = inputs(out)
    rec = records()
    cfg = json.loads((out / "rescue.json").read_bytes())
    base = json.loads(EDGE.read_bytes())
    pol = [("hold-register", None), ("base", base), ("rescue", cfg)]
    # Distinct camera seed, withheld geometry, later windows, and an unseen side release.
    rng = np.random.default_rng(788053)
    draws = []
    meta = []
    for tag, window, spin, d, m in itertools.product(
        ("early", LIFTED, RIGHT, SIDE), (3, 4), (0, 1), (0, 2), ids[2:]
    ):
        c = (
            variant(anchor(), rng)
            if tag == "early"
            else make_anchor(tag, rec[tag], 0.45, window)
        )
        c = dict(c, camera_seed=int(rng.integers(2**28)))
        draws.append((c, models[m], m, spin, d))
        meta.append(
            {"start": tag, "camera_seed": c["camera_seed"], "window": c["window"]}
        )
    rows = paired(draws, pol, 60, workers)
    write_rows(
        out / "rescue-held.jsonl.gz",
        [dict(r, **meta[j // len(pol)]) for j, r in enumerate(rows)],
    )
    hard = [
        c
        for c in ev.cases("dev6", 72, 60, True)
        if c["group"] == "combined" and c["moving"]
    ]
    write_rows(out / "rescue-gate.jsonl.gz", generic(hard, pol[1:], workers))
    # Repeat the prior 300 s causal draws exactly, now with the frozen rescue parameters.
    rng = np.random.default_rng(457237)
    draws = []
    for _ in range(12):
        c = variant(anchor(), rng)
        s, d = rng.uniform(), int(rng.integers(3))
        draws.extend((c, models[m], m, s, d) for m in ids[1:])
    rows = paired(draws, [("rescue", cfg)], 300, workers)
    for j, r in enumerate(rows):
        r.update(draw=j // len(ids[1:]), camera_seed=draws[j][0]["camera_seed"])
    write_rows(out / "rescue-long.jsonl.gz", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    (check if a.check else main)(a.out, a.workers)
