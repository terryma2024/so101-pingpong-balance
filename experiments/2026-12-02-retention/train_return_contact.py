"""Train a wrist policy across alternative measured-spin contact settings and cross-check the frozen fit."""

import argparse
import json
from pathlib import Path

import numpy as np
import recorded_takeover
from moving_anchors import EARLY, STEP
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_empty_level import EDGE
from train_moving_return import draws
from train_projected_roll import generic

from sim import eval_retention as ev


def low_torsion():
    recorded_takeover.init_worker()
    e = recorded_takeover.ENV
    e.m.geom_friction[e.ids, 1] = 0.00005


def tag(cases, coefficients):
    return [
        (c, [sliding, *p[1:]], f"{k}@{sliding}", s, d)
        for c, p, k, s, d in cases
        for sliding in coefficients
    ]


def main(out, workers):
    transfer = json.loads((out / "spin-transfer.json").read_bytes())
    if transfer.get("status") != "screened":
        save(out / "spin-policy.json", {"status": "unidentified"})
        return
    base = json.loads(EDGE.read_bytes())
    gated = json.loads((out / "gated-selection.json").read_bytes())["config"]
    ids = json.loads((out / "held.json").read_bytes())["models"]
    eligible = transfer["failed"]
    eligible = {
        k: v
        for k, v in eligible.items()
        if k.split("/")[0] in ("prior", "torsion", "both")
    }
    # Test the low-friction alternative as sensitivity even if it misses archival checks.
    # Each model/record/engine is weighted equally for both alternatives in training.
    pop = {"base": base, "gated": gated}
    rng = np.random.default_rng(879611)
    for j in range(20):
        config = dict(gated)
        radius = int(rng.choice([4, 8, 12, 16]))
        config["lateral_decision"] = {
            "tick": 0,
            "feature": 0,
            "threshold": int(rng.choice([6, 10, 14, 22, 32])),
            "above": False,
        }
        config["lateral_stroke"] = [
            radius,
            int(rng.choice([8, 15, 24])),
            0.65,
            int(rng.choice([6, 14, 24])),
            int(rng.choice([-16, 0, 10])),
            int(rng.choice([2314, 2320, 2344])),
            int(rng.choice([5, 10, 16])),
            int(rng.choice([-18, 0, 15])),
            int(rng.choice([2320, 2340, 2354])),
        ]
        config["lateral_roll_lead"] = int(rng.choice([0, 3, 6]))
        pop[str(j)] = config
    train = draws(out, ids[:2], [EARLY, STEP], 764301, [0, 2, 4])
    train = tag(train, [0.08, 0.005])
    results = paired(train, list(pop.items()), 14, workers, initialize=low_torsion)
    write_rows(out / "spin-policy-train.jsonl.gz", results)

    def cells(k):
        return np.array(
            [
                np.mean(
                    [
                        r[b]["time_s"]
                        for r in results
                        if r["cpu"]["policy"] == k
                        and r["cpu"]["model"] == m
                        and r["cpu"]["name"] == n
                    ]
                )
                for m in dict.fromkeys(c[2] for c in train)
                for n in (EARLY, STEP)
                for b in ("cpu", "gpu")
            ]
        )

    scores = {k: (cells(k) - cells("base")).tolist() for k in pop}
    best = max(pop, key=lambda k: (round(min(scores[k]), 2), np.mean(scores[k])))
    # The third prior surface plus timing-qualified interpolations are reserved for this controller fit.
    blend = json.loads((out / "blended-core.json").read_bytes())
    check = draws(out, ids[2:], [EARLY, STEP], 718759, [0, 1, 2, 3, 4, 5, 0, 3])
    extra = []
    for c, _, _, s, d in check:
        for k in blend["accepted"][:2]:
            p = blend["models"][k].copy()
            p[4:6] = (np.array(p[4:6]) + c["grade_delta"]).tolist()
            extra.append((c, p, k, s, d))
    # Validate under each material's own sliding coefficient. The tagged runs share
    # exactly the same ball state, delays, motor state and observations.
    check = tag(check + extra, [0.08, 0.005])
    save(
        out / "spin-policy.json",
        {
            "seed": 879611,
            "selected": best,
            "config": pop[best],
            "scores": scores,
            "train_models": ids[:2],
            "test_models": [*ids[2:], *blend["accepted"][:2]],
            "archive_failures": eligible,
        },
    )
    rs = paired(
        check,
        [("base", base), ("gated", gated), ("selected", pop[best])],
        300,
        workers,
        initialize=low_torsion,
    )
    write_rows(out / "spin-policy-long.jsonl.gz", rs)
    for name, opts in (("dev6", {}), ("fresh", {"release_seed": 395129})):
        hard = [
            c
            for c in ev.cases("dev6", 72, 60, True, **opts)
            if c["moving"] and c["group"] == "combined"
        ]
        write_rows(
            out / f"spin-policy-{name}.jsonl.gz",
            generic(hard, [("selected", pop[best])], workers),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    main(a.out, a.workers)
