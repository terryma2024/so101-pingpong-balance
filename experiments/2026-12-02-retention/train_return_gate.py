"""Fit a first-visible-position gate on both moving returns and test on other physics and phases."""

import argparse
import json
from pathlib import Path

import numpy as np
from moving_anchors import EARLY, STEP
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_empty_level import EDGE
from train_moving_return import draws
from train_printed_feedback import spec
from train_projected_roll import generic

from sim import eval_retention as ev


def main(out, workers):
    training = json.loads((out / "training.json").read_bytes())
    ids = training["models"]
    ids_test = json.loads((out / "held.json").read_bytes())["models"]
    base = json.loads(EDGE.read_bytes())
    pop = {"base": base}
    for r in training["runs"]:
        if r["label"] == "base":
            continue
        for value in (4, 8, 12, 16):
            label = f"{r['seed']}/{value}"
            pop[label] = dict(
                r["config"],
                lateral_decision={
                    "tick": 0,
                    "feature": 0,
                    "threshold": value,
                    "above": False,
                },
            )
    tr = draws(out, ids, [EARLY, STEP], 350411, [0, 2, 4, 0, 2, 4])
    rows = paired(tr, list(pop.items()), 20, workers)
    write_rows(out / "gated-train.jsonl.gz", rows)

    def cells(label):
        return np.array(
            [
                np.mean(
                    [
                        r[b]["time_s"]
                        for r in rows
                        if r["cpu"]["policy"] == label
                        and r["cpu"]["name"] == n
                        and r["cpu"]["model"] == m
                    ]
                )
                for n in (EARLY, STEP)
                for m in ids
                for b in ("cpu", "gpu")
            ]
        )

    scores = {k: (cells(k) - cells("base")).tolist() for k in pop}
    best = max(scores, key=lambda k: (round(min(scores[k]), 3), np.mean(scores[k])))
    save(
        out / "gated-selection.json",
        {
            "scores": scores,
            "selected": best,
            "config": pop[best],
            "models": ids,
            "test_models": ids_test,
        },
    )
    checks = draws(out, ids_test, [EARLY, STEP], 618149, [0, 1, 2, 3, 4, 5, 0, 3])
    save(out / "gated-inputs.json", {"cases": spec(checks), "models": ids_test})
    rows = paired(checks, [("base", base), ("gated", pop[best])], 300, workers)
    write_rows(out / "gated-long.jsonl.gz", rows)
    for label, kwargs in (("dev6", {}), ("fresh", {"release_seed": 395129})):
        hard = [
            c
            for c in ev.cases("dev6", 72, 60, True, **kwargs)
            if c["moving"] and c["group"] == "combined"
        ]
        write_rows(
            out / f"gated-{label}.jsonl.gz",
            generic(hard, [("gated", pop[best])], workers),
        )
    print(best, scores[best], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    main(args.out, args.workers)
