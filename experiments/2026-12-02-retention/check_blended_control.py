"""Evaluate the frozen moving policy on qualified blended cores and on historical hand pushes."""

import argparse
import json
from pathlib import Path

import numpy as np
from moving_anchors import EARLY, PRIOR, STEP
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_empty_level import EDGE
from train_moving_return import draws


def main(out, workers):
    blend = json.loads((out / "blended-core.json").read_bytes())
    before = json.loads((PRIOR / "observed-grade-fit.json").read_bytes())
    records = json.loads((PRIOR / "observed-grade-records.json").read_bytes())
    gate = json.loads((out / "gated-selection.json").read_bytes())["config"]
    base = json.loads(EDGE.read_bytes())
    first = json.loads((PRIOR / "brake.json").read_bytes())
    old = json.loads((PRIOR / "optical-inputs.json").read_bytes())
    cases = []
    for row in old["cases"]:
        c, k = row["anchor"], row["model"]
        p = before["models"][k].copy()
        p[4:6] = (
            np.array(p[4:6]) + records[c["name"]].get("observed_grade_delta", [0, 0])
        ).tolist()
        cases.append((c, p, k, row["spin"], row["delay"]))
    for c, _, _, spin, delay in draws(
        out, [old["models"][0]], [EARLY, STEP], 977487, [0, 1, 2, 3, 4, 5, 0, 3]
    ):
        for k in blend["accepted"][:2]:
            p = blend["models"][k].copy()
            p[4:6] = (np.array(p[4:6]) + c["grade_delta"]).tolist()
            cases.append((c, p, k, spin, delay))
    save(
        out / "blend-control-inputs.json",
        {
            "seed": 977487,
            "models": blend["accepted"][:2],
            "old_models": old["models"],
            "old_cases": "../outline-control6/optical-inputs.json",
        },
    )
    result = paired(
        cases, [("base", base), ("first", first), ("gated", gate)], 300, workers
    )
    write_rows(out / "blend-control.jsonl.gz", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=14)
    a = p.parse_args()
    main(a.out, a.workers)
