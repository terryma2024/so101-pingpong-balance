"""Audit the frozen ordinary-axis hold on other release groups and stationary-wrist recordings."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from fit_rest_return import MOVING, PRIOR
from settled_roll_study import write_rows
from train_cross_backend_roll import paired
from train_projected_roll import generic
from train_return_axis import hard

from sim import eval_retention as ev


def main(out, workers):
    base = json.loads((MOVING / "joint-policy.json").read_bytes())
    cfg = json.loads((out / "axis-policy.json").read_bytes())
    policies = [("joint", base), ("axis", cfg)]
    for seed in (825631, 317249):
        write_rows(
            out / f"axis-extra-{seed}.jsonl.gz",
            generic(hard(seed, 72, 60), policies, workers),
        )
    other = [
        c
        for c in ev.cases("dev6", 72, 60, True)
        if not (c["group"] == "combined" and c["moving"])
    ]
    with gzip.open(MOVING / "joint-other.jsonl.gz", "rt") as stream:
        frozen = list(map(json.loads, stream))
    original = {r["id"]: r for r in frozen}
    if {c["id"] for c in other} != set(original):
        raise ValueError("incompatible development cases")
    check = generic(other[::72], [policies[0]], workers)
    for r in check:
        ref = original[r["id"]]
        if (
            r["censored"] != ref["censored"]
            or abs(r["time_s"] - ref["time_s"]) > 1 / 480
        ):
            raise ValueError("archived baseline mismatch")
    result = generic(other, [policies[1]], workers)
    write_rows(out / "axis-other.jsonl.gz", result)
    manifest = json.loads((MOVING / "joint-inputs.json").read_bytes())["cases"]
    physics = json.loads((PRIOR / "observed-grade-fit.json").read_bytes())["models"]
    records = json.loads((PRIOR / "observed-grade-records.json").read_bytes())
    jobs = []
    for row in manifest:
        c = row["anchor"]
        if "moving_roll" in c:
            continue
        model = row["model"]
        p = physics[model].copy()
        p[4:6] = (
            np.array(p[4:6]) + records[c["name"]].get("observed_grade_delta", [0, 0])
        ).tolist()
        jobs.append((c, p, model, row["spin"], row["delay"]))
    write_rows(out / "axis-stationary.jsonl.gz", paired(jobs, policies, 60, workers))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    main(a.out, a.workers)
