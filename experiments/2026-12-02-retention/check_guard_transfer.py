"""Compare both frozen approach timings with the archived joint rule across the other dev6 cells."""

import argparse
import gzip
import json
from pathlib import Path

from fit_rest_return import MOVING
from settled_roll_study import write_rows
from train_projected_roll import generic
from train_return_axis import read

from sim import eval_retention as ev


def main(out, workers):
    other = [
        c
        for c in ev.cases("dev6", 72, 60, True)
        if not (c["group"] == "combined" and c["moving"])
    ]
    with gzip.open(MOVING / "joint-other.jsonl.gz", "rt") as f:
        archived = {r["id"]: r for r in map(json.loads, f)}
    if {c["id"] for c in other} != set(archived):
        raise ValueError("Archived development cases differ")
    current = generic(
        other[::72], [("joint", read(MOVING / "joint-policy.json"))], workers
    )
    for r in current:
        a = archived[r["id"]]
        if r["censored"] != a["censored"] or abs(r["time_s"] - a["time_s"]) > 1 / 480:
            raise ValueError("Original development baseline differs")
    policies = [
        (label, read(d / "guard-policy.json"))
        for label, d in (("late", out), ("early", out / "early"))
    ]
    write_rows(out / "guard-other.jsonl.gz", generic(other, policies, workers))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    main(a.out, a.workers)
