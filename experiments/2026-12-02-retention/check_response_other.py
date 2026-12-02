"""Audit the frozen loaded controller on the nine remaining dev6 groups."""

import argparse
from pathlib import Path

from fit_wrist_response import load
from settled_roll_study import write_rows
from train_guard_approach import CROSS
from train_projected_roll import generic
from train_return_axis import read
from train_wrist_response import base

from sim import eval_retention as ev


def main(out, workers):
    cs = [
        c
        for c in ev.cases("dev6", 72, 60, True)
        if not (c["group"] == "combined" and c["moving"])
    ]
    prior = {r["id"]: r for r in load(CROSS / "axis-other.jsonl.gz")}
    if {c["id"] for c in cs} != set(prior):
        raise ValueError("release manifest differs")
    for r in generic(cs[::72], [("base", base())], workers):
        if abs(r["time_s"] - prior[r["id"]]["time_s"]) > 1 / 480:
            raise ValueError("archived held-axis baseline differs")
    write_rows(
        out / "response-other.jsonl.gz",
        generic(cs, [("response", read(out / "policy.json"))], workers),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    main(a.out, a.workers)
