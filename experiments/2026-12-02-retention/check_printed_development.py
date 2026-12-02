"""Evaluate the frozen policy on the rest of dev6 and a separate hard-release seed."""

import argparse
import json
from pathlib import Path

from settled_roll_study import write_rows
from train_empty_level import EDGE
from train_projected_roll import generic

from sim import eval_retention as ev


def main(out, workers):
    base = json.loads(EDGE.read_bytes())
    cfg = json.loads((out / "joint-policy.json").read_bytes())
    rest = [
        c
        for c in ev.cases("dev6", 72, 60, True)
        if not (c["moving"] and c["group"] == "combined")
    ]
    write_rows(out / "joint-dev.jsonl.gz", generic(rest, [("joint", cfg)], workers))
    held = [
        c
        for c in ev.cases("dev6", 72, 60, True, release_seed=290387)
        if c["moving"] and c["group"] == "combined"
    ]
    write_rows(
        out / "independent-gate.jsonl.gz",
        generic(held, [("base", base), ("joint", cfg)], workers),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=15)
    a = p.parse_args()
    main(a.out, a.workers)
