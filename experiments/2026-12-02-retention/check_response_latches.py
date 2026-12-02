"""Recheck every observed low-latch regression using the frozen motion-admission rule."""

import argparse
from pathlib import Path

from fit_wrist_response import load
from settled_roll_study import write_rows
from train_projected_roll import generic
from train_return_axis import hard, read
from train_wrist_response import base


def main(out, workers):
    pol = [
        ("base", base()),
        ("full", read(out / "policy.json")),
        ("moving-entry", read(out / "moving-entry-policy.json")),
    ]
    rows = []
    for seed in (862373, 528391, 396773):
        data = load(out / f"prepared-check-{seed}.jsonl.gz")
        ids = {r["id"] for r in data if r["policy"] == "response" and r["latched_low"]}
        if ids:
            cases = [c for c in hard(seed, 72, 60) if c["id"] in ids]
            rows.extend(
                dict(r, release_seed=seed) for r in generic(cases, pol, workers)
            )
    write_rows(out / "moving-entry-latches.jsonl.gz", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    main(a.out, a.workers)
