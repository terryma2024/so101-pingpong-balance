"""Extend each independent generic release with a changed 60 s hold result to five simulated minutes."""

import argparse
import gzip
import json
from pathlib import Path

from fit_rest_return import MOVING
from settled_roll_study import write_rows
from train_projected_roll import generic
from train_return_axis import hard, read


def changed(path):
    with gzip.open(path, "rt") as f:
        rows = list(map(json.loads, f))
    out = set()
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if a["id"] != b["id"] or (a["policy"], b["policy"]) != ("joint", "approach"):
            raise ValueError("Unpaired 60 s release")
        if a["censored"] != b["censored"]:
            out.add(a["id"])
    return out


def main(out, workers):
    pol = [
        ("joint", read(MOVING / "joint-policy.json")),
        ("late", read(out / "guard-policy.json")),
        ("early", read(out / "early/guard-policy.json")),
    ]
    all_rows = []
    for seed in (593387, 925183, 364711):
        name = f"generic-check-{seed}.jsonl.gz"
        ids = changed(out / name) | changed(out / "early" / name)
        cases = [c for c in hard(seed, 72, 300) if c["id"] in ids]
        if len(cases) != len(ids):
            raise ValueError("Unexpected release ids at the longer horizon")
        if cases:
            all_rows.extend(dict(r, seed=seed) for r in generic(cases, pol, workers))
    write_rows(out / "changed-300.jsonl.gz", all_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    main(a.out, a.workers)
