"""Replay the camera switch on both independent motion prefixes with the locally fitted roll motor."""

import argparse
import json
from pathlib import Path

from settled_roll_study import write_rows
from train_cross_backend_roll import paired
from train_empty_level import EDGE


def main(out, workers):
    info = json.loads((out / "nine-motor-inputs.json").read_bytes())
    model = info["model"]
    physics = json.loads((out / "three-fit.json").read_bytes())["models"][model]
    frozen = json.loads((out / "decision.json").read_bytes())
    policy = (
        dict(frozen, report_lateral=True) if frozen.get("lateral_stroke") else frozen
    )
    base = json.loads(EDGE.read_bytes())
    draws = [
        (r["anchor"], physics, model, r["spin"], r["delay"]) for r in info["cases"]
    ]
    results = paired(draws, [("base", base), ("decision", policy)], 300, workers)
    write_rows(out / "decision-transfer.jsonl.gz", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=14)
    a = p.parse_args()
    main(a.out, a.workers)
