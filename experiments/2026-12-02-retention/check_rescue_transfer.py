"""Check frozen rescue gains against the parent on independently seeded moving releases."""

import argparse
import json
from pathlib import Path

from settled_roll_study import write_rows
from train_camera_feedback import save
from train_empty_level import EDGE
from train_projected_roll import generic

from sim import eval_retention as ev


def main(out, workers):
    actors = [
        ("base", json.loads(EDGE.read_bytes())),
        ("rescue", json.loads((out / "rescue.json").read_bytes())),
    ]
    new = [
        c
        for split in ("dev6", "dev6-mobile")
        for c in ev.cases(split, 72, 60, True, release_seed=967931)
        if c["group"] == "combined" and c["moving"]
    ]
    save(out / "rescue-new-cases.json", new)
    write_rows(out / "rescue-new-hard.jsonl.gz", generic(new, actors, workers))
    rest = [
        c
        for c in ev.cases("dev6", 72, 60, True)
        if not (c["group"] == "combined" and c["moving"])
    ]
    write_rows(out / "rescue-dev.jsonl.gz", generic(rest, [actors[1]], workers))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=20)
    a = p.parse_args()
    main(a.out, a.workers)
