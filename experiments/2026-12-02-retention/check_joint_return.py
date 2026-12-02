"""Cross-check one camera/encoder policy that covers both settled pushes and moving wrist returns."""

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
from train_printed_feedback import spec
from train_projected_roll import generic

from sim import eval_retention as ev


def broad_development(out, combined, workers):
    cases = ev.cases("dev6", 72, 60, True)
    other = [c for c in cases if not (c["moving"] and c["group"] == "combined")]
    write_rows(
        out / "joint-other.jsonl.gz", generic(other, [("joint", combined)], workers)
    )


def main(out, workers):
    base = json.loads(EDGE.read_bytes())
    first = json.loads((PRIOR / "brake.json").read_bytes())
    gated = json.loads((out / "gated-selection.json").read_bytes())["config"]
    combined = dict(gated, settled_first_stroke=first["lateral_stroke"])
    save(out / "joint-policy.json", combined)
    rng = np.random.default_rng(998591)
    fit = json.loads((PRIOR / "observed-grade-fit.json").read_bytes())
    old = json.loads((PRIOR / "optical-inputs.json").read_bytes())
    records = json.loads((PRIOR / "observed-grade-records.json").read_bytes())
    held = json.loads((out / "held.json").read_bytes())["models"]
    remaining = [k for k in fit["accepted"] if k not in held + old["models"]]
    ids = rng.choice(remaining, 2, replace=False).tolist()
    cases = []
    for row in old["cases"]:
        if row["model"] != old["models"][0]:
            continue
        c = row["anchor"].copy()
        c.update(
            camera_seed=int(rng.integers(2**29)),
            velocity=(np.array(c["velocity"]) * rng.uniform(0.92, 1.08)).tolist(),
        )
        s = float(rng.random())
        d = int(rng.integers(3))
        for k in ids:
            p = fit["models"][k].copy()
            p[4:6] = (
                np.array(p[4:6])
                + records[c["name"]].get("observed_grade_delta", [0, 0])
            ).tolist()
            cases.append((c, p, k, s, d))
    cases += draws(out, ids, [EARLY, STEP], 998611, [0, 1, 2, 3, 4, 5, 0, 3])
    save(
        out / "joint-inputs.json", {"models": ids, "cases": spec(cases), "seed": 998591}
    )
    pol = [("base", base), ("first", first), ("gated", gated), ("joint", combined)]
    rs = paired(cases, pol, 300, workers)
    for row, (c, _, _, _, _) in zip(rs, [c for c in cases for _ in pol], strict=True):
        row["phase"] = "return" if "moving_roll" in c else "settled"
    write_rows(out / "joint-long.jsonl.gz", rs)
    for n, kwargs in (("dev6", {}), ("fresh", {"release_seed": 395129})):
        hard = [
            c
            for c in ev.cases("dev6", 72, 60, True, **kwargs)
            if c["moving"] and c["group"] == "combined"
        ]
        write_rows(
            out / f"joint-{n}.jsonl.gz", generic(hard, [("joint", combined)], workers)
        )

    broad_development(out, combined, workers)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=14)
    a = p.parse_args()
    main(a.out, a.workers)
