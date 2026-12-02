"""Compare frozen wrist policies on cores selected solely by passive replay."""

import argparse
import json
from pathlib import Path

import numpy as np
from moving_anchors import EARLY, STEP
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_empty_level import EDGE
from train_moving_return import draws


def main(out, workers):
    fit = json.loads((out / "core-fit.json").read_bytes())
    rank = fit["ranking"]
    candidates = min(rank, key=rank.get)
    best_old = min((k for k in rank if k.startswith("opt-")), key=rank.get)
    check = list(
        dict.fromkeys(
            [
                k
                for k in (
                    best_old,
                    candidates,
                    *sorted(fit["accepted"], key=rank.get)[:1],
                )
                if k in fit["models"]
            ]
        )
    )
    # Draws sample the physical initialization from the original record; replace the
    # coefficients with the identified common surface plus this record's attitude.
    sources = draws(out, [best_old], [EARLY, STEP], 815401, [0, 1, 2, 3, 4, 5, 0, 3])
    tasks = []
    for c, _, _, spin, delay in sources:
        for k in check:
            p = fit["models"][k].copy()
            p[4:6] = (np.array(p[4:6]) + c["grade_delta"]).tolist()
            tasks.append((c, p, k, spin, delay))
    base = json.loads(EDGE.read_bytes())
    gated = json.loads((out / "gated-selection.json").read_bytes())["config"]
    save(
        out / "core-control-inputs.json",
        {
            "seed": 815401,
            "models": check,
            "accepted": fit["accepted"],
            "stages": [0, 1, 2, 3, 4, 5, 0, 3],
        },
    )
    rows = paired(
        tasks, [("fixed", None), ("base", base), ("gated", gated)], 300, workers
    )
    write_rows(out / "core-control.jsonl.gz", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    main(a.out, a.workers)
