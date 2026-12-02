"""Compare frozen wrist controllers on localized contact patches surviving the nine-record replay."""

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
from train_return_contact import low_torsion


def main(out, workers):
    transfer = json.loads((out / "spin-transfer.json").read_bytes())
    if transfer.get("status") != "screened":
        save(out / "local-control-inputs.json", {"status": "unidentified"})
        return
    failures = transfer["failed"]
    contact = json.loads((out / "spin-contact.json").read_bytes())
    ids = json.loads((out / "held.json").read_bytes())["models"]
    scores = {
        w: float(
            np.mean(
                [r["omega_error"] for r in contact["rows"] if r["patch_width_mm"] == w]
            )
        )
        for w in (8, 20)
    }
    eligible = {w: [k for k in ids if not failures[f"patch{w}/{k}"]] for w in scores}
    picks = [w for w in scores if eligible[w]]
    if not picks:
        save(
            out / "local-control-inputs.json", {"eligible": eligible, "scores": scores}
        )
        return
    width = min(picks, key=scores.get)
    sources = draws(
        out, eligible[width], [EARLY, STEP], 899459, [0, 1, 2, 3, 4, 5, 0, 3]
    )
    patch = [*contact["patch_center_mm"], width, 0.005 / 0.08, 1.0]
    tasks = [(dict(c, slip_patch=patch), p, k, s, d) for c, p, k, s, d in sources]
    base = json.loads(EDGE.read_bytes())
    joint = json.loads((out / "joint-policy.json").read_bytes())
    selected = json.loads((out / "spin-policy.json").read_bytes())["config"]
    save(
        out / "local-control-inputs.json",
        {
            "seed": 899459,
            "eligible": eligible,
            "scores": scores,
            "patch": patch,
            "models": eligible[width],
            "horizon_s": 60,
        },
    )
    rows = paired(
        tasks,
        [("base", base), ("joint", joint), ("spin-trained", selected)],
        60,
        workers,
        initialize=low_torsion,
    )
    write_rows(out / "local-control.jsonl.gz", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    main(a.out, a.workers)
