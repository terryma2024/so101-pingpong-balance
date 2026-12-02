"""Check the learned wrist action on hypotheses selected on observed position alone."""

import argparse
import gzip
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from fit_rolling_paths import LIFTED, PREVIOUS, RIGHT
from recorded_takeover import init_worker
from train_camera_feedback import save
from train_rolling_feedback import SEEDS, simulate


def main(out, workers):
    with gzip.open(out / "refined/sweep.json.gz") as f:
        candidates = json.load(f)["candidates"]
    # Opposite initial spins are unknown. Keep one optimum from each of the two
    # trajectory objectives plus the best equal-weight model.
    selectors = {"right": (1, 0), "lifted": (0, 1), "both": (0.5, 0.5)}
    chosen = {
        n: min(
            candidates, key=lambda r: w[0] * r[RIGHT]["rmse"] + w[1] * r[LIFTED]["rmse"]
        )
        for n, w in selectors.items()
    }
    states = json.loads((PREVIOUS / "takeover-states.json").read_bytes())
    (anchor,) = [s for s in states if s["name"] == LIFTED]
    scores = {}
    for seed in SEEDS:
        d = json.loads((out / f"selection-{seed}.json").read_bytes())
        scores[seed] = d["scores"][d["selected"]]
    primary = min(scores, key=scores.get)
    cfg = json.loads((out / f"guarded-{primary}.json").read_bytes())
    tasks = [
        (anchor, r["physics"], r["id"], spin, lag, l, c, 60.0)
        for r in {r["id"]: r for r in chosen.values()}.values()
        for spin, lag in itertools.product((0.0, 1.0), (0, 1, 2))
        for l, c in (("hold-register", None), ("parent", None), (str(primary), cfg))
    ]
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        results = list(pool.map(simulate, tasks))
    save(
        out / "trajectory-sensitivity.json",
        {"selected": {n: r["id"] for n, r in chosen.items()}, "results": results},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    main(args.out, args.workers)
