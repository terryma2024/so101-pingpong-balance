"""Check the frozen joint-backend policy through 300 s on the same paired long-release draws."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from fit_rolling_paths import LIFTED, PREVIOUS
from recorded_takeover import init_worker, replay
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_rolling_feedback import variant

from sim import eval_retention as ev


def load_stroke(task):
    args, pars = task
    return replay(args, condition_deadband=True, pitch_parameters=pars)


def main(out, workers):
    s = json.loads((out / "loaded-stroke.json").read_bytes())
    primary = s["primary"]
    base = json.loads((out / f"guarded-{primary}.json").read_bytes())
    path = out / "cross-backend-policy.json"
    cfg = json.loads(path.read_bytes())
    selection = json.loads((out / f"selection-{primary}.json").read_bytes())
    with gzip.open(out / "refined/sweep.json.gz") as f:
        records = json.load(f)["candidates"]
    phys = {
        r["id"]: r["physics"]
        for r in records
        if r["id"] in selection["reserved_physics"]
    }
    (anchor,) = [
        c
        for c in json.loads((PREVIOUS / "takeover-states.json").read_bytes())
        if c["name"] == LIFTED
    ]
    rng = np.random.default_rng(408173)
    cases = []
    for _ in range(12):
        a = variant(anchor, rng)
        for m in selection["reserved_physics"]:
            cases.append((a, phys[m], m, rng.uniform(), int(rng.integers(3))))
    # Run the CPU-only cohorts before CUDA initializes.
    stroke = []
    for par in s["accepted_fits"]:
        ng, sn, rate, lag, transfer = par["parameters"]
        for m, p in phys.items():
            for spin in (0.0, 1.0):
                stroke.append(
                    (
                        (anchor, p, m, spin, lag, "selected", cfg),
                        [2.0, ng + 4 * transfer, 0.0, sn + 4 * transfer, rate],
                    )
                )
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        rows = list(pool.map(load_stroke, stroke, chunksize=2))
    for j, row in enumerate(rows):
        row["pitch_fit"] = s["accepted_fits"][j // (2 * len(phys))]["id"]
    write_rows(out / "cross-backend-stroke.jsonl.gz", rows)
    with ProcessPoolExecutor(
        workers, initializer=ev.init_worker, initargs=([("selected", path)], True)
    ) as pool:
        dev = list(
            pool.map(
                ev.run_one,
                ((c, "selected") for c in ev.cases("dev6", 72, 60, True)),
                chunksize=2,
            )
        )
    write_rows(out / "cross-backend-dev.jsonl.gz", dev)
    rows = paired(
        cases,
        [("parent", dict(base, enabled=False)), ("prior", base), ("selected", cfg)],
        300.0,
        workers,
    )
    for j, z in enumerate(rows):
        z["draw"] = j // (3 * len(phys))
    save(out / "cross-backend-long.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    main(args.out, args.workers)
