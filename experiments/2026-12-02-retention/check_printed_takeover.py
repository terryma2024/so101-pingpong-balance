"""Stress the frozen wrists on the qualified surface closest to the actual wrist-driven fall."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from check_spin_physics import cpu, gpu
from fit_interior_tilt import LIFTED, init, records
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_empty_level import EDGE
from train_printed_feedback import releases, spec


def main(out, workers):
    fitted = json.loads((out / "refinement.json").read_bytes())
    data = json.loads((out / "launch.json").read_bytes())
    with gzip.open(out / "refine-paths.jsonl.gz") as f:
        rows = [
            r
            for r in map(json.loads, f)
            if r["id"] in fitted["accepted"] and r["record"] == LIFTED
        ]
    best = min(rows, key=lambda r: max(r["cpu"]["rmse"], r["gpu"]["rmse"]))["id"]
    base = json.loads(EDGE.read_bytes())
    cfg = json.loads((out / "joint-policy.json").read_bytes())
    policies = [("ordinary", dict(base, enabled=False)), ("base", base), ("joint", cfg)]
    model = fitted["models"][best]
    draws = releases(data, {best: model}, 710569, 12)
    save(out / "closest-holdout.json", {"model": best, "cases": spec(draws)})
    job = (records()[LIFTED], model, data["omega"]["print"])
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        a = next(iter(pool.map(cpu, [job])))
    init()
    b = gpu([job])[0]
    write_rows(out / "closest-spin.jsonl.gz", [{"model": best, "cpu": a, "gpu": b}])
    result = paired(draws, policies, 300, workers)
    write_rows(out / "closest-long.jsonl.gz", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    main(a.out, a.workers)
