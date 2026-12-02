"""Reproduce the previously reported 24 long-release draws with both frozen controllers."""

import argparse
import json
from pathlib import Path

import numpy as np
from settled_roll_study import write_rows
from train_cross_backend_roll import paired
from train_empty_level import EDGE, PRIOR, measured_models
from train_projected_roll import anchor
from train_rolling_feedback import variant


def main(out, workers):
    previous = json.loads((PRIOR / "cross-backend-long.json").read_bytes())
    models = measured_models()
    ids = list(dict.fromkeys(r["cpu"]["model"] for r in previous))
    data = []
    rng = np.random.default_rng(408173)
    for _ in range(12):
        a = variant(anchor(), rng)
        for m in ids:
            data.append((a, models[m], m, rng.uniform(), int(rng.integers(3))))
    actors = [
        ("base", json.loads(EDGE.read_bytes())),
        ("rescue", json.loads((out / "rescue.json").read_bytes())),
    ]
    rows = paired(data, actors, 300, workers)
    ref = [r for r in previous if r["cpu"]["policy"] == "selected"]
    for j, (r, orig) in enumerate(zip(rows[::2], ref, strict=True)):
        for k in ("model", "spin", "delay"):
            assert r["cpu"][k] == orig["cpu"][k], (j, k)
        np.testing.assert_allclose(
            r["cpu"]["time_s"], orig["cpu"]["time_s"], atol=1e-8, rtol=0
        )
    for j, r in enumerate(rows):
        r["draw"] = j // (2 * len(ids))
    write_rows(out / "previous-draws.jsonl.gz", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    main(a.out, a.workers)
