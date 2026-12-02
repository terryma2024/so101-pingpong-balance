"""Measure how much wrist motion the pitch-hold decision produces before the first stop on failed releases."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from fit_rest_return import MOVING
from settled_roll_study import write_rows
from train_projected_roll import init_generic
from train_return_axis import hard, read

from sim import eval_retention as ev


def run(c):
    traces = {}
    summary = {}
    for k in ("joint", "early"):
        trace = []
        summary[k] = ev.run_one((c, k), trace)
        traces[k] = np.array(trace)
    x, y = traces.values()
    t = min(
        len(x) / 30,
        len(y) / 30,
        *[r["stop_s"] for r in summary.values() if r["stop_s"] is not None],
    )
    n = min(len(x), len(y), int(np.floor(t * 30 + 1e-6)))
    if n <= 0:
        raise ValueError("Stop before any sampled wrist motion")
    delta = np.abs(x[:n] - y[:n])
    return {
        "id": c["id"],
        "common_s": n / 30,
        "max_encoder_delta": np.max(delta[:, 5:7], axis=0).tolist(),
        "max_goal_delta": np.max(delta[:, 7:9], axis=0).tolist(),
        "max_xy_delta_mm": float(np.linalg.norm(delta[:, 1:3], axis=1).max()),
        "outcomes": summary,
    }


def main(out, workers):
    pol = [
        ("joint", read(MOVING / "joint-policy.json")),
        ("early", read(out / "early/guard-policy.json")),
    ]
    tasks = []
    labels = []
    for seed in (None, 593387, 925183, 364711):
        suffix = "dev" if seed is None else str(seed)
        with gzip.open(out / "early" / f"generic-check-{suffix}.jsonl.gz", "rt") as f:
            rows = list(map(json.loads, f))
        ids = {
            a["id"]
            for a, b in zip(rows[::2], rows[1::2], strict=True)
            if (not a["censored"] if seed is None else a["censored"] != b["censored"])
        }
        cs = [c for c in hard(seed, 72, 8) if c["id"] in ids]
        tasks.extend(cs)
        labels.extend([suffix] * len(cs))
    with ProcessPoolExecutor(
        workers, initializer=init_generic, initargs=(pol,)
    ) as pool:
        result = [
            dict(seed=k, **r) for k, r in zip(labels, pool.map(run, tasks), strict=True)
        ]
    write_rows(out / "wrist-motion.jsonl.gz", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    main(a.out, a.workers)
