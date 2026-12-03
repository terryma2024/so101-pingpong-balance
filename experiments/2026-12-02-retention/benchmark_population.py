"""Time matched 112-world training populations, including resets and outcome collection."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from sim import train_retention_pulse as training
from sim.retention_pulse import ROBUST_HIGH, ROBUST_LOW, ROBUST_START


def inputs(seed, horizon, surface):
    rng = np.random.default_rng(seed)
    releases = []
    while len(releases) < 8:
        for case in training.training_cases(rng, horizon):
            group = case["options"]["group"]
            if (group in ("combined", "warp")) != (surface == "curved"):
                continue
            releases.append(case)
            if len(releases) == 8:
                break
    start = ROBUST_START.copy()
    base = Path(__file__).parent / "launch-pulse-policy/s1-12.json"
    gains = json.loads(base.read_text())["gains"]
    start[: len(gains)] = gains
    candidates = np.clip(
        rng.normal(start, (ROBUST_HIGH - ROBUST_LOW) * 0.25, (14, len(start))),
        ROBUST_LOW,
        ROBUST_HIGH,
    )
    candidates[0] = start
    return releases, candidates


def benchmark(args):
    cases, candidates = inputs(args.seed, args.horizon, args.surface)
    jobs = [(c, p) for p in candidates for c in cases]
    samples = []
    if args.backend == "cpu":
        pool = ProcessPoolExecutor(
            args.workers, initializer=training.init, initargs=(True, True)
        )
    else:
        training.init(True, True)
        pool = None
    try:
        for run in range(args.repeats + 1):
            start = perf_counter()
            if pool is None:
                scores = training.warp_population(cases, candidates)
            else:
                scores = np.array(
                    list(pool.map(training.score_job, jobs, chunksize=2))
                ).reshape(14, 8, 2)
            elapsed = perf_counter() - start
            samples.append({"seconds": elapsed, "outcomes": scores.tolist()})
            print(
                f"{args.backend} run {run}: {elapsed:.4f} s, mean retention {scores[:, :, 0].mean():.4f} s",
                flush=True,
            )
    finally:
        if pool is not None:
            pool.shutdown()
    args.out.write_text(
        json.dumps(
            {
                "backend": args.backend,
                "worlds": len(jobs),
                "workers": args.workers if pool else None,
                "seed": args.seed,
                "surface": args.surface,
                "horizon": args.horizon,
                "cold": samples[0],
                "warm": samples[1:],
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("cpu", "mjwarp"), required=True)
    p.add_argument("--surface", choices=("flat", "curved"), required=True)
    p.add_argument("--horizon", type=float, default=6)
    p.add_argument("--seed", type=int, default=17321)
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", type=Path, required=True)
    benchmark(p.parse_args())
