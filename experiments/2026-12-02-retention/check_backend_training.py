"""Paired CPU/MJWarp evaluation of the final three independently trained seed pairs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sim import train_retention_pulse as training
from sim.retention_pulse import RobustPulseController

# Fixed before loading the two sets of trained checkpoints. Endpoints are success
# at 60 s and restricted mean retention; equivalence margin = 3% of each range.
HORIZON = 60
MARGIN = 0.03
SEED = 3921047


def report(time_s, latch):
    # [backend used for training, seed, independent release]. Resample paired
    # training seeds and whole releases within each of the ten equally sized cells.
    rng = np.random.default_rng(94421)
    report = {}
    for metric, values, scale in (
        ("retention_s", time_s, HORIZON),
        ("success_rate", time_s >= HORIZON, 1),
    ):
        diff = values[1].astype(float) - values[0]
        cells = diff.reshape(3, -1, 10, 2).transpose(0, 2, 1, 3).reshape(3, 10, -1)
        draws = []
        for _ in range(10000):
            sampled = cells[rng.integers(3, size=3)]
            releases = rng.integers(cells.shape[2], size=(1, 10, cells.shape[2]))
            draws.append(np.take_along_axis(sampled, releases, axis=2).mean())
        lo, hi = np.quantile(draws, [0.025, 0.975])
        report[metric] = {
            "cpu_trained": float(values[0].mean()),
            "gpu_trained": float(values[1].mean()),
            "paired_difference": float(diff.mean()),
            "interval95": [float(lo), float(hi)],
            "margin": MARGIN * scale,
            "contains_zero": bool(lo <= 0 <= hi),
            "equivalent": bool(lo > -MARGIN * scale and hi < MARGIN * scale),
        }
    report["per_seed"] = [
        {
            "seed": i + 1,
            "retention_s": time_s[:, i].mean(axis=1).tolist(),
            "success_rate": (time_s[:, i] >= HORIZON).mean(axis=1).tolist(),
        }
        for i in range(time_s.shape[1])
    ]
    by_group = time_s.reshape(2, 3, -1, len(training.GROUPS), 4)
    report["by_release_group"] = {
        group: {
            "retention_s": by_group[:, :, :, j].mean(axis=(1, 2, 3)).tolist(),
            "success_rate": (by_group[:, :, :, j] >= HORIZON)
            .mean(axis=(1, 2, 3))
            .tolist(),
        }
        for j, group in enumerate(training.GROUPS)
    }
    report["low_latches"] = [int(row.sum()) for row in latch]
    report["passed"] = all(
        report[metric]["equivalent"] and report[metric]["contains_zero"]
        for metric in ("retention_s", "success_rate")
    )
    return report


def main(args):
    rng = np.random.default_rng(SEED)
    cases = [
        case
        for _ in range(args.panels)
        for case in training.training_cases(rng, HORIZON)
    ]
    checkpoints = [
        json.loads((folder / f"s{i}-12.json").read_text())
        for folder in (args.cpu, args.mjwarp)
        for i in (1, 2, 3)
    ]
    gains = [r["gains"] for r in checkpoints]
    if args.evaluator == "cpu":
        with ProcessPoolExecutor(
            args.workers, initializer=training.init, initargs=(True, True)
        ) as pool:
            rows = list(
                pool.map(
                    training.score_job,
                    ((c, p) for p in gains for c in cases),
                    chunksize=2,
                )
            )
        scores = np.array(rows).reshape(2, 3, len(cases), 2)
    else:
        training.init(True, True)
        scores = training.warp_population(
            cases, gains, scenes_per_batch=18, actor_type=RobustPulseController
        ).reshape(2, 3, len(cases), 2)
    result = {
        "evaluator": args.evaluator,
        "release_seeds": [c["seed"] for c in cases],
        "checkpoints": checkpoints,
        "summary": report(scores[..., 0], scores[..., 1]),
        "scores": scores.tolist(),
    }
    args.out.write_text(json.dumps(result) + "\n")
    print(json.dumps(result["summary"], indent=2))
    if not result["summary"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu", type=Path, required=True)
    p.add_argument("--mjwarp", type=Path, required=True)
    p.add_argument("--evaluator", choices=("cpu", "mjwarp"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--panels", type=int, default=16)
    p.add_argument("--workers", type=int, default=18)
    main(p.parse_args())
