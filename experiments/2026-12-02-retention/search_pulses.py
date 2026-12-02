"""Privileged per-release search for short wrist reversals on the 16 hardest development releases."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sim.eval_retention import cases
from sim.retention_contact import Contact
from sim.retention_env import RetentionEnv

DIRECTORY = Path(__file__).resolve().parent


def run(env, case, sequence, horizon):
    env.reset(
        seed=case["seed"],
        options=dict(
            case["options"], contact=Contact(*case["contact"]), horizon=horizon
        ),
    )
    # Each segment can start and end at different times on the two wrists.
    lengths = np.rint(sequence[:6]).reshape(2, 3).astype(int)
    deadlines = lengths.cumsum(axis=1)
    targets = np.rint(sequence[6:]).reshape(2, 4)
    while True:
        phase = (env.tick >= deadlines).sum(axis=1)
        cmd = targets[np.arange(2), phase]
        action = np.clip(cmd - env.goal, -2, 2) * 0.5
        _, _, fall, timeout, _ = env.step(action)
        if fall or timeout:
            return min(env.fall_s, horizon) if fall else horizon


def search(case):
    env = RetentionEnv()
    low = np.r_[[1] * 6, [2076] * 4, [2314] * 4]
    high = np.r_[[16] * 6, [2106] * 4, [2354] * 4]
    mean = (low + high) / 2
    std = (high - low) * 0.45
    best_time = -1.0
    best = None
    rng = np.random.default_rng(np.random.SeedSequence([case["seed"], 714]))
    try:
        for gen in range(6):
            candidates = np.clip(rng.normal(mean, std, (48, len(mean))), low, high)
            if gen == 0:
                candidates[0] = np.r_[[1] * 6, [2093] * 4, [2319] * 4]
            else:
                candidates[0] = best
            t = np.array([run(env, case, seq, 8.0) for seq in candidates])
            ix = np.argsort(-t, kind="stable")[:7]
            if t[ix[0]] > best_time:
                best_time = float(t[ix[0]])
                best = candidates[ix[0]].copy()
            if best_time >= 8.0:
                break
            mean = 0.25 * mean + 0.75 * candidates[ix].mean(axis=0)
            std = np.maximum(
                0.08 * (high - low), 0.25 * std + 0.75 * candidates[ix].std(axis=0)
            )
        long = run(env, case, best, 60.0)
        return {
            "id": case["id"],
            "group": case["group"],
            "moving": case["moving"],
            "trials": 48 * (gen + 1),
            "best8_s": best_time,
            "retained60_s": long,
            "sequence": np.rint(best).astype(int).tolist(),
        }
    finally:
        env.close()


if __name__ == "__main__":
    report = json.loads((DIRECTORY / "evaluation/action-sweep.json").read_text())
    ids = {cid for group in report.values() for cid in group["no_target_retained"]}
    with ProcessPoolExecutor(3) as pool:
        for row in pool.map(
            search, [c for c in cases("dev", 8, 8.0, True) if c["id"] in ids]
        ):
            print(json.dumps(row), flush=True)
