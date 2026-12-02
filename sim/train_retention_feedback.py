"""Train a small feedback policy by cross-entropy policy search using only episodic survival rewards."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sim.retention_env import GROUPS, RetentionEnv
from sim.retention_feedback import HIGH, INITIAL, LOW, NAMES, Feedback


def init():
    global env
    env = RetentionEnv(measured_domain=True, mirrored_profiles=True)


def rollout(job):
    parameters, seed, group, moving, horizon, patch = job
    rng = np.random.default_rng(seed)
    angle = rng.integers(8) * np.pi / 4
    speed = rng.uniform(30, 66) if moving else 0.0
    theta = rng.uniform(-np.pi, np.pi)
    radius = rng.uniform(0, 5) if rng.random() < 0.5 else rng.uniform(5, 24)
    xy = radius * np.array([np.cos(theta), np.sin(theta)])
    options = {
        "group": group,
        "horizon": horizon,
        "start_mm": xy,
        "velocity_mm_s": speed * np.array([np.cos(angle), np.sin(angle)]),
    }
    if patch:
        options["slip_patch"] = [
            *(xy + rng.uniform(-15, 15, 2)),
            rng.uniform(7, 18),
            rng.uniform(0.25, 0.75),
            rng.uniform(0.45, 0.85),
        ]
    controller = Feedback(parameters)
    obs, _ = env.reset(seed=seed, options=options)
    while True:
        action = (0.0, 0.0) if env.hold_reason else controller.step(obs)
        obs, _, term, trunc, _ = env.step(action)
        if term or trunc:
            return min(horizon, env.fall_s) if term else horizon


def train(out, generations, workers):
    out.mkdir(parents=True, exist_ok=False)
    config = {
        "algorithm": "cross-entropy policy search",
        "objective": "mean physical retention seconds",
        "population": 20,
        "elite": 5,
        "seeds": [1, 2, 3],
        "generations": generations,
        "training_groups": list(GROUPS),
        "parameter_names": NAMES,
        "low": LOW.tolist(),
        "high": HIGH.tolist(),
        "initial": INITIAL.tolist(),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    rngs = [np.random.default_rng(781110 + s) for s in config["seeds"]]
    means = np.tile(INITIAL, (3, 1))
    scales = np.tile((HIGH - LOW) * 0.23, (3, 1))
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        for gen in range(1, generations + 1):
            horizon = (
                6.0
                if gen <= generations // 3
                else 12.0
                if gen <= 2 * generations // 3
                else 20.0
            )
            populations, tasks = [], []
            for i, rng in enumerate(rngs):
                candidates = np.clip(
                    rng.normal(means[i], scales[i], (20, len(INITIAL))), LOW, HIGH
                )
                candidates[0] = means[i]
                populations.append(candidates)
                releases = [
                    (
                        int(rng.integers(2**31)),
                        group,
                        moving,
                        horizon,
                        bool(rng.random() < 0.28),
                    )
                    for group in GROUPS
                    for moving in (False, True)
                    for _ in range(2)
                ]
                tasks.extend((p, *release) for p in candidates for release in releases)
            rewards = np.array(list(pool.map(rollout, tasks, chunksize=4))).reshape(
                3, 20, -1
            )
            fits = rewards.mean(axis=2)
            for i, candidates in enumerate(populations):
                elite = candidates[np.argsort(-fits[i], kind="stable")[:5]]
                means[i] = 0.3 * means[i] + 0.7 * elite.mean(axis=0)
                scales[i] = np.maximum(
                    (HIGH - LOW) * 0.045, 0.3 * scales[i] + 0.7 * elite.std(axis=0)
                )
                if gen % 4 == 0 or gen == generations:
                    obj = {
                        "kind": "retention-feedback-v1",
                        "parameters": means[i].tolist(),
                        "seed": i + 1,
                        "generation": gen,
                        "parameter_names": NAMES,
                    }
                    (out / f"s{i + 1}-{gen:02d}.json").write_text(
                        json.dumps(obj, indent=2)
                    )
            print(
                f"generation {gen}/{generations} H={horizon:g} mean elite retention "
                f"{np.sort(fits, axis=1)[:, -5:].mean(axis=1).round(2)}",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--generations", type=int, default=24)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    train(args.out, args.generations, args.workers)
