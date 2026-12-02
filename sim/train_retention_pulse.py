"""Train a causal trigger and roll feedback from paired survival rewards in MuJoCo."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sim.retention_contact import Contact
from sim.retention_env import GROUPS
from sim.retention_pulse import (
    HIGH,
    LAUNCH_HIGH,
    LAUNCH_LOW,
    LAUNCH_NAMES,
    LAUNCH_START,
    LOW,
    PARAMETERS,
    START,
    LaunchPulseController,
    PulseController,
    PulseEnv,
)


def init(launch=False):
    global env, controller_type
    controller_type = LaunchPulseController if launch else PulseController
    env = PulseEnv(measured_domain=True, mirrored_profiles=True)


def rollout(case, gains):
    controller = controller_type(gains)
    obs, _ = env.reset(seed=case["seed"], options=case["options"])
    while True:
        tick = env.tick
        action = (0.0, 0.0) if env.hold_reason else controller.step(obs)
        obs, _, fall, timeout, _ = env.step(
            action, start_pulse=controller.started == tick
        )
        if fall or timeout:
            return {
                "time_s": env.fall_s if fall else env.horizon_s,
                "censored": bool(timeout),
                "guard_s": env.guard_s,
                "stop": env.hold_reason,
                "pulse_tick": env.pulse_start,
                "low_ticks": env.low_ticks,
                "latched_low": bool(env.latched_low),
            }


def score_job(job):
    case, gains = job
    result = rollout(case, gains)
    return result["time_s"], int(result["latched_low"])


def training_cases(rng, horizon):
    for group in GROUPS:
        for moving in (False, True):
            for _ in range(2):
                phi = rng.integers(8) * np.pi / 4
                theta = rng.uniform(-np.pi, np.pi)
                radius = rng.uniform(0, 5) if rng.random() < 0.5 else rng.uniform(5, 24)
                xy = radius * np.array([np.cos(theta), np.sin(theta)])
                speed = rng.uniform(30, 66) if moving else 0.0
                opt = {
                    "group": group,
                    "horizon": horizon,
                    "start_mm": xy,
                    "velocity_mm_s": speed * np.array([np.cos(phi), np.sin(phi)]),
                    "pitch_delay_ticks": int(rng.integers(3)),
                }
                if rng.random() < 0.33:
                    drag, threshold, tilt = [
                        (0.00020, 0.00035, 0.0),
                        (0.00030, 0.00045, 0.35),
                    ][rng.integers(2)]
                    opt.update(
                        contact=Contact(rng.choice([0.04, 0.08]), drag, threshold),
                        lateral_grade_offset=tilt,
                    )
                if rng.random() < 0.28:
                    opt["slip_patch"] = [
                        *(xy + rng.uniform(-15, 15, 2)),
                        rng.uniform(8, 16),
                        0.3,
                        0.55,
                    ]
                yield {"seed": int(rng.integers(2**31)), "options": opt}


def train(out, workers, launch=False):
    start, low, high = (
        (LAUNCH_START, LAUNCH_LOW, LAUNCH_HIGH) if launch else (START, LOW, HIGH)
    )
    generations = (
        (6, 6, 8, 8, 12, 12, 24, 24)
        if not launch
        else (6, 6, 8, 8, 12, 12, 18, 18, 30, 30, 45, 45)
    )
    out.mkdir(parents=True, exist_ok=False)
    rngs = [np.random.default_rng((652137 if launch else 190781) + s) for s in range(3)]
    means = np.tile(start, (3, 1))
    scales = np.tile((high - low) * 0.25, (3, 1))
    with (
        ProcessPoolExecutor(workers, initializer=init, initargs=(launch,)) as pool,
        (out / "curve.jsonl").open("w") as curve,
    ):
        for gen, horizon in enumerate(generations, 1):
            jobs, pops = [], []
            for i, rng in enumerate(rngs):
                candidates = np.clip(
                    rng.normal(means[i], scales[i], (14, len(start))), low, high
                )
                candidates[0] = means[i]
                releases = list(training_cases(rng, horizon))
                jobs.extend((c, p) for p in candidates for c in releases)
                pops.append(candidates)
            values = np.array(list(pool.map(score_job, jobs, chunksize=2))).reshape(
                3, 14, 20, 2
            )
            for i, population in enumerate(pops):
                survival = values[i, :, :, 0].mean(1)
                violations = values[i, :, :, 1].sum(1)
                elite = np.lexsort((-survival, violations))[:4]
                means[i] = 0.25 * means[i] + 0.75 * population[elite].mean(0)
                scales[i] = np.maximum(
                    (high - low) * 0.05,
                    0.25 * scales[i] + 0.75 * population[elite].std(0),
                )
                checkpoint = {
                    "kind": "launch-roll-pulse-v1" if launch else "one-loaded-pulse-v1",
                    "seed": i + 1,
                    "generation": gen,
                    "names": PARAMETERS + LAUNCH_NAMES if launch else PARAMETERS,
                    "gains": means[i].tolist(),
                }
                if gen in (4, 8, 12):
                    (out / f"s{i + 1}-{gen}.json").write_text(
                        json.dumps(checkpoint, indent=2) + "\n"
                    )
                print(
                    json.dumps(
                        {
                            "seed": i + 1,
                            "generation": gen,
                            "horizon_s": horizon,
                            "elite_survival_s": survival[elite].mean(),
                            "elite_latched_low": violations[elite].tolist(),
                        }
                    ),
                    file=curve,
                    flush=True,
                )
            print(f"generation {gen}/{len(generations)} complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--launch-roll", action="store_true")
    args = p.parse_args()
    train(args.out, args.workers, args.launch_roll)
