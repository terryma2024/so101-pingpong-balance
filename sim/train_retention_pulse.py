"""Train a causal trigger and roll feedback from paired survival rewards in MuJoCo."""

import argparse
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import copy
from importlib.util import find_spec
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
    ROBUST_HIGH,
    ROBUST_LOW,
    ROBUST_NAMES,
    ROBUST_START,
    START,
    LaunchPulseController,
    PulseController,
    PulseEnv,
    RobustPulseController,
)


class FixedWrist:
    started = None

    def step(self, obs):
        return (0, 0)


def init(launch=False, robust=False):
    global env, controller_type
    controller_type = (
        RobustPulseController
        if robust
        else (LaunchPulseController if launch else PulseController)
    )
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
            return outcome(env)


def outcome(world):
    fell = world.fall_s is not None and world.fall_s <= world.horizon_s
    return {
        "time_s": float(world.fall_s if fell else world.horizon_s),
        "censored": not fell,
        "guard_s": world.guard_s,
        "stop": world.hold_reason,
        "pulse_tick": world.pulse_start,
        "low_ticks": world.low_ticks,
        "latched_low": bool(world.latched_low),
    }


def warp_population(
    releases, population, scenes_per_batch=8, *, source_env=None, actor_type=None
):
    """Group by collision topology and restore candidate-by-release score order."""
    from sim.retention_device_population import device_scores as score_population
    from sim.retention_mjwarp import WarpRelease

    if source_env is None:
        source_env = env
    if actor_type is None:
        actor_type = controller_type
    if actor_type in (PulseController, LaunchPulseController, RobustPulseController):
        for gains in population:
            actor_type(gains)  # Validate the same policy contract on both backends.
    scores = np.empty((len(population), len(releases), 2))
    groups = {}
    for index, case in enumerate(releases):
        source_env.reset(seed=case["seed"], options=case["options"])
        source = copy(source_env)
        source.m, source.d = copy(source_env.m), copy(source_env.d)
        groups.setdefault(frozenset(source.support_ids), []).append((index, source))
    for group in groups.values():
        for offset in range(0, len(group), scenes_per_batch):
            chunk = group[offset : offset + scenes_per_batch]
            indices, sources = zip(*chunk)
            batched = actor_type in (
                PulseController,
                LaunchPulseController,
                RobustPulseController,
            ) and all(
                not w.nudge
                and not w.occlusion
                and not w.roll_queue
                and w.roll_follow is None
                and w.preparation is None
                and len(w.samples) == 1
                for w in sources
            )
            batch = WarpRelease(
                sources[0],
                len(population),
                sources[1:],
                certify_pairs=batched and len(sources) * len(population) >= 64,
            )
            if batched:
                result = score_population(batch, sources, population)
                if result is None:
                    logging.getLogger(__name__).info(
                        "Replaying %d worlds using full MJWarp collisions and capacity",
                        batch.size,
                    )
                    del batch
                    batch = WarpRelease(sources[0], len(population), sources[1:])
                    result = score_population(batch, sources, population)
                scores[:, indices] = result
                continue
            controllers = [actor_type(gains) for _ in sources for gains in population]
            finish_batch(batch, controllers)
            for i, index in enumerate(indices):
                worlds = batch.worlds[i * len(population) : (i + 1) * len(population)]
                scores[:, index] = [
                    (outcome(w)["time_s"], int(w.latched_low)) for w in worlds
                ]
    return scores


def finish_batch(batch, controllers):
    while not batch.done.all():
        actions, pulses = [], []
        for done, world, controller in zip(batch.done, batch.worlds, controllers):
            action = (
                (0.0, 0.0)
                if done or world.hold_reason
                else controller.step(world.obs())
            )
            actions.append(action)
            pulses.append(controller.started == world.tick)
        batch.step(actions, pulses)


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


def train(
    out, workers, launch=False, robust=False, backend="auto", max_generations=None
):
    launch = launch or robust
    start, low, high = (
        (LAUNCH_START, LAUNCH_LOW, LAUNCH_HIGH) if launch else (START, LOW, HIGH)
    )
    generations = (
        (6, 6, 8, 8, 12, 12, 24, 24)
        if not launch
        else (6, 6, 8, 8, 12, 12, 18, 18, 30, 30, 45, 45)
    )
    if robust:
        start, low, high = ROBUST_START.copy(), ROBUST_LOW, ROBUST_HIGH
        base = (
            Path(__file__).resolve().parents[1]
            / "experiments/2026-12-02-retention/launch-pulse-policy/s1-12.json"
        )
        start[: len(LAUNCH_START)] = json.loads(base.read_text())["gains"]
    if max_generations is not None:
        if not 1 <= max_generations <= len(generations):
            raise ValueError("generation count outside training schedule")
        generations = generations[:max_generations]
    if backend == "auto":
        backend = "cpu"
        if find_spec("mujoco_warp") is not None:
            import warp as wp

            if wp.is_cuda_available():
                backend = "mjwarp"
    if backend not in ("cpu", "mjwarp"):
        raise ValueError(f"unknown backend {backend}")
    if backend == "mjwarp":
        import mujoco_warp  # noqa: F401
        import warp as wp

        wp.get_device("cuda:0")
        init(launch, robust)
    print(f"Retention physics backend: {backend}", flush=True)
    out.mkdir(parents=True, exist_ok=False)
    rngs = [
        np.random.default_rng(
            (728281 if robust else (652137 if launch else 190781)) + s
        )
        for s in range(3)
    ]
    means = np.tile(start, (3, 1))
    scales = np.tile((high - low) * 0.25, (3, 1))
    with (
        (
            nullcontext()
            if backend == "mjwarp"
            else ProcessPoolExecutor(
                workers, initializer=init, initargs=(launch, robust)
            )
        ) as pool,
        (out / "curve.jsonl").open("w") as curve,
    ):
        for gen, horizon in enumerate(generations, 1):
            release_sets, pops = [], []
            for i, rng in enumerate(rngs):
                candidates = np.clip(
                    rng.normal(means[i], scales[i], (14, len(start))), low, high
                )
                candidates[0] = means[i]
                releases = list(training_cases(rng, horizon))
                if robust:
                    # Eight extra hard releases per candidate: force the empirical
                    # right-low transect, retaining mirrored training copies and both release modes.
                    hard = [
                        c
                        for c in training_cases(rng, horizon)
                        if c["options"]["group"] == "combined"
                    ]
                    hard.extend(
                        c
                        for c in training_cases(rng, horizon)
                        if c["options"]["group"] == "combined"
                    )
                    for c in hard:
                        c["options"].update(
                            profile="right-low",
                            profile_scale=rng.uniform(0.65, 1.0),
                            contact=Contact(
                                rng.uniform(0.04, 0.06),
                                rng.uniform(0.00030, 0.00035),
                                0.0008,
                            ),
                        )
                    releases.extend(hard)
                release_sets.append(releases)
                pops.append(candidates)
            if backend == "mjwarp":
                values = np.stack(
                    [
                        warp_population(releases, pop)
                        for releases, pop in zip(release_sets, pops)
                    ]
                )
            else:
                jobs = (
                    (c, p)
                    for cases, pop in zip(release_sets, pops)
                    for p in pop
                    for c in cases
                )
                values = np.array(list(pool.map(score_job, jobs, chunksize=2))).reshape(
                    3, 14, (28 if robust else 20), 2
                )
            for i, population in enumerate(pops):
                survival = values[i, :, :, 0].mean(1)
                if robust:
                    hard_returns = (
                        values[i, :, 20:, 0].reshape(14, 2, 2, 2).mean(axis=(1, 3))
                    )
                    survival = 0.55 * values[i, :, :20, 0].mean(
                        1
                    ) + 0.45 * hard_returns.min(1)
                violations = values[i, :, :, 1].sum(1)
                elite = np.lexsort((-survival, violations))[:4]
                means[i] = 0.25 * means[i] + 0.75 * population[elite].mean(0)
                scales[i] = np.maximum(
                    (high - low) * 0.05,
                    0.25 * scales[i] + 0.75 * population[elite].std(0),
                )
                checkpoint = {
                    "kind": "robust-launch-pulse-v1"
                    if robust
                    else ("launch-roll-pulse-v1" if launch else "one-loaded-pulse-v1"),
                    "seed": i + 1,
                    "generation": gen,
                    "backend": backend,
                    "names": PARAMETERS + LAUNCH_NAMES + ROBUST_NAMES
                    if robust
                    else (PARAMETERS + LAUNCH_NAMES if launch else PARAMETERS),
                    "gains": means[i].tolist(),
                }
                if gen in (4, 8, 12) or gen == len(generations):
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
    p.add_argument("--robust", action="store_true")
    p.add_argument("--backend", choices=("auto", "cpu", "mjwarp"), default="auto")
    p.add_argument(
        "--generations",
        type=int,
        help="stop and save after this many scheduled generations",
    )
    args = p.parse_args()
    train(
        args.out,
        args.workers,
        args.launch_roll,
        args.robust,
        args.backend,
        args.generations,
    )
