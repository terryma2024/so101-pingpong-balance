"""Look for admissible trajectories for dev5 releases missed by the archived policies.

The search sees the release identity. Its successes measure actuator feasibility,
and cannot be counted as the performance of a policy which sees only the camera.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from search_single_pulse import HIGH, LOW, ROOT, run

from sim.retention_contact import Contact
from sim.retention_mjwarp import WarpRelease
from sim.retention_pulse import PulseEnv


def read_rows(path):
    return [
        json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()
    ]


def unresolved():
    archive = ROOT / "mjwarp-robust-policy"
    cases = json.loads(
        gzip.decompress((archive / "dev.manifest.json.gz").read_bytes())
    )["cases"]
    solved = {
        r["id"]
        for r in read_rows(archive / "dev.jsonl.gz")
        if r["censored"] and not r["latched_low"]
    }
    for r in read_rows(ROOT / "robust-pulse-policy/transferred.jsonl.gz"):
        if r["full60"]:
            solved.add(r["case"])
    return [c for c in cases if c["group"] == "combined" and c["id"] not in solved]


def sequence_commands(tick, scheduled, goals, fresh, deadlines, targets, free_approach):
    phase = (tick >= deadlines).sum(axis=2)
    target = np.take_along_axis(targets, phase[:, :, None], axis=2)[:, :, 0]
    # Negative schedule denotes no pulse; the ordinary pitch floor still applies.
    armed = (scheduled >= 0) & (tick >= scheduled)
    staging = fresh & (armed if free_approach else True)
    target[staging, 1] = 2315
    start = armed & (goals[:, 1] == 2315) & fresh
    return np.clip(target - goals, -2, 2) / 2, start


def cpu_verify(env, case, sequence, free_approach):
    if not free_approach:
        return run(env, case, sequence, 60.0)
    env.reset(
        seed=case["seed"],
        options=dict(case["options"], contact=Contact(*case["contact"]), horizon=60.0),
    )
    deadlines = sequence[1:7].reshape(1, 2, 3).cumsum(axis=2)
    targets = sequence[7:].reshape(1, 2, 4)
    while True:
        a, pulse = sequence_commands(
            env.tick,
            sequence[:1],
            env.goal[None],
            np.array([env.pulse_start is None]),
            deadlines,
            targets,
            True,
        )
        _, _, fall, timeout, _ = env.step(a[0], start_pulse=pulse[0])
        if fall or timeout:
            return float(env.fall_s if fall else 60.0), bool(env.latched_low)


def gpu_screen(env, case, candidates, free_approach, horizon=5.0):
    env.reset(
        seed=case["seed"],
        options=dict(
            case["options"], contact=Contact(*case["contact"]), horizon=horizon
        ),
    )
    batch = WarpRelease(env, len(candidates))
    deadlines = candidates[:, 1:7].reshape(-1, 2, 3).cumsum(axis=2)
    targets = candidates[:, 7:].reshape(-1, 2, 4)
    tick = 0
    while not batch.done.all():
        goals = np.stack([w.goal for w in batch.worlds])
        fresh = np.array([w.pulse_start is None for w in batch.worlds])
        action, start = sequence_commands(
            tick, candidates[:, 0], goals, fresh, deadlines, targets, free_approach
        )
        batch.step(action, start)
        tick += 1
    return np.array(
        [w.horizon_s if w.fall_s is None else w.fall_s for w in batch.worlds]
    ), np.array([w.latched_low for w in batch.worlds])


def search(env, case, prior, free_approach, *, ordinary_only=False):
    rng = np.random.default_rng([case["seed"], 20261202])
    lo, hi = LOW.copy(), HIGH.copy()
    if free_approach:
        lo[0], hi[0] = -1, 36
    if ordinary_only:
        if not free_approach:
            raise ValueError("ordinary search requires free approach")
        lo[0] = hi[0] = -1
    mu, std = (hi + lo) / 2, (hi - lo) * 0.5
    best = None
    best_score = (-1, -1.0)
    verified = {}
    for gen in range(6):
        candidates = np.rint(
            np.clip(rng.normal(mu, std, (48, len(mu))), lo, hi)
        ).astype(int)
        if gen == 0:
            if len(prior):
                candidates[: len(prior)] = prior
            # Uniform sampling almost never keeps the post-pulse pitch at a register endpoint.
            for j, (roll, pitch) in enumerate(
                (r, p) for r in (2076, 2090, 2106) for p in (2314, 2354)
            ):
                i = len(prior) + j
                candidates[i, 0] = 0
                candidates[i, 7:11], candidates[i, 11:] = roll, pitch
            if free_approach:
                candidates[-8:, 0] = -1
        else:
            candidates[0] = best
        if ordinary_only:
            candidates[:, 0] = -1
        times, locked = gpu_screen(env, case, candidates, free_approach)
        rank = np.lexsort((rng.random(len(times)), -times, locked))
        # Cross-check promising GPU trials on double-precision MuJoCo, including ties at 5 s.
        for i in rank[:8]:
            key = tuple(candidates[i])
            if key not in verified:
                seconds, latch = cpu_verify(env, case, candidates[i], free_approach)
                verified[key] = (int(not latch), seconds)
            if verified[key] > best_score:
                best_score, best = verified[key], candidates[i].copy()
            if best_score == (1, 60.0):
                break
        if best_score == (1, 60.0):
            break
        elite = candidates[rank[:8]]
        mu = 0.25 * mu + 0.75 * elite.mean(0)
        std = np.maximum(0.10 * (hi - lo), 0.25 * std + 0.75 * elite.std(0))
    return {
        "id": case["id"],
        "moving": case["moving"],
        "profile": case["options"].get("profile"),
        "gpu_trials": (gen + 1) * len(candidates),
        "cpu_rechecks": len(verified),
        "seconds": best_score[1],
        "latched_low": not bool(best_score[0]),
        "sequence": best.tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--follow-up",
        type=Path,
        help="screen alternative pre-pulse pitch actions on remaining failures",
    )
    args = parser.parse_args()
    exclude = set()
    if args.follow_up:
        previous = [
            json.loads(line) for line in args.follow_up.read_text().splitlines()
        ]
        exclude = {
            r["id"] for r in previous if r["seconds"] == 60 and not r["latched_low"]
        }
    prior = [
        r["sequence"]
        for r in json.loads(
            (ROOT / "evaluation/loaded-pulse-feasibility.json").read_text()
        )
        if r["seconds"] == 60.0 and not r["latched_low"]
    ]
    env = PulseEnv()
    try:
        with args.out.open("x") as output:
            for case in unresolved():
                if case["id"] in exclude:
                    continue
                print(
                    json.dumps(
                        search(env, case, prior, args.follow_up is not None),
                        allow_nan=False,
                    ),
                    file=output,
                    flush=True,
                )
    finally:
        env.close()
