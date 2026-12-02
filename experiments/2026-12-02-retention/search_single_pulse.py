"""Privileged trajectory search within the approved single-pulse action limits on failed dev4 releases."""

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sim.retention_contact import Contact
from sim.retention_pulse import PulseEnv

ROOT = Path(__file__).resolve().parent
LOW = np.r_[0, [1] * 6, [2076] * 4, [2314] * 4]
HIGH = np.r_[15, [16] * 6, [2106] * 4, [2354] * 4]


def run(env, case, sequence, horizon):
    opt = dict(case["options"], contact=Contact(*case["contact"]), horizon=horizon)
    env.reset(seed=case["seed"], options=opt)
    scheduled = int(sequence[0])
    deadlines = sequence[1:7].reshape(2, 3).cumsum(axis=1)
    targets = sequence[7:].reshape(2, 4)
    while True:
        tick = env.tick
        phase = (tick >= deadlines).sum(axis=1)
        target = targets[np.arange(2), phase].copy()
        if env.pulse_start is None:
            target[1] = 2315
        start = tick >= scheduled and env.goal[1] == 2315 and env.pulse_start is None
        action = np.clip(target - env.goal, -2, 2) / 2
        _, _, fall, timeout, _ = env.step(action, start_pulse=start)
        if fall or timeout:
            return float(env.fall_s if fall else horizon), bool(env.latched_low)


def search(case):
    env = PulseEnv()
    rng = np.random.default_rng([case["seed"], 8142])
    mu = (HIGH + LOW) / 2
    std = (HIGH - LOW) * 0.48
    best = None
    best_score = (-1, -1.0)
    tested = 0
    checked = {}
    try:
        for gen in range(6):
            pops = np.rint(
                np.clip(rng.normal(mu, std, (32, len(mu))), LOW, HIGH)
            ).astype(int)
            if best is not None:
                pops[0] = best
            scores = []
            for seq in pops:
                times, locked = run(env, case, seq, 5.0)
                tested += 1
                if times >= 5 and not locked:
                    key = tuple(seq)
                    if key not in checked:
                        checked[key] = run(env, case, seq, 60.0)
                    times, locked = checked[key]
                score = (int(not locked), times)
                if score > best_score:
                    best_score, best = score, seq.copy()
                scores.append(score)
                if best_score == (1, 60.0):
                    break
            if best_score == (1, 60.0):
                break
            ix = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:6]
            mu = 0.25 * mu + 0.75 * pops[ix].mean(0)
            std = np.maximum(0.08 * (HIGH - LOW), 0.25 * std + 0.75 * pops[ix].std(0))
        saved, locked = run(env, case, best, 60.0)
        return {
            "id": case["id"],
            "profile": case["options"].get("profile"),
            "moving": case["moving"],
            "trials": tested,
            "long_verifications": len(checked),
            "seconds": saved,
            "latched_low": locked,
            "sequence": best.tolist(),
        }
    finally:
        env.close()


if __name__ == "__main__":
    archive = ROOT / "pulse-policy"
    cases = json.loads(
        gzip.decompress((archive / "dev.manifest.json.gz").read_bytes())
    )["cases"]
    rows = [
        json.loads(l)
        for l in gzip.decompress((archive / "dev.jsonl.gz").read_bytes()).splitlines()
    ]
    covered = {r["id"] for r in rows if r["censored"] and not r["latched_low"]}
    failures = [c for c in cases if c["group"] == "combined" and c["id"] not in covered]
    with ProcessPoolExecutor(18) as pool:
        for r in pool.map(search, failures):
            print(json.dumps(r, allow_nan=False), flush=True)
