"""Resolve integer end targets according to CPU MuJoCo survival on uncovered releases."""

import argparse
import gzip
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from roll_authority_policy import ROOT

from sim.retention_contact import Contact
from sim.retention_pulse import PulseEnv


def init():
    global env
    env = PulseEnv()


def rollout(case, command, horizon):
    roll, stride, trigger, final_pitch = command
    env.reset(
        seed=case["seed"],
        options=dict(
            case["options"], horizon=horizon, contact=Contact(*case["contact"])
        ),
    )
    while True:
        t = env.tick
        stage = trigger >= 0 and env.pulse_start is None
        pitch = 2315 if stage else final_pitch
        start = stage and t >= trigger and env.goal[1] == 2315 and not env.hold_reason
        # Changing the first increment shifts subsequent threshold crossings by one count.
        r = np.clip(roll - env.goal[0], -2, 2)
        if t == 0:
            r = np.clip(r, -stride, stride)
        act = (r / 2, np.clip(pitch - env.goal[1], -2, 2) / 2)
        _, _, fell, ended, _ = env.step(act, start_pulse=start)
        if fell or ended:
            return env.fall_s if fell else horizon, bool(env.latched_low)


def screen(job):
    case, roll = job
    trials = []
    best = None
    for stride, trigger, final_pitch in itertools.product(
        (1, 2), (-1, 0, 5, 9), (2314, 2339, 2348, 2354)
    ):
        command = (roll, stride, trigger, final_pitch)
        time_s, lock = rollout(case, command, 4.0)
        if time_s == 4.0 and not lock:
            time_s, lock = rollout(case, command, 60.0)
        if best is None or (not lock, time_s) > (not best["locked"], best["time_s"]):
            best = {"time_s": time_s, "locked": lock, "command": command}
        trials.append([time_s, lock])
    return {"id": case["id"], "roll": roll, "best": best, "trials": trials}


def transfer(job):
    case, command = job
    seconds, lock = rollout(case, command, 60.0)
    return {
        "id": case["id"],
        "time_s": seconds,
        "latched_low": lock,
        "command": command,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--transfer", nargs=4, type=int, metavar=("ROLL", "STRIDE", "TRIGGER", "PITCH")
    )
    args = parser.parse_args()
    with gzip.open(
        ROOT / "evaluation/release-control/dev5-free-approach.jsonl.gz"
    ) as source:
        missing = {json.loads(line)["id"] for line in source}
    cases = json.loads(
        gzip.decompress(
            (ROOT / "launch-pulse-policy/dev.manifest.json.gz").read_bytes()
        )
    )["cases"]
    jobs = (
        (case, roll)
        for case in cases
        if case["id"] in missing
        for roll in range(2076, 2107, 2)
    )
    with args.out.open("x") as f, ProcessPoolExecutor(18, initializer=init) as pool:
        results = (
            pool.map(transfer, ((c, args.transfer) for c in cases))
            if args.transfer
            else pool.map(screen, jobs)
        )
        for r in results:
            print(json.dumps(r, allow_nan=False), file=f, flush=True)
