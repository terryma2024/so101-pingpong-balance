"""Evaluate a start-count feasibility check on archived releases, without hardware access."""

import json
from pathlib import Path

import numpy as np
from historical_releases import launches

from sim.retention_contact import Contact
from sim.retention_env import calibration
from sim.retention_pulse import LOADED_PULSE, PulseController, PulseEnv

DIRECTORY = Path(__file__).resolve().parent


def count_envelope(start, measured):
    # The plateau model's downward branch is command + negative residual.
    # Include a two-count margin on endpoint and goal tracking errors.
    residual = calibration()[0][3, 1]
    lowest = min(LOADED_PULSE)
    return abs(lowest + residual - start) + 2 <= 12 and abs(measured - lowest) + 2 <= 42


def run(case, parameters):
    env = PulseEnv()
    try:
        opt = dict(case["options"], contact=Contact(*case["contact"]))
        obs, _ = env.reset(seed=case["seed"], options=opt)
        control = PulseController(parameters)
        inhibited = False
        start = env.start[1]
        while True:
            tick = env.tick
            action = np.zeros(2)
            attempted = False
            if env.hold_reason is None:
                action = control.step(obs)
                if (
                    not count_envelope(start, round(env.enc[1]))
                    and env.pulse_start is None
                ):
                    # Outside the measured pulse authority, keep pitch at the launch goal.
                    # Ordinary visual feedback may still brake using wrist roll.
                    action[1] = np.clip(opt["hold_counts"][1] - env.goal[1], -2, 2) / 2
                    if control.started == tick:
                        control.started = None
                    inhibited = True
                attempted = control.started == tick
            obs, _, fall, timeout, _ = env.step(action, start_pulse=attempted)
            if fall or timeout:
                return {
                    "id": case["id"],
                    "time_s": env.fall_s if fall else opt["horizon"],
                    "retained": bool(timeout),
                    "inhibited": inhibited,
                    "latched_low": bool(env.latched_low),
                    "pulse_tick": env.pulse_start,
                    "stop": env.hold_reason,
                }
    finally:
        env.close()


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    from itertools import repeat

    checkpoint = json.loads((DIRECTORY / "pulse-policy/s3-8.json").read_text())
    scenes = list(launches())
    with ProcessPoolExecutor(4) as pool:
        outcomes = list(pool.map(run, scenes, repeat(checkpoint["gains"])))
    print(json.dumps({"cases": scenes, "outcomes": outcomes}, allow_nan=False))
