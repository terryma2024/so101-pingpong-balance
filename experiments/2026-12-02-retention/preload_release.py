"""Matched simulation of empty-tray command preloading with unchanged release encoders."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sim.retention_contact import Contact
from sim.retention_pulse import PulseEnv, RobustPulseController

ROOT = Path(__file__).resolve().parent
MODES = ("reference", "roll", "pitch", "both")


def init():
    global env, gains
    env = PulseEnv()
    gains = json.loads((ROOT / "mjwarp-robust-policy/s2-8.json").read_text())["gains"]


def preload(env, mode):
    goal = env.goal.copy()
    if mode in ("roll", "both"):
        goal[0] = round(env.enc[0]) + 8
    if mode in ("pitch", "both"):
        goal[1] = 2315
    if np.any(goal < [2076, 2314]) or np.any(goal > env.goal_high):
        raise ValueError("preload outside ordinary command window")
    # Only change the register and its delay queue. A steady, unchanged encoder
    # and plateau at every tick make the original MuJoCo release state applicable.
    enc = env.enc.copy()
    plateau = env.plateau.copy()
    for _ in range(18):
        action = np.clip(goal - env.goal, -2, 2) / 2
        delta = env._command_wrist(action)
        env.enc += delta
        if not np.array_equal(env.enc, enc) or not np.array_equal(env.plateau, plateau):
            raise RuntimeError("preload moved a joint; release geometry would differ")
    if env.hold_reason or not np.array_equal(env.goal, goal):
        raise RuntimeError("preload failed to settle")
    return goal.tolist()


def replay(job):
    case, mode = job
    env.reset(
        seed=case["seed"],
        options=dict(case["options"], contact=Contact(*case["contact"])),
    )
    initial = env.goal.tolist() if mode == "reference" else preload(env, mode)
    controller = RobustPulseController(gains)
    while True:
        action = (0, 0) if env.hold_reason else controller.step(env.obs())
        _, _, fall, trunc, _ = env.step(
            action, start_pulse=controller.started == env.tick
        )
        if fall or trunc:
            return {
                "case": case["id"],
                "mode": mode,
                "group": case["group"],
                "moving": case["moving"],
                "initial_goal": initial,
                "time_s": float(env.fall_s if fall else env.horizon_s),
                "full60": bool(trunc),
                "latched_low": bool(env.latched_low),
                "pulse_tick": env.pulse_start,
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cases = json.loads(
        gzip.decompress(
            (ROOT / "mjwarp-robust-policy/dev.manifest.json.gz").read_bytes()
        )
    )["cases"]
    jobs = ((c, mode) for c in cases for mode in MODES)
    with (
        args.out.open("x") as stream,
        ProcessPoolExecutor(20, initializer=init) as pool,
    ):
        for r in pool.map(replay, jobs, chunksize=4):
            print(json.dumps(r, allow_nan=False), file=stream, flush=True)
