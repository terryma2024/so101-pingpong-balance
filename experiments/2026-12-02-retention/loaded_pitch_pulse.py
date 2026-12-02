"""Compare a single recorded loaded pitch pulse on paired MuJoCo development releases."""

import argparse
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sim.eval_retention import cases
from sim.retention_contact import Contact
from sim.retention_env import DATA, RetentionEnv
from sim.retention_feedback import INITIAL, Feedback


def loaded_waveform():
    with np.load(DATA / "nov30-middle-visual-real.npz") as archive:
        goals = archive["pitch_goal"]
        below = np.flatnonzero(goals < 2314)
        assert len(below) == 9 and np.all(np.diff(below) == 1)
        return goals[below[0] : below[-1] + 2].astype(int).tolist()


class LoadedPitchEnv(RetentionEnv):
    goal_low = (2076, 2307)

    def __init__(self, pitch_delay):
        super().__init__()
        self.pitch_delay = pitch_delay

    def reset(self, **kwargs):
        state = super().reset(**kwargs)
        self.previous_pitch = deque([self.goal[1]] * self.pitch_delay)
        return state

    def _wrist_motion(self, new_goal):
        if self.pitch_delay:
            self.previous_pitch.append(new_goal[1])
            new_goal = np.array([new_goal[0], self.previous_pitch.popleft()])
        return super()._wrist_motion(new_goal)


def init(pitch_delay):
    global env, waveform
    env = LoadedPitchEnv(pitch_delay)
    waveform = loaded_waveform()


def rollout(case):
    options = dict(case["options"], contact=Contact(*case["contact"]))
    result = {key: case[key] for key in ("id", "group", "moving", "seed")}
    result["profile"] = options.get("profile")
    result["pitch_delay_ticks"] = env.pitch_delay
    for variant in ("original", "clipped_pulse", "loaded_pulse"):
        obs, _ = env.reset(seed=case["seed"], options=options)
        feedback = Feedback(INITIAL)
        started = None
        samples_below = latched_below = 0
        while True:
            act = np.array(feedback.step(obs))
            pitch = int(env.goal[1])
            request = pitch + int(np.rint(2 * act[1]))
            if (
                variant != "original"
                and started is None
                and request < 2314
                and not env.hold_reason
            ):
                started = env.tick
            offset = env.tick - started if started is not None else len(waveform)
            if offset < len(waveform):
                target = waveform[offset]
                if variant == "clipped_pulse":
                    target = max(2314, target)
            else:
                target = max(2314, request)
            act[1] = np.clip(target - pitch, -2, 2) / 2
            obs, _, fall, timeout, _ = env.step(act)
            samples_below += int(env.goal[1] < 2314)
            latched_below += int(env.goal[1] < 2314 and bool(env.hold_reason))
            if fall or timeout:
                result[variant] = {
                    "s": env.fall_s if fall else options["horizon"],
                    "retained": bool(timeout),
                    "started_s": None if started is None else started / 30,
                    "below_ticks": samples_below,
                    "latched_below_ticks": latched_below,
                    "stop": env.hold_reason,
                }
                break
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--pitch-delay", type=int, choices=(0, 1, 2), default=0)
    args = parser.parse_args()
    with (
        ProcessPoolExecutor(
            args.workers, initializer=init, initargs=(args.pitch_delay,)
        ) as pool,
        args.out.open("x") as stream,
    ):
        for record in pool.map(rollout, cases("dev3", 32, 60, True)):
            print(json.dumps(record, allow_nan=False), file=stream, flush=True)
