"""Simulation-only paired test of the additional seven pitch counts seen in an empty-fan capture."""

import json
from concurrent.futures import ProcessPoolExecutor

from sim.eval_retention import cases
from sim.retention_contact import Contact
from sim.retention_env import RetentionEnv
from sim.retention_feedback import INITIAL, Feedback


class EmptySweepRange(RetentionEnv):
    goal_low = (2076, 2307)


def init():
    global envs
    envs = [RetentionEnv(), EmptySweepRange()]


def compare(case):
    opts = dict(case["options"], contact=Contact(*case["contact"]))
    row = {
        "id": case["id"],
        "group": case["group"],
        "moving": case["moving"],
        "profile": opts.get("profile"),
    }
    for key, env in zip(("qualified", "empty_sweep"), envs, strict=True):
        controller = Feedback(INITIAL)
        obs, _ = env.reset(seed=case["seed"], options=opts)
        minimum = int(env.goal[1])
        low_count = float(env.enc[1])
        while True:
            action = (0.0, 0.0) if env.hold_reason else controller.step(obs)
            obs, _, fall, timeout, _ = env.step(action)
            minimum = min(minimum, int(env.goal[1]))
            low_count = min(low_count, float(env.enc[1]))
            if fall or timeout:
                break
        row[key] = {
            "s": env.fall_s if fall else opts["horizon"],
            "retained": bool(timeout),
            "minimum_pitch_goal": minimum,
            "minimum_encoder_delta": low_count - env.start[1],
        }
    return row


if __name__ == "__main__":
    releases = list(cases("dev3", 32, 60, True))
    with ProcessPoolExecutor(6, initializer=init) as pool:
        result = list(pool.map(compare, releases))
    for row in result:
        print(json.dumps(row, allow_nan=False))
