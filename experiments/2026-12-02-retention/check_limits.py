"""Exercise per-tick target limits, late/missing vision and latch behavior under saturated commands."""

import json

import numpy as np

from sim.eval_retention import cases
from sim.retention_contact import Contact
from sim.retention_env import RetentionEnv


def verify():
    env = RetentionEnv()
    nsteps = latched = 0
    max_increment = np.zeros(2)
    min_goal = np.full(2, np.inf)
    max_goal = np.full(2, -np.inf)
    stop_reasons = {}
    try:
        for index, case in enumerate(cases("dev2", 16, 3.0, True)):
            opt = dict(case["options"], contact=Contact(*case["contact"]))
            if index % 5 == 0:
                opt["occlusion"] = (0.4, 0.7)
            env.reset(seed=case["seed"], options=opt)
            rng = np.random.default_rng(case["seed"])
            direction = rng.choice([-1.0, 1.0], 2)
            old = env.goal.copy()
            while True:
                stopped = env.hold_reason is not None
                if env.tick % 12 == 0:
                    direction = rng.choice([-1.0, 1.0], 2)
                obs, _, fell, timeout, _ = env.step(direction * 2)
                delta = abs(env.goal - old)
                assert (
                    np.all(delta <= 2)
                    and np.all(env.goal >= [2076, 2314])
                    and np.all(env.goal <= [2106, 2354])
                )
                assert not stopped or np.all(delta == 0)
                assert (
                    np.isfinite(obs).all()
                    and np.isfinite(env.d.qpos).all()
                    and not np.any(env.d.warning.number)
                )
                max_increment = np.maximum(max_increment, delta)
                min_goal = np.minimum(min_goal, env.goal)
                max_goal = np.maximum(max_goal, env.goal)
                old = env.goal.copy()
                nsteps += 1
                latched += int(stopped)
                if fell or timeout:
                    break
            reason = env.hold_reason or "none"
            stop_reasons[reason] = stop_reasons.get(reason, 0) + 1
    finally:
        env.close()
    return {
        "releases": index + 1,
        "control_ticks": nsteps,
        "ticks_starting_latched": latched,
        "maximum_target_delta_counts": max_increment.tolist(),
        "min_target_counts": min_goal.tolist(),
        "max_target_counts": max_goal.tolist(),
        "stop_reasons": stop_reasons,
        "mujoco_warnings": 0,
        "latched_target_changes": 0,
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
