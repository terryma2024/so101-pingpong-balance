"""Bound encoder travel attainable with any command history in the qualified hysteresis model."""

import json

import numpy as np

from sim.eval_retention import cases
from sim.retention_env import COUNT, RetentionEnv
from sim.retention_surface import measured_profile, surface_height


def plateau_bounds(start, positive, negative, up_residual, down_residual, low, high):
    goals = np.arange(low, high + 1)
    states = {int(start)}
    while True:
        successors = set(states)
        for p in states:
            successors.update(goals[goals - p >= positive] - int(up_residual))
            successors.update(goals[goals - p <= -negative] + int(down_residual))
        if states == successors:
            return np.array([min(states), max(states)])
        states = successors


def height(env, xy):
    z = surface_height(*xy, *env.shape)
    if env.profile:
        z += (
            env.profile_scale
            * measured_profile(env.profile, xy[0] * env.flip, xy[1])[1]
        )
    return z


def main():
    env = RetentionEnv()
    rows = []
    try:
        for case in cases("dev", 8, 60, True):
            env.reset(seed=case["seed"], options=case["options"])
            bounds = [
                plateau_bounds(env.start[i], *env.pars[:4, i], lo, hi)
                for i, (lo, hi) in enumerate(((2076, 2106), (2314, 2354)))
            ]
            q = env.initial_xy * 0.001
            eps = np.eye(2) * 0.00005
            gradient = np.array(
                [(height(env, q + d) - height(env, q - d)) / 0.0001 for d in eps]
            )
            slope = np.rad2deg(np.arctan(gradient + np.tan(np.deg2rad(env.grade))))
            roll, pitch = np.rad2deg((np.stack(bounds) - env.start[:, None]) * COUNT)
            rows.append(
                {
                    "case": case["id"],
                    "group": case["group"],
                    "moving": case["moving"],
                    "local_slope_deg": slope.tolist(),
                    "encoder_roll_delta_deg": roll.tolist(),
                    "encoder_pitch_delta_deg": pitch.tolist(),
                    "roll_counts": bounds[0].tolist(),
                    "pitch_counts": bounds[1].tolist(),
                    "start_counts": env.start.tolist(),
                }
            )
    finally:
        env.close()
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
