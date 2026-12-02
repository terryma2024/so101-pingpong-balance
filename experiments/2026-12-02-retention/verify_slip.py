"""Measure contact-point slip and translational deceleration separately in matched MuJoCo rollouts."""

import itertools
import json

import mujoco
import numpy as np

from sim.retention_contact import Contact
from sim.retention_env import RetentionEnv


def measure(env, sliding, rolling, spin):
    env.reset(
        seed=113,
        options={
            "group": "nominal",
            "contact": Contact(sliding, rolling, 0.0008),
            "start_mm": [0.0, 0.0],
            "velocity_mm_s": [60.0, 0.0],
            "spin_ratio": spin,
            "grade_deg": [0.0, 0.0],
            "horizon": 1.0,
        },
    )
    reports = []
    for tick in range(31):
        c, n, u, w = env.blade_frame()
        ball = env.d.xpos[env.ball_body]
        body_twist, site_twist = np.empty(6), np.empty(6)
        mujoco.mj_objectVelocity(
            env.m, env.d, mujoco.mjtObj.mjOBJ_BODY, env.ball_body, body_twist, 0
        )
        mujoco.mj_objectVelocity(
            env.m, env.d, mujoco.mjtObj.mjOBJ_SITE, env.face_site, site_twist, 0
        )
        arm = -env.ball_radius * n
        slip = (
            body_twist[3:]
            + np.cross(body_twist[:3], arm)
            - site_twist[3:]
            - np.cross(site_twist[:3], ball + arm - c)
        )
        reports.append(
            {
                "time_s": tick / 30,
                "right_mm": 1000 * float((ball - c) @ u),
                "speed_mm_s": 1000
                * float(np.hypot(body_twist[3:] @ u, body_twist[3:] @ w)),
                "slip_mm_s": 1000 * float(np.hypot(slip @ u, slip @ w)),
            }
        )
        if tick < 30:
            env.step([0.0, 0.0])
    return {
        "sliding": sliding,
        "rolling_m": rolling,
        "spin_ratio": spin,
        "trace": reports,
    }


if __name__ == "__main__":
    env = RetentionEnv()
    try:
        rows = [
            measure(env, *args)
            for args in itertools.product((0.04, 0.16), (0.00030, 0.00040), (0.0, 1.0))
        ]
        print(json.dumps(rows, indent=2, allow_nan=False))
    finally:
        env.close()
