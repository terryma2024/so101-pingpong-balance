"""Check quasi-static slope at the release footprint against an optimistic wrist envelope."""

import gzip
import json

import mujoco
import numpy as np
from search_single_pulse import ROOT
from wrist_authority import plateau_bounds

from sim.retention_contact import Contact
from sim.retention_env import COUNT
from sim.retention_pulse import PulseEnv


def slope(env, case):
    env.reset(
        seed=case["seed"],
        options=dict(case["options"], contact=Contact(*case["contact"])),
    )
    c, n, right, tip = env.blade_frame()
    xy = env.initial_xy / 1000
    origin = c + right * xy[0] + tip * xy[1] + 0.05 * n
    normal = np.empty(3)
    geom = env.m.geom("tray_relief").id
    distance = mujoco.mj_rayHfield(env.m, env.d, geom, origin, -n, normal)
    if geom not in env.support_ids or not 0 < distance < 0.08 or normal @ n <= 0:
        raise ValueError("expected upper height-field intersection")
    local = env.d.geom_xmat[geom].reshape(3, 3).T @ normal
    start_slope = float(np.rad2deg(np.arccos(np.clip(normal[2], -1, 1))))
    bounds = [
        plateau_bounds(env.start[i], *env.pars[:4, i], lo, hi)
        for i, (lo, hi) in enumerate(zip(env.goal_low, env.goal_high))
    ]
    best_z = -1.0
    for roll in range(bounds[0][0], bounds[0][1] + 1):
        for pitch in range(bounds[1][0], bounds[1][1] + 1):
            env.d.qpos[env.q_adr[[4, 3]]] = env.q0[[4, 3]] + COUNT * (
                np.array([roll, pitch]) - env.start
            )
            mujoco.mj_kinematics(env.m, env.d)
            best_z = max(best_z, env.d.geom_xmat[geom].reshape(3, 3)[2] @ local)
    # Each continuous encoder is within 1/2 count of a grid point on each axis.
    best_lower = max(0.0, float(np.rad2deg(np.arccos(np.clip(best_z, -1, 1)) - COUNT)))
    limit = float(np.rad2deg(np.arctan(env.contact_model.breakaway / env.ball_radius)))
    return {
        "id": case["id"],
        "profile": env.profile,
        "start_slope_deg": start_slope,
        "best_slope_lower_bound_deg": best_lower,
        "single_contact_static_limit_deg": limit,
        "above_static_limit": best_lower > limit,
        "relaxed_counts": np.array(bounds).tolist(),
    }


if __name__ == "__main__":
    cases = json.loads(
        gzip.decompress(
            (ROOT / "mjwarp-robust-policy/dev.manifest.json.gz").read_bytes()
        )
    )["cases"]
    env = PulseEnv()
    try:
        print(
            json.dumps(
                [slope(env, c) for c in cases if c["group"] == "combined"],
                indent=2,
                allow_nan=False,
            )
        )
    finally:
        env.close()
