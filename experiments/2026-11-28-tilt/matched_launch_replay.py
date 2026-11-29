"""Cross the two measured launch trajectories and release positions in MuJoCo."""

import json
from itertools import product

import numpy as np

from daylight_grade_transfer import trace, ROOT
from kinematic_replay import prescribed_motion
from sim.env import BalanceEnv, follower_angles

NAMES = ("daylight-paired-real", "advanced-preload-real")
END = 1.0  # Both pitch encoders still at launch value. Time is estimated exposure time.


def replay(arm, initial, resistance):
    t, q = arm[:2]
    keep = t <= END
    times = np.r_[0., 3. + t[keep], 3. + END]
    end_q = np.array([np.interp(END, t, axis) for axis in q.T])
    angles = np.stack([follower_angles(pose) for pose in np.vstack([q[0], q[keep], end_q])])
    env = BalanceEnv(tray="fan", wrist_model="my_follower", measured_mount=True)
    try:
        if resistance:
            contacts = [env.ball_geom, *env.contact_geoms]
            env.m.geom_condim[contacts] = 6
            env.m.geom_friction[contacts, 2] = env.ball_radius * np.tan(np.radians(resistance))
        # Zero initial grade is shared across these five-axis-matched releases.
        clock, xy, edge = prescribed_motion(env, times, angles, initial / 1000, [0., 0.])
    finally:
        env.close()
    xy = xy * 1000
    static = clock <= 3.
    pos0 = xy[static][-1]
    active = (clock > 3.) & (clock <= 3. + END)
    return dict(
        static_drift_mm=float(np.max(np.linalg.norm(xy[static] - initial, axis=1))),
        active_peak_mm=float(np.max(np.linalg.norm(xy[active] - pos0, axis=1))),
        edge_s=edge,
    )


if __name__ == "__main__":
    traces = {n: trace(n) for n in NAMES}
    measured = {}
    for n, (_, _, obs_time, obs, initial) in traces.items():
        use = (obs_time >= 0) & (obs_time <= END)
        measured[n] = float(np.max(np.linalg.norm(obs[use] - initial, axis=1)))
    rows = []
    for arm, position, resistance in product(NAMES, NAMES, (0., .6268, .9564)):
        rows.append(dict(arm=arm, release=position, resistance_deg=resistance,
                         **replay(traces[arm], traces[position][-1], resistance)))
    print(json.dumps(dict(end_s=END, real_peak_mm=measured, crossed_cases=rows,
                          assumptions="Horizontal launch in both cases; initially stationary ball and 3 s fixed arm before prescribed motion. Uniform rolling friction. The swapped trials are simulations."),
                     indent=2, allow_nan=False))
