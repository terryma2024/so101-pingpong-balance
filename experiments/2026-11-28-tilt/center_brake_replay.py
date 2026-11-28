"""Drive the center-placement MuJoCo replay with three independently measured roll reversals."""

import json

import numpy as np
from kinematic_replay import prescribed_motion
from rigid_wrist_replay import ROOT

from sim.env import BalanceEnv, follower_angles


def simulate(q0, initial_mm, t, counts, resistance):
    angles = np.tile(q0, (len(t), 1))
    angles[:, 4] += (counts - counts[0]) * 360 / 4095
    env = BalanceEnv(tray="fan", wrist_model="my_follower", measured_mount=True)
    try:
        if resistance is not None:
            contacts = [env.ball_geom, *env.contact_geoms]
            env.m.geom_condim[contacts] = 6
            env.m.geom_friction[contacts, 2] = env.ball_radius * np.tan(np.radians(resistance))
        grid, xy, edge = prescribed_motion(
            env, t, np.array([follower_angles(q) for q in angles]), initial_mm / 1000
        )
    finally:
        env.close()
    xy = xy * 1000
    return dict(
        rightward_change_at_093_s_mm=float(np.interp(0.93, grid, xy[:, 0]) - initial_mm[0]),
        peak_rightward_change_mm=float(xy[:, 0].max() - initial_mm[0]),
        last_s=float(grid[-1]),
        final_mm=xy[-1].tolist(),
        edge_time_s=edge,
    )


def compare():
    with np.load(ROOT / "center-step-real.npz") as z:
        q0 = z["launch_q_deg"]
        t = z["wrist_host_s"] - z["action_start_host_s"]
        initial = np.nanmedian(z["wrist_silhouette_mm"][(t < 0) & (t > -2)], axis=0)
    rows = []
    with np.load(ROOT / "center-brake-empty.npz") as bench:
        for k in (1, 2, 3):
            keep = (bench["sequence"] == k) & np.isin(bench["phase"], ["drive", "brake", "return"])
            t, counts, phase = (bench[key][keep] for key in ("t", "present", "phase"))
            brake = phase == "brake"
            reverse = t[brake & (np.diff(counts, prepend=counts[0]) > 0)][0]
            rows.append(
                dict(
                    seq=k,
                    first_brake_tick_s=float(t[brake][0]),
                    first_reverse_s=float(reverse),
                    encoder_start_min_max_final=[
                        int(x) for x in (counts[0], counts.min(), counts.max(), counts[-1])
                    ],
                    replay={
                        str(r): simulate(q0, initial, t - t[0], counts, r) for r in (None, 0.6268, 0.9564)
                    },
                )
            )
        pitch_difference = float(sum((bench["home_deg"] - q0)[1:4]))
    return dict(
        assumptions="Empty-tray measurements start with roll goal 2073 and encoder 2080. Replay substitutes only relative roll at the loaded center-start pose. Ball starts at rest on an initially level fan. No ball was present for these three encoder histories.",
        bench_pitch_sum_difference_deg=pitch_difference,
        cases=rows,
    )


if __name__ == "__main__":
    (ROOT / "center-brake-empty.json").write_text(json.dumps(compare(), indent=2, allow_nan=False) + "\n")
