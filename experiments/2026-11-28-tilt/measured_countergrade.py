"""Use two-axis empty-tray encoders in a paired MuJoCo replay of the rolling release."""
import json
from pathlib import Path
import sys

import numpy as np

from direct_return_screen import DEG, ROOT, tray_grade
from kinematic_replay import prescribed_motion
from sim.env import BalanceEnv, follower_angles


def trajectory(q, t, raw, pitch):
    angles = np.tile(q, (len(t), 1))
    angles[:, 4] += (raw-raw[0])*DEG
    angles[:, 3] += (pitch-pitch[0])*DEG
    return angles


def predict(env, grid, angles, xy0, start):
    mask = grid >= start
    pose = angles[mask]
    q = np.stack([follower_angles(row) for row in pose])
    clock, xy, edge = prescribed_motion(env, grid[mask] - grid[mask][0], q, xy0/1000, tray_grade(pose[0]))
    if edge is not None:
        return None
    return np.column_stack([np.interp(grid[mask]-grid[mask][0], clock, v) for v in xy.T])*1000


def evaluate(file):
    with np.load(ROOT / "nov30-direct-extended-real.npz") as z:
        start = float(z["action_start_host_s"])
        mt = z["host_s"]-start
        phase = ~np.isin(z["phase"], ["baseline", "observe"])
        ft = z["frame_host_s"]-start
        use = np.r_[True, np.diff(ft)>0] & phase & np.isfinite(z["xy_mm"]).all(axis=1)
        ft, xy = ft[use], z["xy_mm"][use]
        grid = np.arange(0., ft[-1], 1/120)
        original = trajectory(z["matched_empty_q_deg"], grid, np.interp(grid, mt, z["present"]),
                              np.interp(grid, mt, z["pitch_present"]))
    with np.load(ROOT / "nov30-short-boost-real.npz") as z:
        center = np.median(z["xy_mm"][z["phase"]=="baseline"], axis=0)
    measured = np.column_stack([np.interp(grid, ft, v) for v in xy.T]) - center
    variants = []
    with np.load(file) as z:
        for seq in np.unique(z["sequence"]):
            m = z["sequence"] == seq
            ts = z["t"][m]
            variants.append(trajectory(z["start_pose"][seq], grid, np.interp(grid, ts, z["present"][m]),
                                       np.interp(grid, ts, z["pitch_present"][m])))
    cases = []
    for resistance in (0., .6268, .9564):
        env = BalanceEnv(tray="fan", wrist_model="my_follower", measured_mount=True)
        try:
            if resistance:
                ids = [env.ball_geom, *env.contact_geoms]
                env.m.geom_condim[ids] = 6
                env.m.geom_friction[ids,2] = env.ball_radius * np.tan(np.radians(resistance))
            for onset in (.35,.50):
                mask = grid >= onset
                xy0 = measured[mask][0]
                baseline = predict(env, grid, original, xy0, onset)
                for seq, pose in enumerate(variants):
                    replacement = predict(env, grid, pose, xy0, onset)
                    row = dict(sequence=seq, resistance_deg=resistance, onset_s=onset)
                    if baseline is None or replacement is None:
                        cases.append(dict(row, exited=True))
                        continue
                    path = measured[mask] + replacement-baseline
                    tail = grid[mask] >= grid[-1]-.20
                    velocity = np.polyfit(grid[mask][tail], path[tail], 1)[0]
                    cases.append(dict(row, end_xy_mm=path[-1].tolist(),
                                      radius_mm=float(np.linalg.norm(path[-1])), speed_mm_s=float(np.linalg.norm(velocity)),
                                      peak_mm=float(np.linalg.norm(path, axis=1).max())))
        finally:
            env.close()
    return dict(assumptions="Same observed breakaway and disturbances. Replace only the real wrist trajectory "
                "and starting grade by a measured two-axis trajectory; static threshold and camera feedback "
                "are not resimulated. Compare to the last pre-guard wrist frame; no settling claim.",
                end_s=float(grid[-1]), observed_end_xy_mm=measured[-1].tolist(), cases=cases)


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(sys.argv[1])), indent=2, allow_nan=False))
