"""Use the measured diametral heights and empty-tray servo response to forecast ball motion."""
from pathlib import Path
import json

import numpy as np

from contact_pose_transfer import grade
from kinematic_replay import prescribed_motion
from sim.env import BalanceEnv, follower_angles

ROOT = Path(__file__).resolve().parent


def simulate(times, poses, initial_grade, resistance):
    angles = np.stack([follower_angles(q) for q in poses])
    env = BalanceEnv(tray="fan", wrist_model="my_follower", measured_mount=True)
    try:
        if resistance:
            ids = [env.ball_geom, *env.contact_geoms]
            env.m.geom_condim[ids] = 6
            env.m.geom_friction[ids, 2] = env.ball_radius * np.tan(np.radians(resistance))
        t, xy, edge = prescribed_motion(env, times, angles, np.zeros(2), initial_grade)
    finally:
        env.close()
    xy *= 1000
    cross = np.flatnonzero(np.linalg.norm(xy, axis=1) >= 3)
    return dict(resistance_deg=resistance, first_3mm_s=float(t[cross[0]]) if len(cross) else None,
                half_second_mm=[np.interp(.5, t, c) for c in xy.T] if t[-1]>=.5 else None,
                edge_s=edge)


def run():
    with np.load(ROOT / "nov30-height-correction.npz") as a:
        handle, tip, left, right = a["height_handle_tip_left_right_mm"]
        slopes = np.degrees(np.arctan2([right-left, tip-handle], a["span_mm"]))
        base, lift = a["base_deg"], a["lift_deg"]
        lifted = slopes + grade(lift) - grade(base)
        rows = []
        for name, pose, slope in (("before", base, slopes), ("after", lift, lifted)):
            times = np.array([0., 2.])
            rows.append(dict(case=name, sequence=None, grade_deg=slope.tolist(),
                             models=[simulate(times, [pose, pose], slope, r) for r in (0., .6268, .9564)]))
        for seq in (1, 2, 3):
            take = (a["sequence"] == seq) & np.isin(a["phase"], ["drive", "restore"])
            t = a["t"][take]; enc = a["encoder"][take]; q = np.tile(lift, (len(t), 1))
            q[:, 4] += (enc - enc[0]) * 360/4095
            rows.append(dict(case="pulse_from_rest", sequence=seq, grade_deg=lifted.tolist(),
                             models=[simulate(t-t[0], q, lifted, r) for r in (0., .6268, .9564)]))
    return dict(assumptions="Treat table as level, full-span slopes as uniform at center, ball initially "
                "at rest. Infer lift from measured joint change. Nominal pulse starts at the center from "
                "rest at t=0; conditional on attaining a prior stable release. No manual impulse or fitting.",
                signed_axes=["right", "tip"], cases=rows)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
