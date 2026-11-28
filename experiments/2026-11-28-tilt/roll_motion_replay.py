"""Compare the measured ball path with a quasi-static replay of the five encoder angles."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from sim import fan_tray
from sim.env import BalanceEnv, follower_angles
from sim.validate_ball import fixed_tray, tray_at_pose


def replay_trial(path):
    with np.load(path, allow_pickle=False) as z:
        positions = np.vstack((z["q"], z["post_q"]))
        times = np.r_[z["t"], z["post_t"]]
        frames = np.r_[z["frame_s"], z["post_frame_s"]]
        det = np.vstack((z["det"], z["post_det"]))
        zero = z["physical_zero_cm"]/100
        mapped = np.column_stack((det[:, :2], np.ones(len(det)))) @ z["centroid_homography"].T
        observed = (mapped[:, :2]/mapped[:, 2:] + [0, z["centroid_w_offset_cm"]])/100
        fresh = np.r_[True, np.diff(frames)>0] & (det[:, 3]>0)
        deadline = float(z["control_end_s"])
        initial = np.median(observed[fresh & (times < times[0]+.25)], axis=0)
    env = BalanceEnv(tray="fan", wrist_model="my_follower", measured_mount=True, session_center=path)
    try:
        basis, pos, quat = tray_at_pose(env, positions[0])
        model = fixed_tray(env, pos, quat)
        up = []
        for q in positions:
            env.d.qpos[env.q_adr] = follower_angles(q)
            mujoco.mj_forward(env.m, env.d)
            _, n, u, w = env.blade_frame()
            # Express world up (assumed normal at rest) in the moving tray's basis.
            up.append(np.column_stack((u, w, n)).T @ basis[:, 2])
    finally:
        env.close()
    up = np.array(up)
    cases = []
    for moving in (False, True):
        d = mujoco.MjData(model)
        mujoco.mj_forward(model, d)
        center = d.site("tray_fan_center").xpos.copy()
        d.qpos[:3] = center + basis[:, :2] @ initial + basis[:, 2]*(model.geom("ball_geom").size[0]+fan_tray.THICKNESS/2)
        d.qvel[:] = 0.
        rows = []
        edge = None
        for i, t in enumerate(times):
            while d.time + model.opt.timestep <= t:
                local_up = ([np.interp(d.time, times, axis) for axis in up.T]
                            if moving else [0., 0., 1.])
                model.opt.gravity[:] = -9.81*(basis @ local_up)
                mujoco.mj_step(model, d)
            xy = (d.qpos[:3]-center) @ basis[:, :2]
            if np.linalg.norm(xy) >= fan_tray.edge_radius(np.arctan2(xy[1], xy[0])):
                edge = float(t)
                break
            if fresh[i]:
                rows.append((t, *((xy-zero)*1000), *((observed[i]-zero)*1000)))
        points = np.asarray(rows)
        scores = {}
        for label, mask in (("control", points[:, 0] < deadline), ("tail", points[:, 0] >= deadline)):
            if not mask.any():
                continue
            group = points[mask]
            error = group[:, 1:3]-group[:, 3:5]
            scores[label] = dict(frames=len(group), end_s=group[-1, 0],
                                 rmse_mm=float(np.sqrt(np.mean(np.sum(error**2, axis=1)))),
                                 last_sim_mm=group[-1, 1:3].tolist(), last_real_mm=group[-1, 3:5].tolist())
        def first_cross(column):
            idx = np.flatnonzero(points[:,column]*points[0,column] < 0)
            return float(points[idx[0],0]) if len(idx) else None
        cases.append(dict(measured_tilt=moving, projected_edge_s=edge, errors=scores,
                          first_lateral_zero_crossing_sim_s=first_cross(1),
                          first_lateral_zero_crossing_real_s=first_cross(3)))
    return dict(source=path.name, assumptions="Resting ball, zero spin, initially level tray. "
                "MuJoCo fan contact with gravity rotated using five-axis kinematics. "
                "No translation, angular acceleration or flex of the physical assembly. "
                "Ball observations scored at control polling time, on distinct visible frames only.", cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(replay_trial(args.trial), indent=2, allow_nan=False)+"\n")
