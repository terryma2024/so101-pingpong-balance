"""Replay the measured joint trajectory with the ball in world coordinates."""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

from sim.env import BalanceEnv, follower_angles
from sim.fan_tray import edge_radius


def prescribed_motion(env, t, q, init, initial_grade_deg=None, *, rolling_velocity=None):
    """Prescribe measured angles in radians with initial ball coordinates in meters and optional initial tray grade."""
    env.reset(seed=0, options={"initial_q": q[0], "hold_target": q[0]})
    m, d = env.m, env.d
    center, n, u, w = env.blade_frame()
    d.qpos[env.ball_qadr : env.ball_qadr + 3] = (
        center + n * (env.half_thickness + env.ball_radius) + u * init[0] + w * init[1]
    )
    d.qvel[:] = 0
    # Prescribe both angles and velocities at each solver step. Large joint
    # armature suppresses feedback of contact or actuation onto the given arm path.
    m.dof_armature[env.v_adr] = 1e5
    up = n
    if initial_grade_deg is not None:
        slope = np.tan(np.radians(initial_grade_deg))
        up = n + slope[0] * u + slope[1] * w
        up = up / np.linalg.norm(up)
    m.opt.gravity[:] = -9.81 * up
    dt = m.opt.timestep
    grid = np.arange(int(np.ceil(t[-1] / dt)) + 2) * dt
    angle = np.stack([np.interp(grid, t, col) for col in q.T], axis=1)
    vel = np.diff(angle, axis=0) / dt
    if rolling_velocity is not None:
        # The measured velocity is relative to the moving face. Include the
        # tray point velocity at ball-centre height and assume rolling contact.
        jac_pos = np.zeros((3, m.nv))
        jac_rot = np.zeros_like(jac_pos)
        ball_xyz = d.qpos[env.ball_qadr:env.ball_qadr+3].copy()
        mujoco.mj_jac(m, d, jac_pos, jac_rot, ball_xyz, env.grip_body)
        relative = u * rolling_velocity[0] + w * rolling_velocity[1]
        ball_v = env.ball_vadr
        d.qvel[ball_v:ball_v+3] = jac_pos[:, env.v_adr] @ vel[0] + relative
        # reset() sets the ball quaternion to identity.
        d.qvel[ball_v+3:ball_v+6] = jac_rot[:, env.v_adr] @ vel[0] + np.cross(n, relative)/env.ball_radius
    pred = []
    edge = None
    for k in range(len(vel)):
        d.qpos[env.q_adr] = angle[k]
        d.qvel[env.v_adr] = vel[k]
        mujoco.mj_forward(m, d)
        c, n, u, w = env.blade_frame()
        rel = d.qpos[env.ball_qadr : env.ball_qadr + 3] - c
        xy = rel @ np.stack([u, w]).T
        pred.append(xy)
        if np.linalg.norm(xy) > edge_radius(np.arctan2(xy[1], xy[0])):
            edge = grid[k]
            break
        mujoco.mj_step(m, d)
    grid = grid[: len(pred)]
    pred = np.array(pred)
    return grid, pred, edge


def replay(path, stationary=False):
    with np.load(path) as z:
        t = np.r_[z["t"], z.get("post_t", z["t"][:0])]
        q = np.concatenate([z["q"], z.get("post_q", z["q"][:0])])
        stamp = np.r_[z["frame_s"], z.get("post_frame_s", z["frame_s"][:0])]
        det = np.concatenate([z["det"], z.get("post_det", z["det"][:0])])
        uv = np.c_[det[:, :2], np.ones(len(t))] @ z["centroid_homography"].T
        observed = (uv[:, :2] / uv[:, 2:] + [0, z["centroid_w_offset_cm"]]) / 100
        take = (det[:, 3] > 0) & np.r_[True, np.diff(stamp) > 0]
        zero = z["physical_zero_cm"] / 100
        deadline = float(z["control_end_s"])
    env = BalanceEnv(tray="fan", wrist_model="my_follower", measured_mount=True, session_center=path)
    try:
        q = np.stack([follower_angles(v) for v in q])
        if stationary:
            q[:] = q[0]
        init = np.median(observed[take & (t < t[0] + 0.25)], axis=0)
        grid, pred, edge = prescribed_motion(env, t, q, init)
        idx = take & (t <= grid[-1]) & (t < deadline)
        aligned = np.stack([np.interp(t[idx], grid, col) for col in pred.T], axis=1)
        err = (aligned - observed[idx]) * 1000
        return {
            "static": stationary,
            "n": int(sum(idx)),
            "control_rmse_mm": float(np.sqrt(np.mean(np.sum(err * err, axis=1)))),
            "final_at_s": t[idx][-1],
            "final_pred_mm": ((aligned[-1] - zero) * 1000).tolist(),
            "measured_mm": ((observed[idx][-1] - zero) * 1000).tolist(),
            "forecast_edge_s": edge,
        }
    finally:
        env.close()


if __name__ == "__main__":
    path = Path(sys.argv[1])
    res = [replay(path, x) for x in [True, False]]
    print(json.dumps(res, indent=2))
