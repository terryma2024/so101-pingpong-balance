"""Fit effective launch grade on roll-only data with a stationary baseline; validate on the paired trial."""
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from contact_pose_transfer import grade
from kinematic_replay import prescribed_motion
from sim.env import BalanceEnv, follower_angles

ROOT = Path(__file__).resolve().parent
ROLL = "daylight-roundtrip-real"
PAIRED = "daylight-paired-real"


def trace(name):
    with np.load(ROOT / f"{name}.npz") as data:
        start = float(data["action_start_host_s"])
        motor_t = data["host_s"] - start
        end = motor_t[data["phase"] == "observe"][0]
        wrist_t = data["wrist_host_s"] - start
        xy = data["wrist_silhouette_mm"]
        valid = np.isfinite(xy).all(axis=1)
        initial = np.median(xy[valid & (wrist_t >= -2) & (wrist_t < 0)], axis=0)
        frames = valid & (wrist_t >= .04) & (wrist_t <= end)
        use = (motor_t >= 0) & (motor_t <= end)
        q = np.tile(data["launch_q_deg"], (sum(use), 1))
        for axis, key in ((4, "present"), (3, "pitch_present")):
            enc = data[key][use]
            q[:, axis] += (enc - enc[0]) * 360 / 4095
    return motor_t[use], q, wrist_t[frames] - .04, xy[frames], initial


def predict(name, params):
    resistance, lateral_grade, tip_grade = params
    t, q, obs_t, obs, initial = trace(name)
    initial_grade = np.array([lateral_grade, tip_grade])
    if name == PAIRED:
        initial_grade += grade(q[0]) - grade(trace(ROLL)[1][0])
    # Preserve the measured lack of motion during the three seconds preceding activation.
    cmd_t = np.r_[0., 3. + t]
    joints = np.stack([follower_angles(v) for v in np.vstack([q[0], q])])
    env = BalanceEnv(tray="fan", wrist_model="my_follower", measured_mount=True)
    try:
        if resistance:
            contacts = [env.ball_geom, *env.contact_geoms]
            env.m.geom_condim[contacts] = 6
            env.m.geom_friction[contacts, 2] = env.ball_radius * np.tan(np.radians(resistance))
        times, path, edge = prescribed_motion(env, cmd_t, joints, initial / 1000, initial_grade)
    finally:
        env.close()
    path *= 1000
    drift = np.linalg.norm(path[times <= 3] - initial, axis=1).max()
    if edge is not None or times[-1] < 3. + obs_t[-1]:
        return dict(static_peak_mm=drift, edge_s=edge, rmse_mm=None)
    sampled = np.column_stack([np.interp(3. + obs_t, times, axis) for axis in path.T])
    error = sampled - obs
    return dict(static_peak_mm=drift, edge_s=None, rmse_mm=np.sqrt(np.mean(np.sum(error**2, axis=1))),
                axis_rmse_mm=np.sqrt(np.mean(error**2,axis=0)).tolist(),
                final_prediction_mm=sampled[-1].tolist(), final_observed_mm=obs[-1].tolist())


def fit_case(params):
    return dict(params=params, **predict(ROLL, params))


if __name__ == "__main__":
    cases = list(product((0., .6268, .9564), (-.3, 0., .3), np.arange(-1., .21, .1).round(2)))
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(fit_case, cases))
    admissible = [r for r in rows if r["static_peak_mm"] <= 2 and r["rmse_mm"] is not None]
    selected = min(admissible, key=lambda r: r["rmse_mm"])
    reference = (selected["params"][0], 0., 0.)
    report = dict(fit=ROLL, held_out=PAIRED, parameter_order=["effective_rolling_deg", "lateral_grade_deg",
                  "tip_grade_deg"], sign_reference="contact_pose_transfer.grade", n_grid=len(rows),
                  n_static_and_full=len(admissible), chosen=selected, validation=predict(PAIRED, selected["params"]),
                  zero_grade_fit=predict(ROLL, reference), zero_grade_validation=predict(PAIRED, reference))
    print(json.dumps(report, indent=2,allow_nan=False))
    (ROOT/"daylight-grade-transfer.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
