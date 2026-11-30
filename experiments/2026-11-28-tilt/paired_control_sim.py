"""Run the left-placement controller against a moving fan and a delayed ball observation."""
import argparse
from collections import deque
import json
from pathlib import Path

import mujoco
import numpy as np

from sim.fan_tray import BALL_STOP_RADIUS_MM

from center_predictive_control import CenterPredictiveCatch
from center_step_control import CenterServoFeedback, CenterStep
from left_paired_control import LeftPairedControl, TwoWristPreview, limited_goals
from servo_brake_transfer import step
from sim.env import BalanceEnv, follower_angles

ROOT = Path(__file__).resolve().parent
DT = 1/30
RAD_PER_COUNT = 2*np.pi/4095


def episode(resistance, grade_deg, active, preview=None, initial_mm=(-14., 7.), roll_grade=0.,
            *, center_step=None, roll_servo=None, center_feedback=None, predictive=None):
    servo = json.loads((ROOT/"servo-brake-transfer.json").read_text())
    parameters = np.array([servo[k]["parameter"] for k in ("roll", "pitch")]).T
    xy0 = np.array(initial_mm)
    center_launch = any(settings is not None for settings in (center_step, center_feedback, predictive))
    if not center_launch:
        with np.load(ROOT/"left-catch-real.npz") as z:
            q0 = z["launch_q_deg"].copy()
            q0[4] += (2092 - z["launch_raw"])*360/4095
        launch = np.array([2092, 2373])
        goals = np.array([2097, 2353])
        policy = (LeftPairedControl(xy0, -.04, *launch) if preview is None
                  else TwoWristPreview(xy0, -.04, *launch, *preview))
    else:
        with np.load(ROOT/"center-step-real.npz") as z:
            q0 = z["launch_q_deg"].copy()
            launch = np.array([z["launch_raw"], z["pitch_present"][0]], dtype=int)
            goals = np.array([z["goal"][0], z["pitch_goal"][0]], dtype=int)
        if predictive is not None:
            policy = CenterPredictiveCatch(xy0, -.04, launch[0], goals[1], *predictive)
        elif center_feedback is None:
            policy = CenterStep(xy0, -.04, launch[0], goals[1], *center_step)
        else:
            policy = CenterServoFeedback(xy0, -.04, launch[0], goals[1], *center_feedback)
    if roll_servo is not None:
        parameters[:, 0] = roll_servo
    q0 = follower_angles(q0)
    enc = launch.astype(float)
    plateau = enc.copy()
    env = BalanceEnv(tray="fan", wrist_model="my_follower", measured_mount=True)
    try:
        env.reset(seed=0, options={"initial_q": q0, "hold_target": q0})
        m, d = env.m, env.d
        m.dof_armature[env.v_adr] = 1e5
        c, n, u, w = env.blade_frame()
        up = n + w*np.tan(np.radians(grade_deg)) + u*np.tan(np.radians(roll_grade))
        m.opt.gravity[:] = -9.81 * up / np.linalg.norm(up)
        if resistance is not None:
            contacts = [env.ball_geom, *env.contact_geoms]
            m.geom_condim[contacts] = 6
            m.geom_friction[contacts, 2] = env.ball_radius*np.tan(np.radians(resistance))
        d.qpos[env.ball_qadr:env.ball_qadr+3] = c+n*(env.half_thickness+env.ball_radius)+(xy0[0]*u+xy0[1]*w)/1000
        d.qvel[:] = 0
        substeps = round(DT/m.opt.timestep)
        history = deque([(-.1, xy0.copy())], maxlen=8)
        path = []
        seen, frame = xy0.copy(), -.04
        for i in range(312):
            now = i*DT
            mujoco.mj_forward(m, d)
            xy = np.array(env.ball_in_blade()[:2])*1000
            path.append(xy)
            history.append((now, xy.copy()))
            if i % 2 == 0:
                before = [s for s in history if s[0] <= now-.04]
                # Interpolate the actual position at exposure, then hold it between frames.
                lo, hi = before[-1], next(s for s in history if s[0] >= now-.04)
                fraction = (now-.04-lo[0]) / (hi[0]-lo[0]) if hi[0] != lo[0] else 0.
                seen, frame = lo[1] + fraction*(hi[1]-lo[1]), now
            if np.linalg.norm(seen) >= BALL_STOP_RADIUS_MM:
                break
            if active:
                measured = np.rint(enc).astype(int)
                goals = limited_goals(policy, now, seen, frame, measured, goals)
            future, plateau = step(enc, plateau, goals, DT, parameters)
            for k in range(substeps):
                q = q0.copy()
                q[[4, 3]] += (enc + k/substeps*(future-enc)-launch)*RAD_PER_COUNT
                d.qpos[env.q_adr] = q
                d.qvel[env.v_adr] = 0
                d.qvel[env.v_adr[[4, 3]]] = (future-enc)*RAD_PER_COUNT/DT
                mujoco.mj_step(m, d)
            enc = future
        path = np.array(path)
        r = np.linalg.norm(path, axis=1)
        speed = np.linalg.norm(np.diff(path,axis=0), axis=1)/DT
        terminal_radius, terminal_speed = float(r[-60:].max()), float(speed[-60:].max())
        full = len(path)==312 and np.linalg.norm(seen)<BALL_STOP_RADIUS_MM
        step_result = {} if not center_launch else dict(max_right_displacement_mm=float(path[:,0].max()-xy0[0]))
        return dict(**step_result, seconds_until_stop=10.4 if full else now, start_mm=xy0.tolist(),
                    closest_radius_mm=float(r.min()), final_mm=path[-1].tolist(),
                    tail_peak_radius_mm=terminal_radius, tail_peak_speed_mm_s=terminal_speed,
                    passed=bool(full and terminal_radius<=6 and terminal_speed<3))
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads((ROOT/"contact-pose-transfer.json").read_text())
    static, drag = reference["common_encoder_reference"]["uniform"]["parameter"][:2]
    rows = [dict(resistance_deg=res, tip_grade_deg=grade, active=active, **episode(res,grade,active))
            for res in (drag,static) for grade in (-.25,0.,.25) for active in (False, True)]
    report = dict(conditions="One left placement at rest. Moving rigid fan with the identified asymmetric two-wrist servo model. Position sampled at 15 Hz with a 40 ms delay. Observation is the simulated ball position. Six contact/grade scenarios, each with a passive control.", cases=rows)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
