"""Replay a my_follower tilt-feedback trial on the simulated fan and camera."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from hardware.run_real import TiltFeedbackLoop, centroid_position
from sim.env import BalanceEnv
from sim.validate_ball import fixed_tray, replay
from sim.validate_follower import detector_image


# Empty-tray wrist roll, Nov 27. The first +23/-23 count steps from a
# 4.351648° register settled at 5.758242° / 2.857143°, respectively.
# Relative encoder limits came from those plateaus, before the ball trials.
ROLL_LIMITS_DEG = np.array([-7, 6]) * 360 / 4095


def score_roll(log):
    """Replay the recorded commands independently of the simulated ball."""
    roll = log["joint_names"].tolist().index("wrist_roll")
    start = log["home_deg"][roll]
    hold = log["hold_goal_deg"][roll]
    actual = log["q"][:, roll]
    results = {}
    for name, band in [("relative", np.array([-.53, .53]) + start - hold),
                       ("encoder_start", ROLL_LIMITS_DEG)]:
        model = start
        predicted = []
        for i, goal in enumerate(hold + log["tgt"][:, roll]):
            # Present_Position is read before sending this tick's target.
            predicted.append(model)
            if i and not log["mode"][i-1] and log["t"][i] <= log["last_command_s"]:
                model = np.clip(model, *(goal + band))
        results[name] = dict(rmse_deg=np.sqrt(np.mean(np.square(actual - predicted))),
                             span_deg=np.ptp(predicted))
    return dict(measured_span_deg=np.ptp(actual), **results)


def episode(env, observed, full_bias, feedback, encoder_start=False, fixed_pose=False):
    env.reset(seed=0)
    c, n, u, w = env.blade_frame()
    env.m.opt.gravity[:] = -env.gravity_strength*n
    if fixed_pose:
        body = env.d.body("tray_paddle")
        model = fixed_tray(env, body.xpos.copy(), body.xquat.copy())
        basis = np.column_stack((u, w, n))
        origin = observed["zero_cm"] / 100
        start = origin + observed["xy_mm"][0] / 1000
        times = observed["times"]
        pred, edge = replay(model, basis, n, times-times[0], start, np.zeros(2))
        xy = (pred-origin)*1000
        valid = np.isfinite(xy).all(axis=1) & np.isfinite(observed["xy_mm"]).all(axis=1)
        error = xy[valid] - observed["xy_mm"][valid]
        return dict(reason="tray edge" if edge is not None else "end of observed controls",
                    seconds=times[0]+edge if edge is not None else times[-1],
                    last_xy_mm=xy[valid][-1].tolist(), paired_rmse_mm=np.sqrt(np.mean(np.sum(error**2, axis=1))))
    ball = env.d.qpos[env.ball_qadr:env.ball_qadr+3]
    ref = observed["zero_cm"] / 100
    # The archived mark is expressed in calibrated tray coordinates.
    ball[:] = c + (env.ball_radius+env.half_thickness)*n + ref[0]*u + ref[1]*w
    env.d.qvel[env.ball_vadr:env.ball_vadr+6] = 0
    mujoco.mj_forward(env.m, env.d)
    h, off = observed["homography"], observed["offset"]
    reference = centroid_position(detector_image(env._render()), h) + [0., off]
    if not np.isfinite(reference).all():
        raise ValueError("simulated marked center is invisible")
    p = observed["xy_mm"][0] / 1000
    ball[:] += p[0]*u + p[1]*w
    mujoco.mj_forward(env.m, env.d)
    if full_bias:
        aids = env.act_ids
        env.m.actuator_biasprm[aids, 0] = (env.d.qfrc_bias[env.v_adr] - env.d.qfrc_passive[env.v_adr]
                                         + env.m.actuator_gainprm[aids, 0]*(env.home_q-env.session_hold))
    loop = TiltFeedbackLoop(h, off, reference, SimpleNamespace(max_ball=2., max_dev=2.),
                            np.radians(observed["neutral_delta"]))
    applied = np.zeros(5)
    last_frame = None
    errors = []
    times = observed["times"]
    for i, t in enumerate(times):
        stamp = observed["frames"][i]
        # Host receipt is a proxy for exposure. Render at the corresponding past substep.
        if stamp != last_frame:
            while env.d.time + env.m.opt.timestep <= stamp:
                mujoco.mj_step(env.m, env.d)
            mujoco.mj_forward(env.m, env.d)
            det = detector_image(env._render())
            last_frame = stamp
        while env.d.time + env.m.opt.timestep <= t:
            mujoco.mj_step(env.m, env.d)
        mujoco.mj_forward(env.m, env.d)
        xy = 1000*(np.array(env.ball_in_blade()[:2])-ref)
        if np.isfinite(observed["xy_mm"][i]).all():
            errors.append(np.linalg.norm(xy-observed["xy_mm"][i]))
        if np.linalg.norm(xy) > 100:
            return dict(reason="tray edge", seconds=t, last_xy_mm=xy.tolist(),
                        paired_rmse_mm=np.sqrt(np.mean(np.square(errors))))
        step = loop.step(det, stamp, t)
        if step.stop_reason and feedback:
            return dict(reason=step.stop_reason, seconds=t, last_xy_mm=xy.tolist(),
                        paired_rmse_mm=np.sqrt(np.mean(np.square(errors))))
        if feedback and step.send:
            target = loop.target.copy()
            # Effective offsets are relative to the measured initial pose, which the
            # static torque compensation holds at zero incremental command.
            if encoder_start:
                band = target[4] + np.radians(observed["start_roll_error_deg"] + ROLL_LIMITS_DEG)
                target[4] = np.clip(applied[4], *band)
            else:
                target[4] = np.clip(applied[4], target[4]-np.radians(.53), target[4]+np.radians(.53))
            env.d.ctrl[env.act_ids] = env.session_hold + target
            applied = target
    return dict(reason="end of observed controls", seconds=t, last_xy_mm=xy.tolist(),
                final_joint_change_deg=np.degrees(env.d.qpos[env.q_adr] - env.home_q).tolist(),
                paired_rmse_mm=np.sqrt(np.mean(np.square(errors))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with np.load(args.trial, allow_pickle=False) as z:
        if str(z["control_input"]) != "centroid_tilt_feedback":
            raise ValueError("expected a centroid tilt feedback trial")
        if not np.isfinite(z["last_command_s"]):
            raise ValueError("expected a trial with physical commands")
        constant_encoders = np.all(np.ptp(z["q"], axis=0) == 0)
        roll_response = score_roll({k: z[k] for k in ("joint_names", "home_deg", "hold_goal_deg",
                                  "q", "tgt", "mode", "t", "last_command_s")})
        # Early trials anchored to the holding goal at launch.
        neutral = z["marked_hold_deg"]-z["hold_goal_deg"] if "marked_hold_deg" in z else np.zeros(5)
        observed = dict(zero_cm=z["physical_zero_cm"], homography=z["centroid_homography"],
                        offset=float(z["centroid_w_offset_cm"]), neutral_delta=neutral,
                        start_roll_error_deg=float(z["hold_goal_deg"][4]-z["home_deg"][4]),
                        xy_mm=10*z["physical_zero_uw_cm"], times=z["t"], frames=z["frame_s"])
    if not np.isfinite(observed["xy_mm"][0]).all():
        raise ValueError("this replay requires a visible ball at the first recorded tick")
    last_visible = observed["xy_mm"][np.isfinite(observed["xy_mm"]).all(axis=1)][-1]
    result = dict(source=str(args.trial), first_real_mm=observed["xy_mm"][0].tolist(),
                  last_visible_real_mm=last_visible.tolist(), roll_response=roll_response, cases=[],
                  assumptions="Level rigid surface, stationary ball at first observation, zero spin. "
                  "Simulated and real camera each use their own marked-center pixel location. "
                  "Rendered receipts use the closest available substep, never rewind across a command.")
    cases = [(bias, feedback, False, False) for bias in (False, True) for feedback in (False, True)]
    cases.append((True, True, True, False))
    if constant_encoders:
        cases.append((True, False, False, True))
    for full_bias, feedback, encoder_start, fixed_pose in cases:
        env = BalanceEnv(tray="fan", wrist_model="my_follower", measured_mount=True,
                         session_center=args.trial, session_elbow_bias=True,
                         light_model=False, image_hw=(480,640))
        try:
            row = episode(env, observed, full_bias, feedback, encoder_start, fixed_pose)
            result["cases"].append(dict(five_axis_bias=None if fixed_pose else full_bias, feedback=feedback, fixed_pose=fixed_pose,
                                        roll_play_from_encoder=encoder_start, **row))
        finally:
            env.close()
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
