"""RGB-in-the-loop wrist-pair check on the frozen local fan contact and camera."""

import argparse
import json
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from hardware.run_real import TiltFeedbackLoop, centroid_position
from sim import fan_tray
from sim.env import BalanceEnv, follower_angles
from sim.validate_ball import fixed_tray, tray_at_pose
from sim.validate_follower import detector_image

HERE = Path(__file__).resolve().parent
COUNT = 360 / 4095
AXES = [4, 3]


def episode(
    env,
    held,
    release,
    level,
    uv,
    speed,
    grade,
    active,
    camera,
    frames,
    latency=1,
    play_delta=(0, 0),
    response=0.065,
    marked_hold=None,
    pitch_only=False,
    lateral_step_mm=0.,
    roll_onset=False,
    predictor=None,
):
    angles, register = held
    basis, pos, quat = tray_at_pose(env, angles)
    model = fixed_tray(env, pos, quat)
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    center = d.site("tray_fan_center").xpos.copy()
    radius = model.geom("ball_geom").size[0]
    height = radius + fan_tray.THICKNESS / 2

    def observe(xy, arm):
        env.d.qpos[env.q_adr] = follower_angles(arm)
        mujoco.mj_forward(env.m, env.d)
        c, n, u, w = env.blade_frame()
        env.d.qpos[env.ball_qadr : env.ball_qadr + 3] = c + n * height + xy[0] * u + xy[1] * w
        mujoco.mj_forward(env.m, env.d)
        return detector_image(env._render())

    matrix, offset = camera
    origin = centroid_position(observe(release, angles), matrix) + [0.0, offset]
    loop = TiltFeedbackLoop(
        matrix,
        offset,
        origin,
        SimpleNamespace(max_ball=2.0, max_dev=2.0),
        np.zeros(5) if marked_hold is None else np.radians(marked_hold - register),
        (level[0], register[4]),
        (level[1], register[3]),
        pitch_only=pitch_only,
        lateral_step_mm=lateral_step_mm,
    )
    if predictor is not None:
        loop.pair = predictor(loop.roll_reference, loop.pitch_reference, np.degrees(loop.neutral),
                              np.degrees(loop.max_angle))
    roll_direction = 0
    d.qpos[:3] = center + basis[:, :2] @ (release + np.array(uv) / 1000) + height * basis[:, 2]
    d.qvel[:3] = basis[:, :2] @ np.array(speed) / 1000
    d.qvel[3:] = np.cross(basis[:, 2], d.qvel[:3]) / radius
    arm = angles.copy()
    commanded = register[AXES].copy()
    plateau = arm[AXES].copy()
    previous = None
    trajectory = []
    lateral_during_step = []
    detection_stamp = -1.0
    history = deque([(release + np.array(uv) / 1000, angles.copy())] * latency, maxlen=latency)
    why = "time"
    first_command = None
    commands = 0
    for i in range(312):
        xy = (d.qpos[:3] - center) @ basis[:, :2]
        trajectory.append(np.linalg.norm(xy - release) * 1000)
        if frames[i]:
            detection = observe(*history[0])
            detection_stamp = i / 30
        history.append((xy.copy(), arm.copy()))
        step = loop.step(detection, detection_stamp, i / 30, arm[4], arm[3])
        if active and step.stop_reason:
            why = step.stop_reason
            break
        if active and step.send:
            if first_command is None:
                first_command = i / 30
            commands += 1
            if loop.setpoint_right_mm:
                lateral_during_step.append((xy[0] - release[0]) * 1000)
            units = np.floor(loop.target[AXES] * 180 / np.pi / COUNT + 1e-9)
            new_goal = register[AXES] + units * COUNT
            changed = new_goal != commanded
            # Measured local envelope from empty-tray steps, q = goal + residual.
            previous_roll_plateau = plateau[0]
            plateau = np.where(
                changed,
                np.clip(
                    arm[AXES],
                    new_goal + (np.array([-7, -2]) + play_delta) * COUNT,
                    new_goal + (np.array([6, 27]) + play_delta) * COUNT,
                ),
                plateau,
            )
            if roll_onset:
                gap = (new_goal[0] - previous_roll_plateau) / COUNT
                sign = np.sign(gap)
                if abs(gap) + 1e-7 >= (10 if sign == roll_direction else 15):
                    plateau[0] = new_goal[0] - (6 if sign > 0 else -10) * COUNT
                    roll_direction = sign
                else:
                    plateau[0] = previous_roll_plateau
            commanded = new_goal
        if np.linalg.norm(xy) > fan_tray.edge_radius(np.arctan2(xy[1], xy[0])):
            why = "edge"
            break
        for _ in range(16):
            if previous is not None:
                arm[AXES] += response * (previous - arm[AXES])
            slopes = np.sin(np.radians(grade + (arm[AXES] - level) * [1.0, -1.0]))
            model.opt.gravity[:] = -9.81 * basis @ np.r_[slopes, np.sqrt(1 - slopes @ slopes)]
            mujoco.mj_step(model, d)
        previous = plateau.copy()
    return {
        "why": why,
        "observed_s": i / 30,
        "command_count": commands,
        **({"step_median_right_mm_last_half_second": float(np.median(lateral_during_step[-15:]))}
           if lateral_during_step else {}),
        "control_s": 0.0 if first_command is None else i / 30 - first_command,
        "peak_mm": max(trajectory),
        "final_mm": trajectory[-1],
        "last2_max_mm": max(trajectory[-60:]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--recorded-start",
        type=Path,
        help="use a wrist-pair trial's measured start, marked pose and frame timing",
    )
    group.add_argument(
        "--holdout",
        action="store_true",
        help="new placements, grades, exposure delays and motor responses",
    )
    parser.add_argument(
        "--launch-from",
        type=Path,
        help="with --recorded-start, substitute only measured launch angles and goals",
    )
    parser.add_argument("--pitch-only", action="store_true", help="exercise only wrist pitch")
    parser.add_argument("--lateral-step-mm", type=float, default=None,
                        help="track a lateral offset for 3 s from a centered release")
    args = parser.parse_args()
    if args.launch_from and not args.recorded_start:
        parser.error("--launch-from requires --recorded-start")
    trace = args.recorded_start or HERE / "real_193453.npz"
    with np.load(trace) as z:
        held = z["home_deg"], z["hold_goal_deg"]
        release = z["physical_zero_cm"] / 100
        camera = z["centroid_homography"], float(z["centroid_w_offset_cm"])
        level = held[0][AXES]
        marked_hold = None
        if args.recorded_start:
            if str(z["control_input"]) not in ("centroid_wrist_pair", "centroid_pitch_only"):
                parser.error("--recorded-start requires a wrist-predictor log")
            if str(z["control_input"]) == "centroid_pitch_only":
                args.pitch_only = True
            if args.lateral_step_mm is None:
                args.lateral_step_mm = float(z.get("lateral_step_mm", 0.))
            level = z["marked_home_deg"][AXES]
            marked_hold = z["marked_hold_deg"]
            fresh = np.r_[True, np.diff(z["frame_s"]) > 0]
            first = (z["t"] < z["t"][0] + 0.25) & fresh & (z["det"][:, 3] > 0)
            if not first.any():
                parser.error("no visible launch frames")
            origin_mm = (10 * np.median(z["physical_zero_uw_cm"][first], axis=0)).tolist()
    with np.load(args.recorded_start or HERE / "real_191859.npz") as z:
        frames = np.resize(np.r_[True, np.diff(z["frame_s"]) > 0], 312)
    if args.launch_from:
        with np.load(args.launch_from) as z:
            with np.load(trace) as reference:
                if z["joint_names"].tolist() != reference["joint_names"].tolist():
                    parser.error("launch and trial joint orders differ")
            held = z["home_deg"], z["hold_goal_deg"]
    env = BalanceEnv(
        tray="fan",
        wrist_model="my_follower",
        measured_mount=True,
        session_center=trace,
        light_model=False,
        image_hw=(480, 640),
    )
    rows = []
    try:
        cases = [
            ([12, 0], [0, 0], [0, 0]),
            ([-12, 0], [0, 0], [0, 0]),
            ([0, 10], [0, 0], [0, 0]),
            ([0, -10], [0, 0], [0, 0]),
            ([6, 5], [-5, 5], [0.12, -0.18]),
            ([-7, -5], [6, -5], [-0.18, 0.12]),
        ]
        rng = np.random.default_rng(52381)
        if args.lateral_step_mm:
            cases = [([0., 0.], [0., 0.], [0., 0.])]
        if args.recorded_start:
            cases = [(origin_mm, [0, 0], [0, 0])]
        if args.holdout:
            cases = []
            for angle in np.linspace(0, 2 * np.pi, 12, endpoint=False):
                start = rng.uniform(7, 14) * np.array([np.cos(angle), np.sin(angle)])
                cases.append(
                    (
                        start.tolist(),
                        rng.uniform(-5, 5, 2).tolist(),
                        rng.uniform(-0.25, 0.25, 2).tolist(),
                    )
                )
        for uv, speed, grade in cases:
            latency = int(rng.integers(1, 4)) if args.holdout else 1
            play_delta = rng.integers(-2, 3, 2).tolist() if args.holdout else [0, 0]
            response = rng.uniform(0.045, 0.095) if args.holdout else 0.065
            for active in (False, True):
                row = episode(
                    env,
                    held,
                    release,
                    level,
                    uv,
                    speed,
                    np.array(grade),
                    active,
                    camera,
                    frames,
                    latency,
                    play_delta,
                    response,
                    marked_hold,
                    pitch_only=args.pitch_only,
                    lateral_step_mm=args.lateral_step_mm or 0.,
                )
                rows.append(
                    dict(
                        uv_mm=uv,
                        speed_mm_s=speed,
                        initial_grade_deg=grade,
                        active=active,
                        latency_frames=latency,
                        play_delta_counts=play_delta,
                        response=response,
                        **row,
                    )
                )
                print(uv, active, row, flush=True)
    finally:
        env.close()
    args.out.write_text(
        json.dumps(
            {
                "model": "Rigid quasi-static fan, rotating gravity and measured actuator play; 640x480 rendered camera, delayed pose and real receipt pattern. No translational acceleration or real surface irregularities.",
                **(
                    {
                        "recorded_start": trace.name,
                        "launch_from": (args.launch_from or trace).name,
                        "initial_effective_grade_deg": ((held[0][AXES] - level) * [1, -1]).tolist(),
                        "grade_reference": "zero gravity slope at the marked pose; the launch wrist offsets add to the specified grade",
                    }
                    if args.recorded_start
                    else {}
                ),
                "pitch_only": args.pitch_only,
                "lateral_step_mm": args.lateral_step_mm or 0.,
                "rows": rows,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
