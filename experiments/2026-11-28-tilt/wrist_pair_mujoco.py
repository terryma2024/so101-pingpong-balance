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
        np.zeros(5),
        (angles[4], register[4]),
        (angles[3], register[3]),
    )
    d.qpos[:3] = center + basis[:, :2] @ (release + np.array(uv) / 1000) + height * basis[:, 2]
    d.qvel[:3] = basis[:, :2] @ np.array(speed) / 1000
    d.qvel[3:] = np.cross(basis[:, 2], d.qvel[:3]) / radius
    arm = angles.copy()
    commanded = register[AXES].copy()
    plateau = arm[AXES].copy()
    previous = None
    trajectory = []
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
            units = np.floor(loop.target[AXES] * 180 / np.pi / COUNT + 1e-9)
            new_goal = register[AXES] + units * COUNT
            changed = new_goal != commanded
            # Measured local envelope from empty-tray steps, q = goal + residual.
            plateau = np.where(
                changed,
                np.clip(
                    arm[AXES],
                    new_goal + (np.array([-7, -2]) + play_delta) * COUNT,
                    new_goal + (np.array([6, 27]) + play_delta) * COUNT,
                ),
                plateau,
            )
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
        "control_s": 0.0 if first_command is None else i / 30 - first_command,
        "peak_mm": max(trajectory),
        "final_mm": trajectory[-1],
        "last2_max_mm": max(trajectory[-60:]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--holdout",
        action="store_true",
        help="new placements, grades, exposure delays and motor responses",
    )
    args = parser.parse_args()
    trace = HERE / "real_193453.npz"
    with np.load(trace) as z:
        held = z["home_deg"], z["hold_goal_deg"]
        release = z["physical_zero_cm"] / 100
        camera = z["centroid_homography"], float(z["centroid_w_offset_cm"])
    with np.load(HERE / "real_191859.npz") as z:
        frames = np.resize(np.r_[True, np.diff(z["frame_s"]) > 0], 312)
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
                    held[0][AXES],
                    uv,
                    speed,
                    np.array(grade),
                    active,
                    camera,
                    frames,
                    latency,
                    play_delta,
                    response,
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
                "rows": rows,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
