"""Replay the local empty-tray repeat-pitch experiment using nominal MuJoCo servos."""
import argparse
import json
from pathlib import Path

import numpy as np

from sim.env import ARM_JOINTS, BalanceEnv
import mujoco


def simulate(env, measured, hold, step_goal, sample_times, return_time, prehold):
    pitch = ARM_JOINTS.index("wrist_flex")
    env.reset(seed=0, options={"initial_q": measured, "hold_target": hold})
    # Park the free ball on the floor away from the robot throughout the empty-tray trial.
    env.d.qpos[env.ball_qadr:env.ball_qadr + 3] = [2., 0., env.ball_radius]
    env.d.qvel[env.ball_vadr:env.ball_vadr + 6] = 0.
    mujoco.mj_forward(env.m, env.d)
    dt = env.m.opt.timestep
    start = -int(np.ceil(-sample_times[0] / dt)) if prehold else 0
    ticks = np.arange(start, int(np.ceil(sample_times[-1] / dt)) + 1)
    angles = []
    for tick in ticks:
        t = tick * dt
        angles.append(np.rad2deg(env.d.qpos[env.q_adr[pitch]]))
        env.d.ctrl[env.act_ids[pitch]] = step_goal if 0 <= t < return_time else hold[pitch]
        mujoco.mj_step(env.m, env.d)

    selected = sample_times >= ticks[0] * dt
    trajectory = np.full(sample_times.shape, np.nan)
    trajectory[selected] = np.interp(sample_times[selected], ticks * dt, angles)
    return trajectory, angles[-start]


def replay(data, out):
    summary = json.loads((data / "pitch-repeatability.json").read_text())
    snapshot = json.loads((data / "feedback-return-01/result.json").read_text())
    # Neighboring snapshot taken immediately after the three wrist-only cycles.
    measured = np.deg2rad([snapshot["start"][j] for j in ARM_JOINTS])
    hold = np.deg2rad([snapshot["initial_goals"][j] for j in ARM_JOINTS])
    roll = ARM_JOINTS.index("wrist_roll")
    measured[roll] -= np.pi / 2  # real = sim + 90 degrees
    hold[roll] -= np.pi / 2
    pitch = ARM_JOINTS.index("wrist_flex")
    raw_hold, raw_step, _ = summary["goal_raw"]
    hold[pitch] = np.deg2rad(summary["goal_deg"])
    step_goal = hold[pitch] + (raw_step - raw_hold) * 2 * np.pi / 4095
    env = BalanceEnv(tray="fan", grip_rot_deg=0, domain_rand=False, wrist_model="nominal")
    out.mkdir(parents=True, exist_ok=True)
    records = []
    try:
        for number in (1, 2, 3):
            path = data / f"repeat-pitch-{number:02d}"
            meta = json.loads((path / "result.json").read_text())
            raw_sequence = [meta[k] for k in ("original_goal_raw", "step_goal_raw", "final_goal_raw")]
            if raw_sequence != summary["goal_raw"]:
                raise ValueError(f"Different command sequence in {path}")
            with np.load(path / "joint.npz") as log:
                t, actual = log["t"], log["actual_deg"]
            q0 = meta["initial_deg"]
            measured[pitch] = np.deg2rad(q0)
            release = meta["return_command_s"]
            step_window = (t > release - .25) & (t < release)
            return_window = t > t[-1] - .25
            real_step = np.median(actual[step_window])
            real_return = np.median(actual[return_window])
            row = dict(source=str(path), initial_deg=q0, hold_goal_deg=np.rad2deg(hold[pitch]),
                       step_goal_deg=np.rad2deg(step_goal), return_time_s=release,
                       measured_lift_deg=q0-real_step, measured_return_deg=real_return)
            traces = dict(t=t, measured=actual)
            for mode in ("full", "at_command"):
                pred, at_command = simulate(env, measured, hold, step_goal, t, release, mode == "full")
                traces[mode] = pred
                valid = t >= 0
                plateau = np.median(pred[step_window])
                row[mode] = dict(angle_at_command_deg=at_command,
                                 lift_from_command_deg=at_command-plateau,
                                 plateau_deg=plateau, return_deg=np.median(pred[return_window]),
                                 trajectory_rmse_deg=np.sqrt(np.mean((pred[valid]-actual[valid])**2)))
            records.append(row)
            np.savez(out / f"{path.name}.npz", **traces)
    finally:
        env.close()
    (out / "summary.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("outputs/wrist-response"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.data, args.out), indent=2))
