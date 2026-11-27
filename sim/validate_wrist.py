"""Compare frozen servo profiles on held-out, empty-tray my_follower recordings."""
import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

from sim.env import ARM_JOINTS, BalanceEnv, follower_angles
from sim.replay_wrist import simulate

TICK = 360 / 4095
PITCH = ARM_JOINTS.index("wrist_flex")
ROLL = ARM_JOINTS.index("wrist_roll")
PITCH_RUNS = ("repeat-pitch-03", "pitch-01", "pitch-reverse-01")
ROLL_RUNS = ("right-edge-up-01", "right-edge-up-02", "roll-reference-compare-01")


def read_json(path):
    return json.loads(path.read_text())


def pose(record, key):
    return follower_angles([record[key][j] for j in ARM_JOINTS])


def metrics(t, angles, actual, returned, sign):
    before = np.median(angles[(t < 0) & (t >= -.15)])
    plateau = np.median(angles[(t > returned - .25) & (t < returned)])
    end = np.median(angles[t > t[-1] - .25])
    hits = np.flatnonzero((t >= 0) & (t < returned) & ((angles - before) * sign >= TICK - 1e-9))
    return dict(first_tick_ms=float(t[hits[0]] * 1000) if hits.size else None,
                lift_deg=float(before - plateau), return_residual_deg=float(before - end),
                trajectory_rmse_deg=float(np.mean((angles[t >= 0] - actual[t >= 0]) ** 2) ** .5))


def side_displacement(path):
    """Measure differential vertical optical flow across printed features in the tray plane."""
    before = cv2.imread(str(path / "side-before.png"), cv2.IMREAD_GRAYSCALE)
    # Two bands contain lettering on the near/far halves in this fixed side view.
    mask = np.zeros_like(before)
    # Place bands relative to lettering; exclude the gripper and the contour/background.
    y = 9 if path.name == "pitch-01" else 0
    mask[108+y:132+y, 230:273] = 255
    mask[101+y:128+y, 302:347] = 255
    points = cv2.goodFeaturesToTrack(before, 100, .015, 3, mask=mask)
    xy = points.reshape(-1, 2)
    results = {}
    for phase in ("step", "return"):
        image = cv2.imread(str(path / f"side-{phase}.png"), cv2.IMREAD_GRAYSCALE)
        moved, ok, _ = cv2.calcOpticalFlowPyrLK(before, image, points, None)
        back, ok_back, _ = cv2.calcOpticalFlowPyrLK(image, before, moved, None)
        valid = ok.ravel().astype(bool) & ok_back.ravel().astype(bool)
        valid &= np.linalg.norm((points - back).reshape(-1, 2), axis=1) < .5
        dy = (moved - points).reshape(-1, 2)[:, 1]
        near = dy[valid & (xy[:, 0] < 273)]
        far = dy[valid & (xy[:, 0] >= 302)]
        if min(len(near), len(far)) < 4:
            raise ValueError(f"Too few lettering features in {path} {phase}")
        results[phase] = dict(near_features=len(near), far_features=len(far),
                              far_up_relative_to_near_px=float(np.median(near) - np.median(far)))
    return results


def compare_pitch(data, out, envs):
    calibration = read_json(data / "pitch-repeatability.json")
    snapshot = read_json(data / "feedback-return-01/result.json")
    rows = {}
    for name in PITCH_RUNS:
        path = data / name
        meta = read_json(path / "result.json")
        measured, hold = pose(snapshot, "start"), pose(snapshot, "initial_goals")
        measured[PITCH] = np.radians(meta["initial_deg"])
        hold[PITCH] = np.radians(calibration["goal_deg"] + TICK * (meta["original_goal_raw"] - calibration["goal_raw"][0]))
        goal = hold[PITCH] + np.radians(TICK * (meta["step_goal_raw"] - meta["original_goal_raw"]))
        returned = meta["return_command_s"]
        with np.load(path / "joint.npz") as log:
            t, actual = log["t"], log["actual_deg"]
        sign = np.sign(goal - hold[PITCH])
        row = dict(measured=metrics(t, actual, actual, returned, sign),
                   side_image=side_displacement(path))
        traces = dict(t=t, actual=actual)
        for profile, env in envs.items():
            pred, _ = simulate(env, measured, hold, goal, t, returned, True)
            traces[profile] = pred
            row[profile] = metrics(t, pred, actual, returned, sign)
        np.savez(out / (name + ".npz"), **traces)
        rows[name] = row
    return rows


def compare_roll(data, env):
    # The directional roll series saved plateau readings per command but no clock.
    rows = {}
    for name in ROLL_RUNS:
        meta = read_json(data / name / "result.json")
        q, hold = pose(meta, "start"), pose(meta, "initial_goals")
        steps = meta["steps"]
        actual = [float(np.median(s["readings_deg"])) for s in steps]
        row = dict(goals_deg=[s["goal_deg"] for s in steps], measured_deg=actual)
        for dwell in (.6, 1.2):
            env.reset(options={"initial_q": q, "hold_target": hold}, seed=0)
            env.d.qpos[env.ball_qadr:env.ball_qadr+3] = [2., 0., env.ball_radius]
            env.d.qvel[env.ball_vadr:env.ball_vadr+6] = 0.
            mujoco.mj_forward(env.m, env.d)
            pred = []
            for s in steps:
                env.d.ctrl[env.act_ids[ROLL]] = np.radians(s["goal_deg"] - 90.)
                mujoco.mj_step(env.m, env.d, nstep=round(dwell / env.m.opt.timestep))
                pred.append(float(np.degrees(env.d.qpos[env.q_adr[ROLL]]) + 90.))
            row[f"assumed_dwell_{dwell}s"] = dict(sim_deg=pred, plateau_rmse_deg=float(np.mean((np.array(pred)-actual)**2)**.5))
        rows[name] = row
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("outputs/wrist-response"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    envs = {p: BalanceEnv(tray="fan", wrist_model=p, domain_rand=False) for p in ("nominal", "my_follower")}
    try:
        report = dict(
            fit_runs=["repeat-pitch-01", "repeat-pitch-02"],
            initialization="Trial-specific measured pitch and hold. Four other axes from adjacent feedback-return-01 snapshot.",
            metric_basis="Own pre-command 150 ms median; first directional encoder tick; lift and return residual positive tip-up. RMSE from command onward.",
            side_basis="Far minus near printed-feature upward displacement in side-image pixels; uncalibrated camera.",
            pitch=compare_pitch(args.data, args.out, envs),
            roll_basis="Original roll parameters. Plateau-only sensitivity at two assumed dwell times. No roll timestamps or identified latency.",
            roll=compare_roll(args.data, envs["my_follower"]))
        (args.out / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    finally:
        for env in envs.values():
            env.close()


if __name__ == "__main__":
    main()
