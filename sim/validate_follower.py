"""Offline validation of the measured fan assembly against archived my_follower recordings."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
import torch

from perception.detector import detect
from perception.estimator import EstRunner, load_est
from perception.velocity import FdVel, ball_state
from sim.env import ARM_JOINTS, FOLLOWER_MOUNT, BalanceEnv, follower_angles
from sim.policies import controller_action, load_controller
from sim.validate_ball import fixed_tray, read, replay, tray_at_pose

ROOT = FOLLOWER_MOUNT.parents[2]
HZ = 30


def frame_schedule(stamps, start, ticks):
    """Index of the last recorded receipt available on each control tick."""
    if stamps.ndim != 1 or not np.isfinite(stamps).all() or np.any(np.diff(stamps) <= 0):
        raise ValueError("wrist_host_s must contain finite increasing receipt times")
    if not 0 <= start < len(stamps) or ticks < 1:
        raise ValueError("invalid receipt start or tick count")
    relative = stamps - stamps[start]
    times = np.arange(ticks) / HZ
    if times[-1] > relative[-1]:
        raise ValueError("capture ends before the last requested control tick")
    return np.searchsorted(relative, times, side="right") - 1


def detector_image(rgb):
    return detect(cv2.resize(rgb, (128, 96), interpolation=cv2.INTER_AREA))


def projection(env, folder):
    records = {}
    for path in sorted(folder.glob("*/sample.json")):
        sample = read(path)["summary"]
        if sample["target_cm"] is None:
            continue
        q = follower_angles([sample["median_actual_deg"][j] for j in ARM_JOINTS])
        env.reset(seed=0, options={"initial_q": q, "hold_target": q})
        c, n, u, w = env.blade_frame()
        x, y = np.array(sample["target_cm"]) / 100
        env.d.qpos[env.ball_qadr:env.ball_qadr + 3] = c + (env.ball_radius + env.half_thickness)*n + x*u + y*w
        mujoco.mj_forward(env.m, env.d)
        simulated = detector_image(env._render())
        renderer = env._renderer
        renderer.enable_segmentation_rendering()
        try:
            renderer.update_scene(env.d, camera=env.cam_id)
            ids = renderer.render()
        finally:
            renderer.disable_segmentation_rendering()
        yy, xx = np.where((ids[:, :, 0] == env.ball_geom) & (ids[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM))
        sim_px = (simulated[:2] + 1) * [64, 48]
        matched = bool(simulated[3] and len(xx) and
                       np.linalg.norm((np.array([xx.mean(), yy.mean()])+.5)/5-.5-sim_px) < 4)
        real = []
        files = sorted(path.parent.glob("*.png"))
        for image in files:
            det = detector_image(cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB))
            if det[3]:
                real.append((det[:2] + 1) * [64, 48])
        real_px = np.median(real, axis=0) if real else None
        error = np.linalg.norm(sim_px-real_px) if matched and real else None
        records[path.parent.name] = dict(real_frames=len(files), real_detections=len(real), matched=matched,
                                         center_error_px=error, real_xy_px=real_px.tolist() if real else None,
                                         sim_xy_px=sim_px.tolist() if matched else None)
    if not records:
        raise ValueError(f"no labeled placements in {folder}")
    errors = [r["center_error_px"] for r in records.values() if r["center_error_px"] is not None]
    return dict(points=records, matched=len(errors), total=len(records),
                rmse_px=np.mean(np.square(errors))**.5 if errors else None)


def held_angles(env, path):
    with np.load(path) as z:
        order = [z["joint_names"].tolist().index(j) for j in ARM_JOINTS]
        t = z["t"] - z["t"][0]
        keep = t <= 1.
        real = z["q"][keep][:, order]
    env.reset(seed=10000)
    indices = np.rint(t[keep] / env.m.opt.timestep).astype(int)
    predicted = []
    last = 0
    for index in indices:
        if index > last:
            mujoco.mj_step(env.m, env.d, nstep=int(index-last))
        predicted.append(np.rad2deg(env.d.qpos[env.q_adr]) + [0, 0, 0, 0, 90])
        last = index
    return dict(samples=len(real), rmse_deg=dict(zip(ARM_JOINTS, np.mean((predicted-real)**2,axis=0)**.5)))


def release_replay(env, folder):
    """Keep the recorded release bracket and old table-level reference hypothesis."""
    heights = read(folder.parent / "height-measurement.json")
    ann = read(folder / "release-analysis.json")
    with np.load(folder / "release-trace.npz") as z:
        xy = z["wrist_uw_mm"]
        if "axes" in heights:
            q = heights["center_pose_deg"]
            slope = [heights["axes"][axis]["angle_deg"] for axis in ("u", "w")]
            t = z["t_s"]
        else:
            snapshot = read(folder.parent / "pre-release-readback.json")["Present_Position"]
            q = [snapshot[j] for j in ARM_JOINTS]
            slope = [heights["angle_deg"][axis] for axis in ("left_to_right", "handle_to_tip")]
            t = z["t_rel_enter_s"] - np.mean(ann["side_release_rel_enter_s"])
    basis, pos, quat = tray_at_pose(env, q)
    m = fixed_tray(env, pos, quat)
    uv = np.sin(np.deg2rad(slope))
    up = basis @ np.r_[uv, np.sqrt(1 - uv@uv)]
    grid = np.unique(np.r_[0, t, max(3., t[-1])])
    predicted, edge = replay(m, basis, up, grid, xy[0]/1000, np.zeros(2))
    pred = predicted[np.searchsorted(grid, t)] * 1000
    valid = np.isfinite(pred).all(axis=1)
    if not valid[0]:
        raise ValueError(f"no overlap with the first visible ball position in {folder}")
    delta, actual = pred[valid]-pred[0], xy[valid]-xy[0]
    return dict(clear_frames=len(t), compared=int(valid.sum()), overlap_s=float(t[valid][-1]-t[0]),
                clear_span_s=float(t[-1]-t[0]), model_edge_s=edge, observed_departure_s=ann.get("observed_departure_after_release_s"),
                slope_right_tip_deg=slope, displacement_rmse_mm=np.mean(np.sum((delta-actual)**2, axis=1))**.5,
                last_sim_displacement_mm=delta[-1].tolist(), last_real_displacement_mm=actual[-1].tolist())


def episode(env, ctrl, estimator, matrix, radius_divisor, seed, elevations, source, receipt_times):
    env.reset(seed=seed)
    _, n, u, w = env.blade_frame()
    su, sw = np.sin(np.deg2rad(elevations))
    env.m.opt.gravity[:] = -env.gravity_strength * (su*u + sw*w + np.sqrt(1-su**2-sw**2)*n)
    mujoco.mj_forward(env.m, env.d)
    start = env.ball_in_blade()[:2]
    estimator.reset()
    fd = FdVel()
    errors = []
    fresh = seen = 0
    exposure = mujoco.MjData(env.m) if source == "recorded_rgb" else None
    for tick in range(env.max_steps):
        obs = env.controller_obs()
        if source != "state":
            if source == "fresh_rgb" or tick == 0 or receipt_times[tick] != receipt_times[tick-1]:
                if exposure is not None and tick:
                    # Previous tick's start and its applied control reproduce the scene
                    # at receipt time without changing the policy's live simulation.
                    elapsed = receipt_times[tick] - (tick-1)/HZ
                    substeps = int(np.floor(elapsed / env.m.opt.timestep))
                    if not 0 <= substeps <= env.n_substeps:
                        raise ValueError("fresh receipt outside the preceding control interval")
                    exposure.ctrl[:] = env.d.ctrl
                    if substeps:
                        mujoco.mj_step(env.m, exposure, nstep=substeps)
                    mujoco.mj_forward(env.m, exposure)
                    image = env._render(exposure)
                else:
                    image = env._render()
                det = detector_image(image)
                det[2] /= radius_divisor
                fresh += 1
            raw = estimator.update(det)[:2]
            ball = ball_state(fd, raw, det[3], matrix)
            errors.append(np.linalg.norm(ball[:2]-obs[:2]) * 80)
            seen += int(det[3])
            obs[:4] = ball
        if exposure is not None and tick+1 < env.max_steps and receipt_times[tick+1] != receipt_times[tick]:
            mujoco.mj_copyData(exposure, env.m, env.d)
        _, _, end, timeout, info = env.step(controller_action(ctrl, obs))
        if end or timeout:
            break
    return dict(seed=seed, source=source, initial_right_tip_deg=elevations, start_m=list(start),
                success=bool(info["is_success"]), seconds=(tick+1)/HZ, ticks=tick+1,
                new_frames=fresh, seen_ticks=seen,
                visual_position_rmse_mm=np.mean(np.square(errors))**.5 if errors else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path(__file__).with_name("my_follower_validation.json"))
    p.add_argument("--controller", type=Path, default=ROOT/"weights/controller.pt")
    p.add_argument("--episodes", type=int, default=10, help="paired seeds per pose, slope and observation source")
    p.add_argument("--seed", type=int, default=30000)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.episodes < 1:
        p.error("--episodes must be positive")
    torch.set_num_threads(1)
    cfg = read(args.manifest)
    for elevations in cfg["initial_right_tip_deg"]:
        if np.shape(elevations) != (2,) or not np.all(np.abs(elevations) < 45):
            p.error("each right/tip scenario requires two finite angles with magnitude below 45 degrees")
    ctrl = load_controller(args.controller)
    est = EstRunner(load_est(ROOT / cfg["estimator"]))
    matrix = np.array(read(ROOT / cfg["affine"])["matrix"])
    streams = []
    for clip in cfg["releases"]:
        with np.load(ROOT / clip / "capture.npz") as z:
            streams.append(z["wrist_host_s"])
    result = dict(manifest=cfg, mount=read(FOLLOWER_MOUNT), controller=str(args.controller),
                  controller_sha256=hashlib.sha256(args.controller.read_bytes()).hexdigest(), seed=args.seed,
                  episodes_per_case=args.episodes, projection={}, hold={}, releases={}, closed_loop=[], summary=[],
                  assumptions="Gravity set by each test scenario. Rigid flat fan. Closed loop starts at tick zero; no robot start/stop gates. Host receipt used as exposure proxy; render at the last 480 Hz physics step at or before receipt, serve the latest available detection at 30 Hz. Sensor and transport latency are unknown. Release replay uses the archived table-level hypothesis and zero launch speed. Error scored over visible overlap only.")
    for measured in (False, True):
        name = "measured" if measured else "original_mount_no_elbow_bias"
        for i, session in enumerate(cfg["sessions"]):
            env = BalanceEnv(tray="fan", wrist_model="my_follower", light_model=False, image_hw=(480,640),
                             session_center=ROOT/session, measured_mount=measured, session_elbow_bias=measured,
                             act_hist=ctrl.act_hist)
            try:
                if i == 0:
                    result["projection"][name] = projection(env, ROOT/cfg["placements"])
                    if measured:
                        result["releases"] = {clip:release_replay(env, ROOT/clip) for clip in cfg["releases"]}
                result["hold"].setdefault(name, {})[session] = held_angles(env, ROOT/session)
                if not measured:
                    continue
                for slope in cfg["initial_right_tip_deg"]:
                    cases = []
                    for k in range(args.episodes):
                        stream_i = k % len(streams)
                        stamps = streams[stream_i]
                        end = np.searchsorted(stamps, stamps[-1]-(env.max_steps-1)/HZ, side="right")
                        if not end:
                            raise ValueError("wrist receipt trace too short for the rollout")
                        start = int(k * end // args.episodes)
                        ids = frame_schedule(stamps, start, env.max_steps)
                        times = stamps[ids] - stamps[start]
                        paired_start = None
                        for source in ("state", "fresh_rgb", "recorded_rgb"):
                            row = episode(env, ctrl, est, matrix, cfg["radius_divisor"], args.seed+k, slope, source, times)
                            if paired_start is not None:
                                np.testing.assert_allclose(row["start_m"], paired_start, atol=1e-12)
                            paired_start = row["start_m"]
                            row.update(session=session, capture=cfg["releases"][stream_i], first_receipt_index=start)
                            cases.append(row)
                    result["closed_loop"].extend(cases)
                    for source in ("state", "fresh_rgb", "recorded_rgb"):
                        rows = [r for r in cases if r["source"] == source]
                        successes = sum(r["success"] for r in rows)
                        seconds = float(np.median([r["seconds"] for r in rows]))
                        summary = dict(session=session, initial_right_tip_deg=slope, source=source,
                                       successes=successes, episodes=len(rows), median_seconds=seconds)
                        if source != "state":
                            ticks = sum(r["ticks"] for r in rows)
                            summary["position_rmse_mm"] = np.sqrt(sum(
                                r["ticks"] * r["visual_position_rmse_mm"]**2 for r in rows) / ticks)
                            summary["reused_fraction"] = 1 - sum(r["new_frames"] for r in rows) / ticks
                        result["summary"].append(summary)
                        print(f"{Path(session).stem}  right/tip {slope}  {source}  "
                              f"{successes}/{len(rows)}  median {seconds:.2f} s", flush=True)
            finally:
                env.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
