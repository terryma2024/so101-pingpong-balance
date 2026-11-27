"""Offline constant-pose ball replays for the SO101 fan-tray experiment (SI internally)."""
import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

from sim import fan_tray
from sim.env import ARM_JOINTS, BalanceEnv, SCENE, follower_angles


def read(path):
    return json.loads(path.read_text())


def tray_at_pose(env, degrees):
    q = follower_angles(degrees)
    env.reset(seed=0, options={"initial_q": q, "hold_target": q})
    _, normal, u, w = env.blade_frame()
    basis = np.column_stack((u, w, normal))
    np.testing.assert_allclose(np.cross(u, w), normal, atol=1e-8)
    body = env.d.body("tray_paddle")
    return basis, body.xpos.copy(), body.xquat.copy()


def fixed_tray(env, pos, quat):
    # Preserve the original collision meshes, solver and hollow-shell ball inertia.
    # A rigidly held assembly isolates ball physics from servo settling transients.
    spec = mujoco.MjSpec.from_file(str(SCENE))
    spec.delete(spec.body("base"))
    spec.attach(mujoco.MjSpec.from_file(str(fan_tray.MODEL)), prefix="tray_",
                frame=spec.worldbody.add_frame(pos=pos, quat=quat))
    ball = spec.body("ball")
    ball.inertia = env.m.body("ball").inertia.copy()
    ball.mass = fan_tray.BALL_MASS
    spec.option.timestep = env.m.opt.timestep
    return spec.compile()


def replay(model, basis, up, times, start, velocity, spin=True):
    model.opt.gravity[:] = -9.81 * up
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    center = d.site("tray_fan_center").xpos.copy()
    radius = model.geom("ball_geom").size[0]
    normal = basis[:, 2]
    d.qpos[:3] = center + basis[:, :2] @ start + normal * (fan_tray.THICKNESS / 2 + radius)
    d.qpos[3:7] = [1., 0., 0., 0.]
    d.qvel[:3] = basis[:, :2] @ velocity
    if spin:
        d.qvel[3:] = np.cross(normal, d.qvel[:3]) / radius
    dt = model.opt.timestep
    points = []
    exit_time = None
    for i in range(int(np.ceil(times[-1] / dt)) + 1):
        uw = (d.qpos[:3] - center) @ basis[:, :2]
        points.append(uw)
        if np.linalg.norm(uw) >= fan_tray.edge_radius(np.arctan2(uw[1], uw[0])):
            exit_time = i * dt
            break
        mujoco.mj_step(model, d)
    grid = np.arange(len(points)) * dt
    pred = np.column_stack([np.interp(times, grid, v, right=np.nan) for v in np.array(points).T])
    return pred, exit_time


def compare(name, data, degrees, n_init, env, level, out, session_level=False):
    t, xy = data
    if np.any(np.diff(t) <= 0) or not np.isfinite(xy).all() or len(t) <= n_init:
        raise ValueError(f"Invalid visible interval for {name}")
    # Estimate velocity only from the first clear frames; forecast from the last of them.
    v = np.polyfit(t[:n_init]-t[n_init-1], xy[:n_init], 1)[0]
    time = t[n_init-1:] - t[n_init-1]
    observed = xy[n_init-1:]
    basis, pos, quat = tray_at_pose(env, degrees)
    m = fixed_tray(env, pos, quat)
    row = dict(clear_frames=len(t), init_frames=n_init, init_span_s=t[n_init-1]-t[0],
               start_uw_mm=(observed[0]*1000).tolist(), estimated_v_uw_mm_s=(v*1000).tolist(),
               forecast_span_s=time[-1], observed_delta_mm=((observed[-1]-observed[0])*1000).tolist())
    traces = dict(t_s=time, observed_mm=observed*1000)
    variants = {"encoder_geometry": np.array([0., 0., 1.]), "prior_level": level}
    if session_level:
        # The operator observed a stable center before this push; flat is a hypothesis.
        variants["session_level"] = basis[:, 2]
    for kind, up in variants.items():
        pred, exit_time = replay(m, basis, up, time, observed[0], v)
        valid = np.isfinite(pred).all(axis=1)
        valid[0] = False
        end = np.flatnonzero(valid)[-1]
        error = (pred[valid] - observed[valid]) * 1000
        row[kind] = dict(axis_elevation_deg=np.degrees(np.arcsin(up @ basis[:, :2])).tolist(),
                         projected_edge_crossing_s=exit_time, last_compared_s=time[end],
                         sim_delta_mm=((pred[end]-observed[0])*1000).tolist(),
                         measured_delta_at_same_time_mm=((observed[end]-observed[0])*1000).tolist(),
                         endpoint_error_mm=float(np.linalg.norm(error[-1])),
                         position_rmse_mm=float(np.sqrt(np.mean(np.sum(error**2, axis=1)))),
                         compared_frames=int(valid.sum()))
        traces[kind+"_mm"] = pred * 1000
        # Pushed ball spin is unmeasured. Bound sensitivity for two chosen starts.
        sliding, _ = replay(m, basis, up, time, observed[0], v, spin=False)
        mask = valid & np.isfinite(sliding).all(axis=1)
        row[kind]["max_difference_zero_vs_rolling_spin_mm"] = float(
            np.linalg.norm(1000*(sliding[mask]-pred[mask]), axis=1).max())
        if kind == "session_level":
            rest, _ = replay(m, basis, up, time, observed[0], np.zeros(2))
            traces["session_level_rest_mm"] = rest * 1000
            row[kind]["zero_initial_speed_endpoint_error_mm"] = float(np.linalg.norm(rest[-1] - observed[-1]) * 1000)
    np.savez(out / (name + ".npz"), **traces)
    return row


def side_ball_check(folder, stamps, first):
    """Track the now-unobstructed orange ball in the fixed Nov 27 side view, in pixels."""
    cap = cv2.VideoCapture(str(folder / "side.mp4"))
    centers = []
    try:
        for i in range(len(stamps)):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Missing side frame {i}")
            if i < first:
                continue
            roi = frame[65:165, 170:320]
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, (4, 115, 130), (26, 255, 255))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            candidates = [c for c in contours if 1200 < cv2.contourArea(c) < 2400]
            if len(candidates) != 1:
                raise ValueError(f"Ambiguous ball in side frame {i}")
            moments = cv2.moments(candidates[0])
            centers.append([moments["m10"]/moments["m00"], moments["m01"]/moments["m00"]])
    finally:
        cap.release()
    xy = np.array(centers)
    return dict(clear_side_frames=[first, len(stamps)-1], span_s=float(stamps[-1]-stamps[first]),
                largest_excursion_px=float(np.linalg.norm(xy-xy[0], axis=1).max()),
                axis_peak_to_peak_px=np.ptp(xy, axis=0).tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wrist-data", type=Path, default=Path("outputs/wrist-response"))
    p.add_argument("--release", type=Path, required=True, help="Nov 27 release_trial folder with side-verified release-analysis.json")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    env = BalanceEnv(tray="fan", wrist_model="my_follower", grip_rot_deg=0)
    ref = args.wrist_data / "center-rehome-02/pitch-trim/ball-check.json"
    try:
        qref = read(ref)["median_deg"]
        ref_basis, _, _ = tray_at_pose(env, [qref[j] for j in ARM_JOINTS])
        level = ref_basis[:, 2]
        records = {}
        for name, first, last, init in (("right-edge-up-02", 45, 54, 3),
                                        ("roll-reference-compare-01", 54, 56, 2),
                                        ("roll-reference-compare-01", 116, 121, 3)):
            path = args.wrist_data / name
            frames = read(path / "flight-01/track.json")[first:last+1]
            t = np.array([r["t_s"] for r in frames])
            xy = np.array([r["uw_cm"] for r in frames]) / 100
            angles = read(path / "result.json")["final"]
            key = f"{name}-f{first}"
            records[key] = compare(key, (t, xy), [angles[j] for j in ARM_JOINTS], init, env, level, args.out)
            records[key]["clear_frame_range"] = [first, last]
        ann = read(args.release / "release-analysis.json")
        with np.load(args.release / ann["center_file"]) as c, np.load(args.release / "capture.npz") as z:
            side_stamps = z["side_host_s"]
            ts = z["wrist_host_s"] - float(z["manual_done_host_s"])
            ids = np.flatnonzero(ts > ann["release_bracket_relative_to_enter_s"][1])
            det = z["det"][ids]
            if not (det[:, 3] > 0).all():
                raise ValueError("Missing post-release detections")
            h = np.column_stack((det[:, :2], np.ones(len(det)))) @ c["centroid_homography"].T
            center = np.median(c["centered_centroid_uw_cm"][c["t"] > c["marker_times_s"][0]-1], axis=0)
            xy = (h[:, :2]/h[:, 2:] + [0, c["centroid_w_offset_cm"]] - center) / 100
            q = c["home_deg"][[list(c["joint_names"]).index(j) for j in ARM_JOINTS]]
        key = "nov27-release"
        records[key] = compare(key, (ts[ids], xy), q, 5, env, level, args.out, session_level=True)
        records[key]["side_ball_check"] = side_ball_check(args.release, side_stamps, ann["side_contact_to_separation_frame_indices"][1]+1)
        records[key]["clear_frame_range"] = [int(ids[0]), int(ids[-1])]
        records[key]["release_bracket_relative_to_enter_s"] = ann["release_bracket_relative_to_enter_s"]
        records[key]["max_measured_excursion_from_forecast_start_mm"] = float(np.max(np.linalg.norm(xy[4:]-xy[4], axis=1))*1000)
        report = dict(level_reference=str(ref), release_source=str(args.release),
                      prior_level_assumption="Prior operator-confirmed stationary center defines effective up, shared across trials. Absolute surface tilt was not measured.",
                      basis="u right, w toward tip. Constant measured joint pose; unchanged fan contacts; no force fitting. Velocities inferred from leading visible samples only; unknown spin tested at rolling and zero starts. Stop scoring at projected geometric edge.",
                      records=records)
        (args.out / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    finally:
        env.close()


if __name__ == "__main__":
    main()
