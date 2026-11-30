"""Replay right-side releases and screen short, positive encoder excursions in MuJoCo."""
import json
from pathlib import Path

import numpy as np

from kinematic_replay import prescribed_motion
from rolling_bias_transfer import DT, simulate as simulate_breakaway
from sim.env import BalanceEnv, follower_angles
from sim.fan_tray import edge_radius

ROOT = Path(__file__).resolve().parent
DEG = 360 / 4095


def tray_grade(q):
    with np.load(ROOT / "nov30-height-correction.npz") as z:
        handle, tip, left, right = z["height_handle_tip_left_right_mm"]
        delta = q - z["base_deg"]
        return (np.degrees(np.arctan2([right-left, tip-handle], z["span_mm"]))
                + np.array([delta[4], -sum(delta[1:4])]))


def run_path(env, pose, grade, times, roll_delta, xy):
    angles = np.tile(pose, (len(times), 1))
    angles[:, 4] += roll_delta * DEG
    q = np.stack([follower_angles(row) for row in angles])
    t, position, edge = prescribed_motion(env, times, q, xy / 1000, grade)
    return t, position * 1000, edge


def recorded(name, pose):
    with np.load(ROOT / (name + ".npz")) as z:
        start = z["action_start_host_s"]
        t = z["host_s"] - start
        active = (t >= 0) & ~np.isin(z["phase"], ["baseline", "observe"])
        ft = z["frame_host_s"] - start - .04
        xy = z["xy_mm"]
        baseline = (z["phase"] == "baseline") & (ft > -2)
        valid = active & np.r_[True, np.diff(ft) > 0] & (ft >= 0) & np.isfinite(xy).all(axis=1)
        raw = z["present"][active]
        return (z.get("launch_q_deg", pose), t[active], raw-raw[0],
                np.median(xy[baseline], axis=0), ft[valid], xy[valid])


def candidate(bench, amplitude, reverse_command):
    # Scale the *measured* positive excursion, keeping both observed movement
    # durations and the lag from the return command to measured reversal.
    rise = bench["phase"] == "raise1"
    fall = bench["phase"] == "return1"
    t = bench["t"]
    r = bench["present"].astype(float)
    up = (r[rise] - r[rise][0]) / np.ptp(r[rise])
    down = (r[fall] - r[fall][-1]) / np.ptp(r[fall])
    grid = np.arange(313) / 30
    return grid, amplitude * np.minimum(np.interp(grid, t[rise]-t[rise][0], up),
                                       np.interp(grid-reverse_command, t[fall]-t[fall][0], down))


def score(t, xy, edge):
    radius = np.linalg.norm(xy, axis=1)
    tail = t >= 8.4
    full = t[-1] >= 10.4 and edge is None
    last_r = float(radius[tail].max()) if full else None
    last_v = float(np.linalg.norm(np.gradient(xy, t, axis=0)[tail], axis=1).max()) if full else None
    return dict(max_radius_mm=float(radius.max()), last2_radius_mm=last_r, last2_speed_mm_s=last_v,
                edge_s=edge, success=bool(full and radius.max() < 20 and last_r <= 6 and last_v < 3))


def hybrid_path(q, ts, raw, initial, model):
    grid = np.arange(round(ts[-1] / DT) + 1) * DT
    grade = tray_grade(q) if model["table_grade"] else np.array([
        q[4] - model["reference"][4], -sum(q[1:4] - model["reference"][1:4])
    ])
    angles = np.tile(grade, (len(grid), 1))
    angles[:, 0] += np.interp(grid, ts, raw) * DEG
    bias = np.asarray(model["bias"])
    path = simulate_breakaway(grid, angles, initial, np.zeros(2), bias[None, :],
                              model["drag"], model["static"], bias)[:, 0]
    boundary = np.array([1000 * edge_radius(np.arctan2(y, x)) for x, y in path])
    outside = np.flatnonzero(np.linalg.norm(path, axis=1) >= boundary)
    if len(outside):
        i = outside[0]
        return grid[:i+1], path[:i+1], float(grid[i])
    return grid, path, None


def hybrid_screen(records, paths, pose):
    fit = json.loads((ROOT / "contact-pose-transfer.json").read_text())
    static, drag, br, bt, _, _ = fit["common_encoder_reference"]["uniform"]["parameter"]
    results = []
    for measured in (True, False):
        model = dict(table_grade=measured, static=static, drag=drag,
                     bias=[0., 0.] if measured else [br, bt], reference=fit["common_reference_deg"])
        references = []
        for name, (q, ts, raw, initial, ft, obs) in records.items():
            t, path, edge = hybrid_path(q, ts, raw, initial, model)
            use = ft <= t[-1]
            ft, obs = ft[use], obs[use]
            pred = np.column_stack([np.interp(ft, t, col) for col in path.T])
            references.append(dict(source=name, edge_s=edge, compared_frames=len(ft),
                                   last_compared_s=float(ft[-1]), rms_mm=float(np.mean(np.sum((pred-obs)**2, axis=1))**.5),
                                   final_predicted_delta_mm=(pred[-1]-initial).tolist(),
                                   final_actual_delta_mm=(obs[-1]-initial).tolist()))
        cases = []
        for amp, reverse, ts, raw in paths:
            t, path, edge = hybrid_path(pose, ts, raw, np.array([9., 0.]), model)
            cases.append(dict(peak_counts=amp, reverse_command_s=reverse, **score(t, path, edge)))
        results.append(dict(model=model, references=references, candidates=cases))
    return results


def screen():
    with np.load(ROOT / "nov30-adjacent-starts.npz") as z:
        pose = z["rest_pose_samples"][-1]
    records = {name: recorded(name, pose) for name in ("nov30-right-return-real", "right-active-braking")}
    with np.load(ROOT / "mid-excursion-empty.npz") as z:
        paths = [(amp, rev, *candidate(z, amp, rev)) for amp in (5, 8, 11) for rev in (.20, .35, .50)]
    with np.load(ROOT / "nov30-direct-empty.npz") as z:
        bench_paths = []
        for seq in np.unique(z["sequence"]):
            m = z["sequence"] == seq
            raw, t = z["present"][m], z["t"][m]
            bench_paths.append((z["start_pose"][seq], np.r_[t, 10.4], np.r_[raw, raw[-1]]-raw[0]))
    verification, candidates, bench_results = [], [], []
    # Published equivalent rolling resistance and a higher resistance sensitivity case.
    for resistance in (.6268, .9564, 1.3):
        env = BalanceEnv(tray="fan", wrist_model="my_follower", measured_mount=True)
        try:
            ids = [env.ball_geom, *env.contact_geoms]
            env.m.geom_condim[ids] = 6
            env.m.geom_friction[ids, 2] = env.ball_radius * np.tan(np.radians(resistance))
            for name, (q, ts, raw, initial, ft, measured) in records.items():
                t, xy, edge = run_path(env, q, tray_grade(q), ts, raw, initial)
                eligible = ft <= t[-1]
                pred = np.column_stack([np.interp(ft[eligible], t, col) for col in xy.T])
                obs = measured[eligible]
                error = np.linalg.norm(pred-obs, axis=1)
                verification.append(dict(source=name, resistance_deg=resistance, simulated_edge_s=edge,
                    last_compared_s=float(ft[eligible][-1]), compared_frames=int(eligible.sum()),
                    available_frames=len(ft), rmse_mm=float(np.sqrt(np.mean(error**2))),
                    simulated_last_delta_mm=(pred[-1]-initial).tolist(),
                    measured_last_delta_mm=(obs[-1]-initial).tolist()))
            for seq, (q, ts, raw) in enumerate(bench_paths):
                t, xy, edge = run_path(env, q, tray_grade(q), ts, raw, np.array([9., 0.]))
                bench_results.append(dict(sequence=seq, resistance_deg=resistance, **score(t, xy, edge)))
            for amp, rev, ts, raw in paths:
                t, xy, edge = run_path(env, pose, tray_grade(pose), ts, raw, np.array([9., 0.]))
                candidates.append(dict(resistance_deg=resistance, peak_counts=amp, reverse_command_s=rev,
                                       **score(t, xy, edge)))
        finally:
            env.close()
    threshold_cases = hybrid_screen(records, paths, pose)
    for case in threshold_cases:
        case["measured_bench"] = []
        for seq, (q, ts, raw) in enumerate(bench_paths):
            t, xy, edge = hybrid_path(q, ts, raw, np.array([9., 0.]), case["model"])
            case["measured_bench"].append(dict(sequence=seq, **score(t, xy, edge)))
    return dict(assumptions="Five fixed launch angles except wrist roll. Full-span table grade extrapolated "
                "to local ball contact; transfer to the older trial also assumes unchanged mounting. "
                "Receipt time minus 40 ms. Down/up control records use their own camera coordinates. "
                "Candidate starts 9 mm right, at rest, with current five-axis pose. Candidate encoder paths "
                "scale and time-shift raise1/return1 in mid-excursion-empty; these are requested bench "
                "responses, not verified responses at the current preload. Hybrid cases reuse prior static/rolling thresholds with either table-derived grade or the historical encoder reference. No camera feedback or manual impulse.",
                current_grade_right_tip_deg=tray_grade(pose).tolist(), reference_replay=verification,
                candidates=candidates, measured_bench=bench_results, static_and_rolling=threshold_cases)


if __name__ == "__main__":
    print(json.dumps(screen(), indent=2, allow_nan=False))
