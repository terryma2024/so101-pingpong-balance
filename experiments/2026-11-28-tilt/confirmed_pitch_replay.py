"""Replace the pitch trajectory after confirmed tipward motion and score the difference through the real stop."""

import json

import numpy as np

from daylight_grade_transfer import trace
from kinematic_replay import prescribed_motion
from launch_visual_confirmation import motion_score, ROOT
from sim.env import BalanceEnv, follower_angles


def trigger(name, threshold):
    with np.load(ROOT / f"{name}.npz") as z:
        t = z["host_s"] - z["action_start_host_s"]
        frame = z["frame_host_s"]
        y = z["xy_mm"][:, 1]
        end = t[z["phase"] == "observe"][0]
        baseline = (t >= -1.5) & (t < 0) & np.r_[True, np.diff(frame)>0]
        upper = float(np.max(y[baseline]))
    time, support = motion_score(name, end)
    rows = np.searchsorted(t, time)
    # A lateral launch alone is insufficient evidence to raise the tip.
    eligible = (support >= threshold) & (y[rows] > upper)
    return float(time[eligible][0]) if eligible.any() else None


def simulate(times, poses, xy0, resistance, sample_at):
    env = BalanceEnv(tray="fan", wrist_model="my_follower", measured_mount=True)
    try:
        if resistance > 0:
            contacts = [env.ball_geom, *env.contact_geoms]
            env.m.geom_condim[contacts] = 6
            env.m.geom_friction[contacts, 2] = env.ball_radius * np.tan(np.radians(resistance))
        q = np.stack([follower_angles(p) for p in poses])
        grid, path, edge = prescribed_motion(env, times, q, xy0/1000)
    finally:
        env.close()
    if edge is not None and edge < sample_at[-1]:
        return None, float(edge)
    return 1000 * np.stack([np.interp(sample_at, grid, col) for col in path.T], axis=1), None


def replay(name, threshold):
    trigger_s = trigger(name, threshold)
    t, q, frame, obs, xy0 = trace(name)
    result = dict(trigger_s=trigger_s, last_observed_exposure_s=float(frame[-1]),
                  actual_last_xy_mm=obs[-1].tolist(), measured_peak_radius_mm=float(np.linalg.norm(obs, axis=1).max()))
    if trigger_s is None:
        return result
    variants = []
    for resistance in (0., .6268, .9564):
        original, original_edge = simulate(t, q, xy0, resistance, frame)
        with np.load(ROOT / "advanced-pitch-preload.npz") as bench:
            for seq in (2, 4):
                select = bench["sequence"] == seq
                bt, value, phase = bench["t"][select], bench["present"][select], bench["phase"][select]
                bt -= bt[phase == "lift"][0]
                delta = value - np.median(value[phase == "hold"])
                alternative = q.copy()
                alternative[:, 3] = q[0, 3] + np.interp(t-trigger_s, bt[bt >= 0], delta[bt >= 0], left=0)*360/4095
                predicted, alternate_edge = simulate(t, alternative, xy0, resistance, frame)
                if original_edge is not None or alternate_edge is not None:
                    variants.append(dict(resistance_deg=resistance, pulse=seq,
                                         original_edge_s=original_edge, alternative_edge_s=alternate_edge))
                    continue
                anchored = obs + predicted - original
                variants.append(dict(resistance_deg=resistance, pulse=seq, last_xy_mm=anchored[-1].tolist(),
                                     peak_radius_mm=float(np.linalg.norm(anchored, axis=1).max())))
    result["differential_replays"] = variants
    return result


if __name__ == "__main__":
    threshold = json.loads((ROOT/"launch-visual-confirmation.json").read_text())["threshold_mm"]
    cases = ("center-step-real", "center-early-real", "daylight-roundtrip-real", "daylight-paired-real", "advanced-preload-real")
    print(json.dumps(dict(threshold_mm=threshold, trials={n: replay(n, threshold) for n in cases},
                          assumptions="Recorded roll trajectory unchanged, either measured 2322-preload pulse replaces original pitch; counterfactual = observed + simulated difference. No extrapolation beyond comparable camera frames. Gate uses only control-loop samples; tip must also exceed its pre-action baseline maximum."),
                     indent=2, allow_nan=False))
