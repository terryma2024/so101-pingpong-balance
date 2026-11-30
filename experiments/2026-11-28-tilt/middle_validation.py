"""Score frozen breakaway and short-horizon models on the independent middle pulse."""

import json

import numpy as np

from direct_brake_distance import braking_windows
from direct_return_screen import DEG, tray_grade
from intermediate_release import ROOT, load_roll, paths
from kinematic_replay import prescribed_motion
from receding_return import recorded_forecasts
from rolling_bias_transfer import score
from rolling_horizon import forecasts
from sim.env import BalanceEnv, follower_angles


def brake_replay(name, trigger, tip_trigger, center, joined=None):
    """Pair each candidate with the unmodified loaded trace at identical initial velocity."""
    with np.load(ROOT / (name + ".npz")) as z:
        origin = z["action_start_host_s"]
        received = z["host_s"] - origin
        frames = z["frame_host_s"] - origin - 0.04
        active = ~np.isin(z["phase"], ["baseline", "observe"])
        fresh = (
            active
            & np.r_[True, np.diff(frames) > 0]
            & np.isfinite(z["xy_mm"]).all(axis=1)
        )
        history = fresh & (received <= trigger)
        latest = frames[history][-1]
        history &= frames >= latest - 0.30
        velocity = np.polyfit(frames[history] - latest, z["xy_mm"][history], 1)[0]
        initial = z["xy_mm"][history][-1] + (trigger - latest) * velocity
        end = frames[fresh][-1]
        grid = np.linspace(trigger, end, int(np.ceil((end - trigger) * 120)) + 1)
        observed = np.column_stack(
            [np.interp(grid, frames[fresh], col[fresh]) for col in z["xy_mm"].T]
        )
        pose = np.tile(z["launch_q_deg"], (len(grid), 1))
        pose[:, 4] += DEG * (
            np.interp(grid, received[active], z["present"][active])
            - z["present"][active][0]
        )
    profiles = [(0, -1, np.zeros_like(grid), np.zeros_like(grid))]
    if joined is None:
        variants = {}
        with np.load(ROOT / "nov30-short-boost-empty.npz") as bench:
            for seq in np.unique(bench["sequence"]):
                take = (bench["sequence"] == seq) & (bench["phase"] != "baseline")
                t = bench["t"][take]
                roll = bench["present"][take]
                variants[int(seq)] = np.interp(grid - trigger, t - t[0], roll - roll[0])
        pitch_options = {-1: np.zeros_like(grid)}
        with np.load(ROOT / "nov30-countergrade-empty.npz") as bench:
            for seq in np.unique(bench["sequence"]):
                take = bench["sequence"] == seq
                first = np.flatnonzero(take & (bench["phase"] == "countergrade"))[0]
                take &= np.arange(len(take)) >= first
                t = bench["t"][take] - bench["t"][first]
                pitch = bench["pitch_present"][take] - bench["pitch_present"][first]
                pitch_options[int(seq)] = np.interp(
                    grid - tip_trigger, t, pitch, left=0
                )
        profiles.extend(
            (seq, pitch_seq, roll_delta, pitch_delta)
            for seq, roll_delta in variants.items()
            for pitch_seq, pitch_delta in pitch_options.items()
        )
    else:
        with np.load(joined) as bench:
            for i in np.unique(bench["sequence"]):
                if not bench["passed"][i]:
                    continue
                take = bench["sequence"] == i
                offsets = []
                for field, axis in (("present", 4), ("pitch_present", 3)):
                    actual = np.interp(grid, bench["t"][take], bench[field][take])
                    offsets.append(
                        actual - actual[0] - (pose[:, axis] - pose[0, axis]) / DEG
                    )
                profiles.append((int(i) + 1, int(i) + 1, *offsets))
    env = BalanceEnv(tray="fan", wrist_model="my_follower", measured_mount=True)
    results = []
    try:
        ids = [env.ball_geom, *env.contact_geoms]
        env.m.geom_condim[ids] = 6
        for drag in (0.0, 0.6268, 0.9564):
            env.m.geom_friction[ids, 2] = env.ball_radius * np.tan(np.radians(drag))
            for seq, pitch_seq, extra, pitch_delta in profiles:
                q = pose.copy()
                q[:, 4] += DEG * extra
                q[:, 3] += DEG * pitch_delta
                sim_t, xy, edge = prescribed_motion(
                    env,
                    grid - trigger,
                    np.stack([follower_angles(row) for row in q]),
                    initial / 1000,
                    tray_grade(q[0]),
                    rolling_velocity=velocity / 1000,
                )
                if edge is not None:
                    raise ValueError("Replay left fan before measured guard")
                path = (
                    np.column_stack(
                        [np.interp(grid - trigger, sim_t, col) for col in xy.T]
                    )
                    * 1000
                )
                if seq == 0:
                    reference = path
                    continue
                corrected = observed - center + path - reference
                results.append(
                    dict(
                        resistance_deg=drag,
                        roll_sequence=seq,
                        pitch_sequence=pitch_seq,
                        end_xy_mm=corrected[-1].tolist(),
                        end_radius_mm=float(np.linalg.norm(corrected[-1])),
                    )
                )
    finally:
        env.close()
    return dict(
        roll_trigger_receipt_s=float(trigger),
        pitch_trigger_receipt_s=float(tip_trigger),
        end_exposure_s=float(end),
        measured_end_radius_mm=float(np.linalg.norm(observed[-1] - center)),
        cases=results,
        assumptions=(
            "Use paired axes from each complete joined empty-fan run. Keep the measured real ball state and wrist angle at the first visual trigger, then replace their subsequent wrist angle changes. Both visual triggers come from the original release, and later ball feedback is not simulated. Compare at last pre-guard exposure only."
            if joined is not None
            else "Conditional difference replay. Keep observed disturbances and add the measured "
            "relative excursion from each earlier short negative roll. Optionally add each measured pitch response aligned to countergrade command when two actual frames show 1 mm tip drift. Pitch sequence -1 holds pitch. The trigger comes from the original trace, so feedback after the first intervention is approximate. Velocity from trailing 0.30 s of "
            "frames available at trigger. Assumes the bench response transfers to the new starting goal "
            "and preload. No second physical command was sent. Scores end position, not settling."
        ),
    )


def evaluate():
    name = "nov30-middle-real"
    fit = json.loads((ROOT / "nov30-intermediate-release.json").read_text())
    prior = json.loads((ROOT / "nov30-rolling-horizon.json").read_text())
    drag = str(prior["selected_resistance_deg"])
    params = np.array(fit["near_fit_parameters"])
    t, angles, ft, xy = load_roll(name)
    prediction = paths(t, angles, params)
    errors, end = score(t, prediction, ft, xy)

    env = BalanceEnv(tray="fan", wrist_model="my_follower", measured_mount=True)
    try:
        rows = forecasts(name, env)
    finally:
        env.close()
    observer = recorded_forecasts(name, np.array(fit["best_parameters"]), params, rows)
    methods = ["constant_velocity", f"hold_{drag}", f"bench_{drag}", drag]
    short_errors = {
        key: float(
            np.mean([np.sum((np.array(r[key]) - r["observed_mm"]) ** 2) for r in rows])
            ** 0.5
        )
        for key in methods
    }

    with np.load(ROOT / "nov30-short-boost-real.npz") as z:
        center = np.median(z["xy_mm"][z["phase"] == "baseline"], axis=0)
    with np.load(ROOT / (name + ".npz")) as z:
        origin = z["action_start_host_s"]
        ticks = z["host_s"] - origin
        frames = z["frame_host_s"] - origin
        active = ~np.isin(z["phase"], ["baseline", "observe"])
        fresh = np.r_[True, np.diff(frames) > 0] & np.isfinite(z["xy_mm"]).all(axis=1)
        received = np.flatnonzero(active & fresh)
        base = np.median(z["xy_mm"][fresh & (z["phase"] == "baseline")], axis=0)
        left = base[0] - z["xy_mm"][received, 0]
        pair = np.flatnonzero((left[1:] >= 0.98) & (left[:-1] >= 0.98))[0] + 1
        signal = received[pair]
        tip = z["xy_mm"][received, 1] - base[1]
        tip_pair = np.flatnonzero((tip[1:] >= 1) & (tip[:-1] >= 1))[0] + 1
        tip_trigger = ticks[received[tip_pair]]
        windows = braking_windows(frames, ticks, z["xy_mm"] - center, fresh, received)
        roll = z["present"][active]
        pitch = z["pitch_present"][active]
        events = {
            "roll_start_peak_end": [int(roll[0]), int(roll.max()), int(roll[-1])],
            "pitch_span_counts": int(np.ptp(pitch)),
            "roll_turnover_s": float(ticks[active][1:][np.diff(roll) < 0][0]),
            "two_fresh_frames_left_by_0.98_mm_receipt_s": float(ticks[signal]),
            "left_by_3mm_receipt_s": float(ticks[received[left >= 3][0]]),
            "first_received_inside_6mm_s": float(
                ticks[
                    received[
                        np.linalg.norm(z["xy_mm"][received] - center, axis=1) <= 6
                    ][0]
                ]
            ),
        }
    return {
        "release": name,
        "peak_inferred_grade_deg": float(np.linalg.norm(angles, axis=1).max()),
        "breakaway_model_end_displacements_mm": end.tolist(),
        "breakaway_model_rmse_mm": errors.tolist(),
        "conditional_negative_roll": brake_replay(
            name,
            events["two_fresh_frames_left_by_0.98_mm_receipt_s"],
            tip_trigger,
            center,
        ),
        "events": events,
        "braking_windows": windows,
        "forecast_frames": len(rows),
        "frozen_resistance_deg": float(drag),
        "forecast_rmse_mm": short_errors,
        "contact_observer_rmse_mm": observer["rmse_mm"],
        "assumptions": "One independent release. Short forecasts score the same overlapping future frames. "
        "Contact and resistance parameters predate this trial. Only the plain numeric forecast key uses future encoders. "
        "Motor and visual events use controller receipt time. Braking windows extrapolate current velocity along "
        "a straight line to the far side of the 6 mm disk, excluding camera and motor delay.",
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--joined", help="archive of joined empty-tray roll and pitch responses"
    )
    args = parser.parse_args()
    if args.joined:
        previous = json.loads((ROOT / "nov30-middle-validation.json").read_text())[
            "conditional_negative_roll"
        ]
        center = json.loads((ROOT / "nov30-middle-real.json").read_text())["center_mm"]
        result = brake_replay(
            "nov30-middle-real",
            previous["roll_trigger_receipt_s"],
            previous["pitch_trigger_receipt_s"],
            center,
            args.joined,
        )
    else:
        result = evaluate()
    print(json.dumps(result, indent=2, allow_nan=False))
