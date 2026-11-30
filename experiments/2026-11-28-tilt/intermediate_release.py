"""Fit a breakaway model to the two direct releases; check the independent paired release."""

import itertools
import json

import numpy as np
from direct_return_screen import DEG, ROOT, tray_grade
from intermediate_roll import screen_command
from rolling_bias_transfer import DT, score, simulate

WEAK = "nov30-direct-right-real"
STRONG = "nov30-direct-extended-real"
HOLDOUT = "nov30-countergrade-real"


def load_roll(name):
    with np.load(ROOT / f"{name}.npz") as z:
        start = z["action_start_host_s"]
        active = ~np.isin(z["phase"], ["baseline", "observe"])
        ticks = z["host_s"][active] - start
        enc = np.c_[z["present"][active], -z["pitch_present"][active]]
        q = z["launch_q_deg"] if "launch_q_deg" in z else z["matched_empty_q_deg"]
        xy = z["xy_mm"]
        frames = z["frame_host_s"] - start - 0.04
        unique = np.r_[True, np.diff(frames) > 0] & np.isfinite(xy).all(axis=1)
        initial = np.median(xy[unique & (z["phase"] == "baseline")], axis=0)
        keep = unique & active & (frames >= 0)
        times = np.arange(int(np.ceil(ticks[-1] / DT)) + 1) * DT
        angles = tray_grade(q) + DEG * np.column_stack(
            [np.interp(times, ticks, v - v[0]) for v in enc.T]
        )
        return times, angles, frames[keep], xy[keep] - initial


def paths(times, angles, params):
    threshold, resistance, bx, by = params.T
    return simulate(
        times,
        angles,
        [0.0, 0.0],
        [0.0, 0.0],
        np.c_[bx, by],
        resistance,
        threshold,
        np.zeros(2),
    )


def run():
    _, weak_angles, _, weak_xy = load_roll(WEAK)
    strong_t, strong_angles, strong_ft, strong_xy = load_roll(STRONG)
    # Require the measured no-motion trial to stay below breakaway. Fit the
    # rolling acceleration and resistance only on the independent strong pulse.
    weak_max = float(np.linalg.norm(weak_angles, axis=1).max())
    strong_max = float(np.linalg.norm(strong_angles, axis=1).max())
    thresholds = np.arange(np.ceil(weak_max * 20) / 20, strong_max, 0.05)
    params = np.array(
        list(
            itertools.product(
                thresholds,
                (0.0, 0.15, 0.30, 0.6268, 0.9564),
                np.arange(-4, 5) / 5,
                np.arange(-4, 5) / 5,
            )
        )
    )
    simulations = paths(strong_t, strong_angles, params)
    error, _ = score(strong_t, simulations, strong_ft, strong_xy)
    best = np.argmin(error)
    param = params[best]
    check_t, check_angles, check_ft, check_xy = load_roll(HOLDOUT)
    check = paths(check_t, check_angles, param[None, :])
    err, last = score(check_t, check, check_ft, check_xy)
    # Propagate near-fit contact parameters, with the nominal identified servo.
    selected = params[error <= error[best] + 0.30]
    servo = json.loads((ROOT / "nov30-intermediate-roll.json").read_text())
    cmd = servo["shortlist"][0]
    cases = []
    with np.load(ROOT / "nov30-countergrade-empty.npz") as z:
        poses = z["start_pose"]
        starts = [z["present"][z["sequence"] == i][0] for i in range(len(poses))]
    with np.load(ROOT / "nov30-short-boost-real.npz") as z:
        center = np.median(z["xy_mm"][z["phase"] == "baseline"], axis=0)
    for start in sorted(set(starts)):
        q = poses[starts.index(start)]
        t, roll = screen_command(
            np.array(servo["best_parameters"]),
            cmd["cap"],
            cmd["brake_at"],
            cmd["deadline_s"],
            start,
            cmd["brake_goal"],
            cmd["one_home_correction"],
        )
        clock = np.arange(round(10.4 / DT) + 1) * DT
        grades = np.tile(tray_grade(q), (len(clock), 1))
        grades[:, 0] += DEG * np.interp(clock, t, roll - start)
        trajectories = paths(clock, grades, selected) + np.array([9.0, 0.0])
        radius = np.linalg.norm(trajectories, axis=2)
        tail = clock >= 8.4
        speed = np.linalg.norm(np.diff(trajectories, axis=0) / DT, axis=2)
        stable = (radius[tail].max(axis=0) <= 6) & (speed[tail[1:]].max(axis=0) < 3)
        crossing = np.linalg.norm(trajectories + center, axis=2) >= 20
        before_stop = ~np.maximum.accumulate(
            np.vstack([np.zeros_like(crossing[:1]), crossing[:-1]]), axis=0
        )
        guard = crossing.any(axis=0)
        moved = (before_stop & (9.0 - trajectories[:, :, 0] >= 3)).any(axis=0)
        cases.append(
            {
                "start_count": int(start),
                "grade_deg": grades[0].tolist(),
                "weak_or_no_onset": int((~moved).sum()),
                "left_at_least_3mm": int(moved.sum()),
                "reached_guard": int(guard.sum()),
                "settled_without_guard": int((stable & ~guard).sum()),
                "near_fit_cases": len(selected),
            }
        )
    return {
        "train_quiet": WEAK,
        "train_moving": STRONG,
        "holdout": HOLDOUT,
        "quiet_observed_max_excursion_mm": float(np.linalg.norm(weak_xy, axis=1).max()),
        "quiet_peak_grade_deg": weak_max,
        "moving_peak_grade_deg": strong_max,
        "parameter_order": [
            "static_grade_deg",
            "rolling_resistance_deg",
            "rolling_grade_bias_x_deg",
            "rolling_grade_bias_y_deg",
        ],
        "best_parameters": param.tolist(),
        "near_fit_parameters": selected.tolist(),
        "fit_rmse_mm": float(error[best]),
        "holdout_rmse_mm": float(err[0]),
        "holdout_end_s": float(check_ft[-1]),
        "holdout_predicted_displacement_mm": last[0].tolist(),
        "holdout_observed_displacement_mm": check_xy[-1].tolist(),
        "assumptions": "Fit the observed planar displacement on the stronger single roll using measured encoders. Constrain the breakaway grade with the quiet release. For holdout, freeze all contact parameters and replay measured roll AND pitch. For the middle pulse, hold pitch constant, simulate the nominal actuator model and propagate contact fits within 0.30 mm of best training RMSE. Hold the last simulated actuator position after 3 s. Right release at (9,0) mm from physical center. Future visual brake and actuator scatter are excluded. Correlated grid points, not success probabilities.",
        "middle_pulse_forecast": cases,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
