"""Estimate short-horizon ball motion relative to a stationary launch using wrist encoders."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from rolling_bias_transfer import GAIN, track
from servo_brake_transfer import BALL_TRIALS

ROOT = Path(__file__).resolve().parent
TEST = "near-threshold-active"


def make_samples(name, damping, delay, use_rates):
    dt = .005
    with np.load(ROOT / f"{name}.npz") as z:
        start = z["action_start_host_s"]
        frame, xy = track(z, "wrist_detection", start)
        frame -= .040  # Midpoint of the measured 35–45 ms wrist delay.
        mt = z["host_s"] - start
        end = mt[z["phase"] == "observe"][0]
        origin = np.median(xy[(frame < 0) & (frame > -2)], axis=0)
        valid = (frame > 0) & (frame < end - .040)
        t = np.arange(0, frame[valid][-1] + 2*dt, dt)
        cols = []
        for key in ("present", "pitch_present"):
            if key in z:
                raw = z[key]
                cols.append((np.interp(t-delay, mt, raw) - raw[0]) * 360/4095)
            else:
                cols.append(np.zeros_like(t))
        if use_rates:
            cols.extend([.1*np.gradient(axis, dt) for axis in cols.copy()])
    # Integrate the response to each feature, then regress positions directly.
    velocity = np.zeros(len(cols))
    position = np.zeros(len(cols))
    history = []
    for inputs in np.column_stack(cols):
        history.append(position.copy())
        acceleration = inputs - damping*velocity
        position += dt*velocity + .5*dt**2*acceleration
        velocity += dt*acceleration
    features = np.column_stack([np.interp(frame[valid], t, axis) for axis in np.array(history).T])
    return features, xy[valid] - origin


def fit(samples, indices, penalty):
    # Equal trial weights. Shrink unidentifiable cross-axis gains toward pure rolling.
    x = np.vstack([samples[i][0] / np.sqrt(len(samples[i][0])) for i in indices])
    y = np.vstack([samples[i][1] / np.sqrt(len(samples[i][1])) for i in indices])
    prior = np.zeros((x.shape[1], 2))
    prior[0, 0], prior[1, 1] = -GAIN, GAIN
    return np.linalg.solve(x.T @ x + penalty*np.eye(len(prior)), x.T @ y + penalty*prior)


def score(sample, gains):
    x, y = sample
    pred = x @ gains
    return dict(rmse_mm=float(np.mean(np.sum((pred-y)**2, axis=1))**.5),
                measured_end_change_mm=y[-1].tolist(), predicted_end_change_mm=pred[-1].tolist())


def evaluate():
    best = None
    for damping, delay, rates in itertools.product((0., 1., 3., 6.), (0., .05, .10, .20), (False, True)):
        samples = [make_samples(name, damping, delay, rates) for name in BALL_TRIALS]
        for penalty in (1e-5, .0001, .001, .01):
            errors = [score(samples[i], fit(samples, [j for j in range(3) if j != i], penalty))["rmse_mm"]
                      for i in range(3)]
            if best is None or np.mean(errors) < best[0]:
                best = np.mean(errors), damping, delay, rates, penalty, errors
    _, damping, delay, rates, penalty, errors = best
    samples = [make_samples(name, damping, delay, rates) for name in BALL_TRIALS]
    gains = fit(samples, range(3), penalty)
    return dict(training=list(BALL_TRIALS), test=TEST, tuning_leave_one_trial_out_rmse_mm=errors,
                damping_per_s=damping, encoder_delay_s=delay, use_scaled_rate_features=rates,
                ridge_penalty=penalty, gain_rows_roll_pitch_columns_right_tip=gains.tolist(),
                evaluation=score(make_samples(TEST, damping, delay, rates), gains),
                limitations="Short-horizon local response assumes the ball starts stationary. Static friction and sustained equilibrium are not identified. The test trajectory was available before this model family was chosen; its samples are excluded from fitting and parameter selection.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(evaluate(), indent=2, allow_nan=False) + "\n")
