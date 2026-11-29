"""Evaluate causal forecasts of longitudinal displacement over the measured pitch startup delay."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
TRAIN = ("center-step-real", "center-early-real", "daylight-roundtrip-real")
HELD_OUT = "daylight-paired-real"
HORIZON = .30


def observations(name):
    with np.load(ROOT / f"{name}.npz") as z:
        motor = z["host_s"] - z["action_start_host_s"]
        stop = motor[z["phase"] == "observe"][0]
        t = z["wrist_host_s"] - z["action_start_host_s"]
        xy = z["wrist_silhouette_mm"]
        valid = np.isfinite(xy).all(axis=1) & (t <= stop)
        t, xy = t[valid], xy[valid]
        base = np.median(xy[(t >= -2.) & (t < 0)], axis=0)
    return t, xy - base


def sample(name, window):
    t, xy = observations(name)
    records = []
    for i, (now, pos) in enumerate(zip(t, xy)):
        if now < -1.6 or now + HORIZON > t[-1]:
            continue
        history = (t >= now-window) & (t <= now)
        times = t[history]
        if len(times) < 3 or now-times[0] < .10 or np.diff(times).max() > .15:
            continue
        # Use only frames already received. Interpolated future observations are scoring labels.
        future = now + HORIZON
        j = np.searchsorted(t, future)
        if t[j] - t[j-1] > .15:
            continue
        centered = times - times.mean()
        vel = centered @ xy[history] / (centered @ centered)
        future_y = np.interp(future, t, xy[:, 1])
        records.append((now, *pos, *vel, future_y))
    return np.array(records)


def features(rows):
    _, x, y, vx, vy, _ = rows.T
    # Static contacts do not inherit the moving-ball acceleration.
    moving = (np.hypot(x, y) > 1.) & (np.hypot(vx, vy) > 3.)
    return np.column_stack((moving, np.where(moving, vx, 0.), np.where(moving, vy, 0.)))


def fit(training):
    # Each release contributes equal total weight despite different lengths.
    design, residual = [], []
    for rows in training:
        rows = rows[rows[:, 0] >= 0]
        weight = 1 / np.sqrt(len(rows))
        design.extend(weight * features(rows))
        residual.extend(weight * (rows[:, 5] - rows[:, 2] - HORIZON * rows[:, 4]))
    return np.linalg.lstsq(design, residual, rcond=None)[0]


def predict(rows, weights):
    return rows[:, 2] + HORIZON * rows[:, 4] + features(rows) @ weights


def score(rows, prediction):
    actual = rows[:, 5]
    active = rows[:, 0] >= 0
    static = rows[:, 0] < -HORIZON
    hit = np.flatnonzero(active & (prediction >= 3))
    return dict(active_samples=int(sum(active)),
                rmse_mm=float(np.sqrt(np.mean((prediction[active]-actual[active])**2))),
                worst_underestimate_mm=float(max(0, np.max(actual[active]-prediction[active]))),
                static_false_alarm_frames=int(sum(static & (prediction >= 3))),
                static_frames=int(sum(static)), first_3mm_forecast_s=None if not len(hit) else float(rows[hit[0], 0]),
                observed_at_forecast_horizon_mm=None if not len(hit) else float(actual[hit[0]]))


if __name__ == "__main__":
    validation = {}
    for window in (.16, .22, .30, .40):
        traces = {name: sample(name, window) for name in TRAIN}
        scores = []
        for name, rows in traces.items():
            weights = fit([values for key, values in traces.items() if key != name])
            scores.append(score(rows, predict(rows, weights)))
        validation[window] = np.mean([r["rmse_mm"] for r in scores])
    window = min(validation, key=validation.get)
    weights = fit([sample(n, window) for n in TRAIN])
    data = sample(HELD_OUT, window)
    t, xy = observations(HELD_OUT)
    active = t >= 0
    crossings = {str(d): float(t[active & (xy[:, 1] >= d)][0]) for d in (1, 3, 6)}
    report = dict(training=TRAIN, held_out=HELD_OUT, horizon_s=HORIZON, window_s=window,
                  leave_one_release_out_mean_rmse_mm=validation, coefficients=weights.tolist(),
                  held_out_observed_tip_crossings_s=crossings,
                  learned=score(data, predict(data, weights)),
                  constant_velocity=score(data, predict(data, np.zeros(3))),
                  persistence=score(data, data[:, 2]),
                  interpretation="Receipt-to-receipt displacement forecast. The held-out trajectory contains its recorded actuator response. This is an observer check, not a counterfactual control trial.")
    print(json.dumps(report, indent=2, allow_nan=False))
    (ROOT/"rolling-onset-forecast.json").write_text(json.dumps(report, indent=2,allow_nan=False)+"\n")
