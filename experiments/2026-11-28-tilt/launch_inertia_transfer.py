"""Test an early wrist-motion breakaway proxy across independent recorded placements."""

import json
from pathlib import Path

import mujoco
import numpy as np

from sim.env import BalanceEnv, follower_angles

ROOT = Path(__file__).resolve().parent
# Trials in the same group are related pulses or consecutive tests on the same ball.
GROUPS = {
    "center-step-real": "center-pulses", "center-early-real": "center-pulses",
    "single-roll-reversal": "short-pulse", "right-release-correction": "correction",
    "launch-feedback-first": "launch-feedback", "launch-feedback-stall": "launch-feedback",
    "launch-feedback-dwell": "launch-feedback", "near-threshold-active": "near-threshold",
    "stable-hold-active": "stable-hold", "early-brake-real": "brake",
    "paired-brake-real": "brake", "right-active-braking": "right-brake",
    "left-catch-real": "left-catch", "daylight-roundtrip-real": "center-roundtrip",
}
HOLDOUT = ("daylight-paired-real", "advanced-preload-real")
CUTOFF = .35


def measurements(name):
    with np.load(ROOT / (name + ".npz")) as z:
        start = z["action_start_host_s"] if "action_start_host_s" in z else z["pulse_start_host_s"]
        motor = z["host_s"] - start
        wrist = z["wrist_host_s"] - start - .04
        if "wrist_silhouette_mm" in z:
            xy = z["wrist_silhouette_mm"]
        else:
            det = z["wrist_detection"]
            uv = np.c_[det[:, :2], np.ones(len(det))] @ z["centroid_homography"].T
            xy = 10 * (uv[:, :2] / uv[:, 2:] + [0, z["centroid_w_offset_cm"]] - z["physical_zero_cm"])
            xy[det[:, 3] <= 0] = np.nan
        base = np.nanmedian(xy[(wrist >= -1.5) & (wrist < -.04)], axis=0)
        distance = np.linalg.norm(xy - base, axis=1)
        future = (wrist >= 0) & (wrist <= 1.)
        hits = np.flatnonzero(future & (distance >= 3.))
        peak = float(np.nanmax(distance[future]))
        # No encoder samples after the forecast time enter the feature calculation.
        use = (motor >= -.6) & (motor <= CUTOFF)
        t = motor[use]
        pose = z["launch_q_deg"] if "launch_q_deg" in z else z["reference_q_deg"]
        angles = np.tile(pose, (sum(use), 1))
        for idx, field in [(4, "present"), (3, "pitch_present")]:
            if field in z:
                angles[:, idx] += (z[field][use] - np.median(z[field][use][t < 0])) * 360 / 4095
        return t, angles, base, dict(peak_mm=peak, first_3mm_s=float(wrist[hits[0]]) if len(hits) else None)


def features(env, name):
    t, angles, base, label = measurements(name)
    center, normal, tangent = [], [], []
    for q in angles:
        env.d.qpos[env.q_adr] = follower_angles(q)
        mujoco.mj_kinematics(env.m, env.d)
        c, n, u, w = env.blade_frame()
        center.append(c + base[0]*u/1000 + base[1]*w/1000 + (env.half_thickness + env.ball_radius)*n)
        normal.append(n)
        tangent.append([u, w])
    center, normal, tangent = map(np.asarray, (center, normal, tangent))
    # The launch pose is assumed level. Features measure changes relative to this pose.
    gravity = -9.81 * np.median(normal[t < 0], axis=0)
    output = {}
    for window in (0., .12, .18, .24):
        drive = []
        for i in np.flatnonzero(t >= 0):
            acceleration = np.zeros(3)
            if window:
                past = (t >= t[i]-window) & (t <= t[i])
                offset = t[past] - t[i]
                if len(offset) < 3 or np.ptp(offset) < .55*window:
                    continue
                design = np.c_[np.ones(len(offset)), offset, .5*offset**2]
                acceleration = np.linalg.lstsq(design, center[past]-center[i], rcond=None)[0][2]
            effective = gravity - acceleration
            drive.append(np.degrees(np.arctan2(np.linalg.norm(tangent[i] @ effective),
                                               abs(normal[i] @ effective))))
        output[window] = float(max(drive))
    return output, label


def balanced_accuracy(actual, predicted, weights):
    return np.mean([np.average(predicted[actual == v] == v, weights=weights[actual == v])
                    for v in (True, False)])


def weights(names):
    return np.array([1 / sum(GROUPS[n] == GROUPS[m] for m in names) for n in names])


def fit_threshold(rows, names, window):
    values = np.array([rows[n][0][window] for n in names])
    labels = np.array([rows[n][1]["peak_mm"] >= 3 for n in names])
    unique = np.unique(values)
    thresholds = np.r_[0., (unique[:-1]+unique[1:])/2, unique[-1]+1e-8]
    scores = [balanced_accuracy(labels, values >= th, weights(names)) for th in thresholds]
    # Use a midpoint of an actual best interval, including deterministic ties.
    best = np.flatnonzero(np.isclose(scores, max(scores)))
    return float(thresholds[best[len(best)//2]])


def evaluate(rows, window):
    names = list(GROUPS)
    predictions = {}
    for group in sorted(set(GROUPS.values())):
        train = [n for n in names if GROUPS[n] != group]
        threshold = fit_threshold(rows, train, window)
        for n in names:
            if GROUPS[n] == group:
                predictions[n] = bool(rows[n][0][window] >= threshold)
    labels = np.array([rows[n][1]["peak_mm"] >= 3 for n in names])
    pred = np.array([predictions[n] for n in names])
    threshold = fit_threshold(rows, names, window)
    return dict(group_cv_balanced_accuracy=balanced_accuracy(labels, pred, weights(names)),
                group_cv_correct=int(sum(pred == labels)), group_cv_predictions=predictions,
                threshold_deg=threshold,
                held_out_predictions={n: bool(rows[n][0][window] >= threshold) for n in HOLDOUT})


if __name__ == "__main__":
    env = BalanceEnv(tray="fan", wrist_model="my_follower", measured_mount=True)
    try:
        env.reset(seed=0)
        rows = {name: features(env, name) for name in (*GROUPS, *HOLDOUT)}
    finally:
        env.close()
    metrics = {w: evaluate(rows, w) for w in (0., .12, .18, .24)}
    selected = max(metrics, key=lambda w: metrics[w]["group_cv_balanced_accuracy"])
    print(json.dumps(dict(encoder_cutoff_s=CUTOFF, forecast_target=">=3 mm radial excursion within first second",
                          group_by_trial=GROUPS, held_out=HOLDOUT, trials=rows, scores=metrics,
                          chosen_window_s=selected,
                          assumptions="40 ms exposure offset; initially level at each baseline. FK for a ball fixed to the fan, estimated tangential drive from gravity and apparent acceleration. Zero window uses gravity alone. Positive outcome can include passive motion after the drive ends. Manual pushes excluded."),
                     indent=2, allow_nan=False))
