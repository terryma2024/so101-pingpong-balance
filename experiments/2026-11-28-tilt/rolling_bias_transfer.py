"""Fit rolling acceleration to one stationary-pose release and test a separate active release."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DT = 1 / 120
GAIN = 102.73


DEG = 360 / 4095


def tray_grade(q):
    with np.load(ROOT / "nov30-height-correction.npz") as z:
        handle, tip, left, right = z["height_handle_tip_left_right_mm"]
        delta = q - z["base_deg"]
        return (np.degrees(np.arctan2([right-left, tip-handle], z["span_mm"]))
                + np.array([delta[4], -sum(delta[1:4])]))


def ball_interval(pos, vel, enc, end, start, neutral_grade, contact, dt=DT):
    threshold, drag, bx, by = np.asarray(contact).T
    for frac in (0.125, 0.375, 0.625, 0.875):
        grade = neutral_grade + DEG * (enc + frac * (end - enc) - start) * [1, -1]
        free = vel - GAIN * dt * (grade + np.stack((bx, by), axis=-1))
        factor = np.maximum(
            0.0, 1 - GAIN * dt * drag / np.maximum(1e-10, np.linalg.norm(free, axis=-1))
        )
        next_v = free * factor[..., None]
        stuck = (np.linalg.norm(vel, axis=-1) < 0.02) & (
            np.linalg.norm(grade, axis=-1) <= threshold
        )
        next_v = np.where(stuck[..., None], 0.0, next_v)
        pos = pos + dt * (vel + next_v) / 2
        vel = next_v
    return pos, vel


def track(z, detections, time_origin):
    det = z[detections]
    uv = np.c_[det[:, :2], np.ones(len(det))] @ z["centroid_homography"].T
    xy = 10 * (uv[:, :2] / uv[:, 2:] + [0, z["centroid_w_offset_cm"]] - z["physical_zero_cm"])
    seen = det[:, 3] > 0
    return (z["wrist_host_s"] - time_origin)[seen], xy[seen]


def grade(pose, common):
    delta = pose - common
    return np.array([delta[4], -sum(delta[1:4])])


def simulate(t, angles, initial, velocity, bias, drag, static, static_bias):
    pos = np.broadcast_to(initial, bias.shape).copy()
    vel = np.broadcast_to(velocity, bias.shape).copy()
    path = []
    for a in angles:
        path.append(pos.copy())
        free = vel - GAIN * DT * (a + bias)
        speed = np.linalg.norm(free, axis=1)
        nv = free * np.maximum(0, 1 - GAIN * DT * drag / np.maximum(speed, 1e-10))[:, None]
        stuck = (np.linalg.norm(vel, axis=1) < .02) & (np.linalg.norm(a + static_bias) <= static)
        nv[stuck] = 0
        pos += (vel + nv) * DT / 2
        vel = nv
    return np.stack(path)


def score(t, path, frame, observed):
    i = np.clip((frame - t[0]) / DT, 0, len(t) - 1)
    left = i.astype(int)
    f = (i - left)[:, None, None]
    pred = path[left] * (1 - f) + path[np.minimum(left + 1, len(t) - 1)] * f
    return np.mean(np.sum((pred - observed[:, None]) ** 2, axis=2), axis=0) ** .5, pred[-1]


def evaluate():
    models = json.loads((ROOT / "contact-pose-transfer.json").read_text())
    common = np.array(models["common_reference_deg"])
    static, frozen_drag, br, bt, _, _ = models["common_encoder_reference"]["uniform"]["parameter"]
    pose_fit = json.loads((ROOT / "static-right-onset.json").read_text())
    with np.load(ROOT / "static-right-onset.npz") as z:
        frame, xy = track(z, "det", z["operator_enter_host_s"])
        g = grade(z["pose_deg"], common)
    lo, hi = pose_fit["early_velocity_fit_to_s"], pose_fit["last_scored_s"]
    use = (frame >= lo) & (frame <= hi)
    start = xy[use][0]
    t = np.arange(lo, hi + DT, DT)
    fixed = np.tile(g, (len(t), 1))
    vel = pose_fit["early_linear_velocity_mm_s"]
    # At one fixed grade, drag and plane bias are confounded. Retain one fit per assumed drag.
    bu, bw = np.meshgrid(np.linspace(-.6, 1.8, 49), np.linspace(-1.5, .5, 41))
    bias = np.c_[bu.ravel(), bw.ravel()]
    candidates = []
    for drag in [.10, .30, .50, frozen_drag]:
        path = simulate(t, fixed, start, vel, bias, drag, static, np.array([br, bt]))
        err, _ = score(t, path, frame[use], xy[use])
        j = np.argmin(err)
        candidates.append(dict(drag_deg=drag, rolling_bias_deg=bias[j].tolist(), training_rmse_mm=err[j]))
    with np.load(ROOT / "right-active-braking.npz") as z:
        frame, xy = track(z, "wrist_detection", z["action_start_host_s"])
        motor = z["host_s"] - z["action_start_host_s"]
        end = motor[z["phase"] == "observe"][0]
        initial = np.median(xy[(frame < 0) & (frame > -2)], axis=0)
        use = (frame >= 0) & (frame <= end)
        t = np.arange(0, end + DT, DT)
        angles = np.tile(grade(z["launch_q_deg"], common), (len(t), 1))
        angles[:, 0] += (np.interp(t, motor, z["present"]) - z["launch_raw"]) * 360 / 4095
    candidates.append(dict(drag_deg=frozen_drag, rolling_bias_deg=[br, bt], frozen_comparison=True))
    for row in candidates:
        path = simulate(t, angles, initial, [0., 0.], np.array([row["rolling_bias_deg"]]),
                        row["drag_deg"], static, np.array([br, bt]))
        err, last = score(t, path, frame[use] - 1/30, xy[use])
        row.update(active_holdout_rmse_mm=float(err[0]), last_predicted_mm=last[0].tolist())
    return dict(fit="static-right-onset", first_fit_frame_s=lo, holdout="right-active-braking",
                scoring_end_s=float(frame[use][-1]), last_observed_mm=xy[use][-1].tolist(),
                frozen_static_threshold_deg=static, assumed_static_bias_deg=[br, bt], candidates=candidates)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    args.out.write_text(json.dumps(evaluate(), indent=2, allow_nan=False) + "\n")
