"""Bound time on the fan from reviewed side-video frames and camera receipt timestamps."""

import json

import cv2
import numpy as np


from retention_screen import read
from rolling_bias_transfer import ROOT, ball_interval, tray_grade
from sim.fan_tray import edge_radius
# Last possible contact interval and last clearly supported / first clearly off frames.
REVIEWS = {
    "right": ("release-stationary-20261129-005019-442431", (551, 553), (580, 584)),
    "diagonal": ("release-stationary-20261129-105255-305365", (396, 399), (407, 410)),
}


def forecast(track, clear_s, fall):
    with np.load(ROOT / (track + ".npz")) as z:
        t, xy = z["wrist_s"], z["wrist_mm"]
        valid = (t >= clear_s) & np.isfinite(xy).all(axis=1)
        t, xy = t[valid][:3], xy[valid][:3]
        grade = tray_grade(z["q"])
    # Initialize at the last of three real observations. All later ball positions are held out.
    speed, _ = np.polyfit(t - t[-1], xy, 1)
    fits = {k: v["contact"] for k, v in read("nov30-continuous-catch")["fitted"].items()}
    fits["nov30-finish-real"] = read("nov30-handle-transfer")["fitted"]["contact"]
    fits["nov30-paired-hold-real"] = read("nov30-paired-hold-real")["fit_on_this_release"]["contact"]
    pos = np.tile(xy[-1], (len(fits), 1))
    vel = np.tile(speed, (len(fits), 1))
    contacts = np.array(list(fits.values()))
    zero = np.zeros(2)
    predicted = {}
    for tick in range(1, 30 * 60 + 1):
        pos, vel = ball_interval(pos, vel, zero, zero, zero, grade, contacts)
        for j, name in enumerate(fits):
            boundary = 1000 * edge_radius(np.arctan2(pos[j, 1], pos[j, 0])) - 10.
            if name not in predicted and np.linalg.norm(pos[j]) > boundary:
                predicted[name] = float(t[-1] + tick / 30)
        if len(predicted) == len(fits) or np.all(vel == 0):
            break
    return dict(start_s=float(t[-1]), prefix_frame_times_s=t.tolist(), xy_mm=xy[-1].tolist(),
                velocity_mm_s=speed.tolist(), estimated_grade_deg=grade.tolist(),
                predicted_fall_from_enter_s={k: predicted.get(k) for k in fits},
                n_predictions_in_observed_bracket=sum(1 for v in predicted.values() if fall[0] <= v <= fall[1]))


def review():
    rows = {}
    strips = []
    for name, (source, release_frames, fall_frames) in REVIEWS.items():
        folder, = (ROOT.parents[1] / "outputs/wrist-response").glob("*/push/" + source)
        with np.load(folder / "capture.npz") as z:
            times = z["side_host_s"] - z["marker_host_s"]
        release = times[list(release_frames)]
        fall = times[list(fall_frames)]
        rows[name] = dict(source=source, release_frames=release_frames, fall_frames=fall_frames,
                          release_relative_enter_s=release.tolist(), fall_relative_enter_s=fall.tolist(),
                          retention_bounds_s=[float(fall[0]-release[1]), float(fall[1]-release[0])])
        track = "center-brake-push" if name == "right" else "advanced-preload-push"
        rows[name]["fixed_hold_forecast"] = forecast(track, release[-1], fall)
        cap = cv2.VideoCapture(str(folder / "side.mp4"))
        try:
            if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != len(times):
                raise ValueError("Side-video frames and timestamps differ")
            shots = []
            for n in (*release_frames, *fall_frames):
                cap.set(cv2.CAP_PROP_POS_FRAMES, n)
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Missing frame {n}")
                image = frame[0:255, 215:555].copy()
                cv2.putText(image, f"{name} #{n} {times[n]:+.2f}s", (4, 21),
                            cv2.FONT_HERSHEY_SIMPLEX, .57, (10, 10, 240), 2, cv2.LINE_AA)
                shots.append(image)
            strips.append(np.hstack(shots))
        finally:
            cap.release()
    cv2.imwrite(str(ROOT / "nov30-retention-fall-review.jpg"), np.vstack(strips))
    print(json.dumps(dict(time_basis="One side camera's host receipt times. Interval bounds combine the release bracket and support-loss bracket. Both trials used fixed hold after a manual nudge. Forecasts transfer the later four-point grade calibration to each historical pose. Null means no modeled fall by 60 seconds.", trials=rows), indent=2))


if __name__ == "__main__":
    review()
