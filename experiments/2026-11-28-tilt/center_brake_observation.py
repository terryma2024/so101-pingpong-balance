"""Compare two loaded center launches using the same calibrated side-view features."""

import argparse
import json

import cv2
import numpy as np

from rigid_wrist_replay import ROOT, evaluate
from side_fan_motion import SideView, ball_center


def read_segment(movie, times, low, high):
    indices = np.flatnonzero((times >= low) & (times <= high))
    if not len(indices):
        raise ValueError(f"Missing side frames in {movie}")
    cap = cv2.VideoCapture(str(movie))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(indices[0]))
    try:
        for i in indices:
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Side capture ends before frame {i}")
            yield times[i], frame
    finally:
        cap.release()


def side_times(trace):
    return trace["side_host_s"] - trace["action_start_host_s"]


def compare(name, movie, template, fields):
    with np.load(ROOT / f"{name}.npz") as trace:
        frames = list(read_segment(movie, side_times(trace), -1.8, 1.4))
        motor = trace["host_s"] - trace["action_start_host_s"]
        wrist = trace["wrist_host_s"] - trace["action_start_host_s"]
        xy = trace["wrist_silhouette_mm"]
        encoder = trace["present"]
    reference = cv2.cvtColor(frames[0][1], cv2.COLOR_BGR2GRAY)
    view = SideView(template, reference, fields["points"][:, None, :])
    roll = sum(fields[k] * fields[k + "_deg"] for k in ("plus", "minus"))
    roll /= sum(fields[k + "_deg"] ** 2 for k in ("plus", "minus"))
    pitch = fields["pitch-1"] / fields["pitch-1_deg"]
    rows = []
    for t, image in frames:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        flow = view.motion(gray)
        try:
            ball = ball_center(image)
        except ValueError:
            ball = np.full(2, np.nan)
        valid = np.isfinite(np.c_[roll, pitch, flow]).all(axis=1)
        # A moving ball can cover tray markings as it crosses the field.
        if np.isfinite(ball).all():
            valid &= np.linalg.norm(view.points[:, 0] + flow - ball, axis=1) > 30
        design = np.c_[roll[valid].ravel(), pitch[valid].ravel()]
        if valid.sum() < 12 or np.linalg.cond(design) > 12:
            raise ValueError(f"Insufficient side calibration coverage at {t}")
        angles = np.linalg.lstsq(design, flow[valid].ravel(), rcond=None)[0]
        rows.append([t, *angles, *ball, valid.sum()])
    rows = np.array(rows)
    t = rows[:, 0]
    baseline = t < 0
    rows[:, 1:5] -= np.nanmedian(rows[baseline, 1:5], axis=0)
    valid = np.isfinite(xy).all(axis=1)
    start = np.median(xy[valid & (wrist > -2) & (wrist < 0)], axis=0)
    times = [.4, .5, .55, .65, .75, .875, .915]
    x = np.interp(times, wrist[valid], xy[valid, 0]) - start[0]
    rotation = rows[:, 1:3]
    side_reverse = np.flatnonzero((t > .35) & (rotation[:, 0] > -.2)
                                  & (np.minimum.accumulate(rotation[:, 0]) < -.3))
    return rows, dict(
        start_mm=start.tolist(),
        comparison_receipt_s=times,
        rightward_travel_mm=x.tolist(),
        side_roll_deg=np.interp(times, t, rotation[:, 0]).tolist(),
        encoder_roll_deg=((np.interp(np.asarray(times) - .04, motor, encoder) - 2080) * 360 / 4095).tolist(),
        first_side_recovery_above_minus_02_deg_s=float(t[side_reverse[0]]) if len(side_reverse) else None,
        peak_baseline_side_ball_excursion_px=float(np.nanmax(np.linalg.norm(rows[baseline, 3:5], axis=1))),
        optical_replay={str(r): evaluate(name, r, side_motion=(t - .04, rotation))
                        for r in (None, .6268, .9564)},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("template_movie", "late_movie", "early_movie"):
        parser.add_argument(name)
    args = parser.parse_args()
    with np.load(ROOT / "left-catch-real.npz") as trace:
        segment = read_segment(args.template_movie, side_times(trace), -1.8, -1.)
        _, frame = next(segment)
        segment.close()
    template = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rows, results = {}, {}
    with np.load(ROOT / "side-fan-motion.npz") as fields:
        for name, movie in (("center-step-real", args.late_movie), ("center-early-real", args.early_movie)):
            rows[name], results[name] = compare(name, movie, template, fields)
    columns = ["side_receipt_s", "roll_equivalent_deg", "pitch_equivalent_deg",
               "ball_dx_px", "ball_dy_px", "valid_fan_features"]
    np.savez_compressed(ROOT / "center-brake-side.npz", columns=columns, **rows)
    (ROOT / "center-brake-side.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
