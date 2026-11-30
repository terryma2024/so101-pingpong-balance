"""Compare the extended roll and countergrade episodes around measured roll reversal."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from direct_brake_distance import braking_windows
from direct_return_screen import ROOT
from side_fan_motion import corners, track


def side_ball(frame):
    hsv = cv2.cvtColor(frame[38:170, 250:495], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (4, 110, 130), (26, 255, 255))
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    balls = [c for c in contours if 750 < cv2.contourArea(c) < 2200]
    if len(balls) != 1:
        return np.full(2, np.nan)
    (x, y), radius = cv2.minEnclosingCircle(balls[0])
    return np.array([x + 250.0, y + 38.0]) if 15 < radius < 29 else np.full(2, np.nan)


def side_trace(folder, end_s=1.65):
    with np.load(folder / "capture.npz") as z:
        times = z["side_host_s"] - float((folder / "activation-host-s").read_text())
    cap = cv2.VideoCapture(str(folder / "side.mp4"))
    indices = np.flatnonzero((times >= -1.0) & (times <= end_s))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(indices[0]))
    positions, features = [], []
    try:
        for i in indices:
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Side video and timestamps differ")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            ball = side_ball(frame)
            if i == indices[0]:
                base = gray
                mask = np.zeros_like(gray)
                rim = np.array(
                    [
                        (271, 100),
                        (288, 85),
                        (326, 78),
                        (376, 84),
                        (417, 96),
                        (437, 108),
                        (447, 129),
                        (435, 141),
                        (411, 146),
                        (379, 143),
                        (322, 132),
                        (283, 118),
                    ]
                )
                cv2.fillPoly(mask, [rim], 255)
                cv2.circle(mask, tuple(np.rint(ball).astype(int)), 25, 0, -1)
                points = corners(base, mask)
            current, good = track(base, gray, points)
            if np.isfinite(ball).all():
                good &= np.linalg.norm(current[:, 0] - ball, axis=1) > 23
            transform, inliers = (
                cv2.estimateAffine2D(
                    current[good, 0], points[good, 0], ransacReprojThreshold=1.0
                )
                if good.sum() >= 8
                else (None, None)
            )
            n = 0 if inliers is None else int(inliers.sum())
            positions.append(transform @ np.r_[ball, 1] if n >= 8 else [np.nan, np.nan])
            features.append(n)
    finally:
        cap.release()
    return {"side_s": times[indices], "side_aligned_px": positions, "inliers": features}


def slope(t, xy, lo, hi):
    mask = (t >= lo) & (t <= hi) & np.isfinite(xy).all(axis=1)
    n = int(mask.sum())
    return {
        "frames": n,
        "velocity": np.polyfit(t[mask], xy[mask], 1)[0].tolist() if n >= 3 else None,
        "delta": (xy[mask][-1] - xy[mask][0]).tolist() if n >= 2 else None,
    }


def launch_excursion(source):
    """Integrate measured positive roll displacement over the same first 0.70 s."""
    with np.load(ROOT / (source + ".npz")) as z:
        active = ~np.isin(z["phase"], ["baseline", "observe"])
        t = z["host_s"][active] - z["action_start_host_s"]
        roll = z["present"][active]
    stop = 0.70
    if t[0] > 0.01 or t[-1] < stop:
        raise ValueError("Missing launch trajectory")
    times = np.r_[0.0, t[(t > 0) & (t < stop)], stop]
    displacement = np.maximum(0, np.interp(times, t, roll) - roll[0])
    return {
        "start_count": int(roll[0]),
        "peak_count": int(roll.max()),
        "positive_count_seconds_first_070": float(np.trapezoid(displacement, times)),
    }


def compare():
    results = {}
    traces = np.load(ROOT / "nov30-countergrade-side.npz")
    with np.load(ROOT / "nov30-short-boost-real.npz") as reference:
        center = np.median(reference["xy_mm"][reference["phase"] == "baseline"], axis=0)
    for label, source in (
        ("roll", "nov30-direct-extended-real"),
        ("paired", "nov30-countergrade-real"),
    ):
        with np.load(ROOT / (source + ".npz")) as z:
            start = z["action_start_host_s"]
            t, ft = z["host_s"] - start, z["frame_host_s"] - start
            active = ~np.isin(z["phase"], ["baseline", "observe"])
            raw = z["present"][active]
            after = (t[active] > t[active][raw.argmax()]) & (raw < raw.max())
            reversal = t[active][np.flatnonzero(after)[0]]
            baseline = np.median(z["xy_mm"][z["phase"] == "baseline"], axis=0)
            use = np.r_[True, np.diff(ft) > 0] & active
            unique = np.r_[True, np.diff(ft) > 0] & np.isfinite(z["xy_mm"]).all(axis=1)
            available = np.flatnonzero(unique & active & (t >= 0.50) & (t <= 1.05))
            braking = braking_windows(ft, t, z["xy_mm"] - center, unique, available)
            wrist_t, wrist_xy = ft[use] - reversal, z["xy_mm"][use] - baseline
        st = traces[label + "_side_s"] - reversal
        side = traces[label + "_side_aligned_px"]
        intervals = []
        for lo, hi in ((-0.30, 0.0), (0.0, 0.25), (0.20, 0.50)):
            intervals.append(
                {
                    "relative_seconds": [lo, hi],
                    "wrist_mm": slope(wrist_t, wrist_xy, lo, hi),
                    "side_pixels": slope(st, side, lo, hi),
                }
            )
        results[label] = {
            "reversal_s": float(reversal),
            "intervals": intervals,
            "braking_windows": braking,
            "minimum_side_inliers": int(traces[label + "_inliers"].min()),
        }
    return {
        "assumptions": "Align camera host receipt times to the first encoder decrease after the peak. "
        "No intercamera exposure delay correction. Side positions use the ball silhouette and an "
        "affine registration of visible fan print to the pre-action frame. Side slopes are pixels/s, "
        "wrist slopes are mm/s. The two independent releases differ in position and motion at reversal.",
        "launch_excursion": {
            name: launch_excursion(name)
            for name in (
                "nov30-direct-right-real",
                "nov30-direct-extended-real",
                "nov30-countergrade-real",
            )
        },
        "results": results,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--extract", nargs=2, type=Path, metavar=("ROLL_FOLDER", "PAIRED_FOLDER")
    )
    args = ap.parse_args()
    if args.extract:
        rows = {
            k + "_" + name: value
            for k, folder in zip(("roll", "paired"), args.extract)
            for name, value in side_trace(folder).items()
        }
        np.savez_compressed(ROOT / "nov30-countergrade-side.npz", **rows)
    print(json.dumps(compare(), indent=2, allow_nan=False))
