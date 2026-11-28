"""Estimate encoder-to-image lag from static background or fan features in two real trials."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
TRIALS = ("early-brake-real", "paired-brake-real")
CAMERAS = ("wrist", "side")


def extract(movie, camera, times):
    import cv2

    cap = cv2.VideoCapture(str(movie))
    indices = np.flatnonzero((times > -.7) & (times < 2.2))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(indices[0]))
    motion = []
    try:
        for _ in indices:
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"Missing frame in {movie}")
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if not motion:
                reference = gray
                mask = np.zeros_like(gray)
                if camera == "wrist":
                    mask[10:280, 10:222] = 255  # Stationary background beside the tray.
                else:
                    rim = [(234,132), (254,110), (308,100), (382,104), (430,122),
                           (461,146), (460,165), (431,180), (354,177), (297,169), (252,151)]
                    cv2.fillPoly(mask, [np.array(rim)], 255)
                    mask[70:148, 305:391] = 0  # Exclude the ball and its initial shadow.
                points = cv2.goodFeaturesToTrack(reference, 90, .015, 4, mask=mask)
            current, valid, _ = cv2.calcOpticalFlowPyrLK(
                reference, gray, points, None, winSize=(19, 19))
            current[valid == 0] = np.nan
            motion.append((current - points)[:, 0])
    finally:
        cap.release()
    motion = np.array(motion)
    valid = np.isfinite(motion).all(axis=(0, 2))
    return times[indices], motion[:, valid].reshape(len(indices), -1)


def archive(directories, target):
    data = {}
    for trial, directory in zip(TRIALS, directories, strict=True):
        with np.load(ROOT / f"{trial}.npz") as trace:
            origin = trace["action_start_host_s"]
            motor_time = trace["host_s"] - origin
            local = (motor_time > -2) & (motor_time < 4)
            keys = ["present", "pitch_present"] if "pitch_present" in trace else ["present"]
            counts = np.column_stack([trace[key][local] for key in keys])
            for camera in CAMERAS:
                prefix = f"{trial}_{camera}_"
                times, motion = extract(directory / f"{camera}.mp4", camera,
                                        trace[f"{camera}_host_s"] - origin)
                data.update({prefix + "frame_s": times, prefix + "displacement_px": motion,
                             prefix + "encoder_s": motor_time[local],
                             prefix + "encoder_counts": counts})
    np.savez_compressed(target, **data)


def score(times, motion, motor_times, counts):
    delays = np.arange(-60, 101) * .005
    errors = []
    for delay in delays:
        axes = [np.interp(times - delay, motor_times, axis) - axis[0] for axis in counts.T]
        design = np.column_stack([np.ones(len(times)), *axes])
        fit = design @ np.linalg.lstsq(design, motion, rcond=None)[0]
        errors.append(np.median(np.mean((motion - fit) ** 2, axis=0)))
    errors = np.array(errors)
    i = int(np.argmin(errors))
    return dict(frames=len(times), features=motion.shape[1] // 2,
                apparent_lag_s=float(delays[i]), median_component_rmse_px=float(np.sqrt(errors[i])),
                zero_lag_rmse_px=float(np.sqrt(errors[delays == 0][0])),
                within_10pct_loss_span_s=delays[errors <= errors[i] * 1.10][[0, -1]].tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "camera-motion-lag.npz")
    parser.add_argument("--movies", type=Path, nargs=2, metavar=("ROLL_ONLY_DIR", "PAIRED_DIR"),
                        help="Regenerate feature archive from original side.mp4 and wrist.mp4 files")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.movies:
        archive(args.movies, args.data)
    results = {}
    with np.load(args.data) as data:
        for trial in TRIALS:
            for camera in CAMERAS:
                prefix = f"{trial}_{camera}_"
                fields = ("frame_s", "displacement_px", "encoder_s", "encoder_counts")
                results[trial + "/" + camera] = score(*(data[prefix + field] for field in fields))
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
