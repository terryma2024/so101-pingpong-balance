"""Compare fan motion before breakaway in two five-axis-matched physical trials."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from center_brake_observation import read_segment, side_times
from side_fan_motion import SideView, ball_center

ROOT = Path(__file__).resolve().parent
CASES = ("daylight-paired-real", "advanced-preload-real", "daylight-roundtrip-real")


def median_field(samples):
    return np.ma.median(np.ma.masked_invalid(samples), axis=0).filled(np.nan)


def extract(movies, empty, output):
    with np.load(ROOT / (CASES[0] + ".npz")) as trace:
        frames = read_segment(movies[0], side_times(trace), -1.25, -.8)
        _, first = next(frames)
        frames.close()
    gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(gray)
    # Printed characters remain identifiable along both image axes. Long edges of the
    # unmarked rim can slide tangentially in optical flow. Mask the ball and shadow.
    mask[137:158, 300:351] = 255
    mask[132:150, 424:449] = 255
    pts = cv2.goodFeaturesToTrack(gray, 160, .012, 2, mask=mask)
    tracker = SideView(gray, gray, pts)
    data = {"points": pts[:, 0]}
    for name, movie in zip(CASES, movies, strict=True):
        with np.load(ROOT / (name + ".npz")) as trace:
            frames = read_segment(movie, side_times(trace), -1.25, 1.25)
            times, flow, ball = [], [], []
            for t, frame in frames:
                times.append(t)
                try:
                    ball.append(ball_center(frame))
                except (ValueError, np.linalg.LinAlgError):
                    ball.append([np.nan, np.nan])
                flow.append(tracker.motion(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
        data[name + "_time"] = times
        data[name + "_flow"] = flow
        data[name + "_ball"] = ball
    for phase in ("hold", "lift"):
        data[phase] = np.stack([tracker.motion(cv2.imread(str(empty / f"pitch-{i}-{phase}.png"), 0))
                                for i in range(1, 5)])
    np.savez_compressed(output, **data)


def evaluate(data):
    # Independent single-roll trial and alternating empty pitch pulses define the axes.
    ref = CASES[2]
    t, field = data[ref + "_time"], data[ref + "_flow"]
    drive = (t > .46) & (t < .65)
    with np.load(ROOT / (ref + ".npz")) as trace:
        mt = trace["host_s"] - trace["action_start_host_s"]
        counts = np.interp(t[drive] - .04, mt, trace["present"]) - int(trace["launch_raw"])
    roll = (median_field(field[drive]) - median_field(field[t < 0])) / np.median(counts)
    with np.load(ROOT / "advanced-pitch-preload.npz") as bench:
        pitch_steps = [np.median(bench["present"][(bench["sequence"] == i) & (bench["phase"] == "hold")])
                       - np.min(bench["present"][(bench["sequence"] == i) & (bench["phase"] == "lift")])
                       for i in range(1, 5)]
    pitch_trials = (data["lift"] - data["hold"]) / -np.array(pitch_steps)[:, None, None]
    pitch = median_field(pitch_trials)
    usable = np.isfinite(np.c_[roll, pitch]).all(axis=1)

    def project(flow, subset):
        valid = subset & np.isfinite(flow).all(axis=1)
        design = np.c_[roll[valid].ravel(), pitch[valid].ravel()]
        if valid.sum() < 12 or np.linalg.cond(design) > 12:
            raise ValueError("Insufficient calibration coverage")
        fit = np.linalg.lstsq(design, flow[valid].ravel(), rcond=None)[0]
        residual = flow[valid].ravel() - design @ fit
        return [*fit, np.sqrt(np.mean(residual**2)), int(valid.sum())]

    result = {}
    baselines = []
    plateau = []
    for name in CASES[:2]:
        t, flow = data[name + "_time"], data[name + "_flow"]
        base = median_field(flow[t < 0])
        # Same interval, after primary roll settles and before pitch moves in either trial.
        interval = (t >= .4) & (t <= .75)
        settled = median_field(flow[interval])
        baselines.append(base)
        plateau.append(settled)
        base_noise = [project(f - base, usable)[:2] for f in flow[t < 0]]
        with np.load(ROOT / (name + ".npz")) as trace:
            motor = trace["host_s"] - trace["action_start_host_s"]
            plateau_encoder = np.vstack([
                np.interp(t[interval] - .04, motor, trace[key]) - np.median(trace[key][motor < 0])
                for key in ("present", "pitch_present")
            ])
            tw = trace["wrist_host_s"] - trace["action_start_host_s"]
            xy = trace["wrist_silhouette_mm"]
            position = np.nanmedian(xy[(tw > -2) & (tw < 0)], axis=0)
            distance = np.linalg.norm(xy - position, axis=1)
            onset = np.flatnonzero((tw >= 0) & (tw <= 1.25) & (distance >= 2.))
        result[name] = dict(
            initial_right_tip_mm=position.tolist(),
            initial_side_ball_px=median_field(data[name + "_ball"][t < 0]).tolist(),
            median_encoder_change_counts=np.median(plateau_encoder, axis=1).tolist(),
            first_2mm_within_1p25s=float(tw[onset[0]]) if len(onset) else None,
            baseline_max_abs_equivalent_counts=np.max(np.abs(base_noise), axis=0).tolist(),
            plateau_minus_baseline=project(settled - base, usable),
        )
    quarters = np.arange(len(usable)) % 4
    for name, fields in (("baseline", baselines), ("plateau", plateau)):
        diff = fields[1] - fields[0]
        result[name + "_stationary_minus_moving"] = dict(
            all=project(diff, usable),
            omit_every_fourth_feature=[project(diff, usable & (quarters != i)) for i in range(4)],
        )
    result["columns"] = ["equivalent_roll_counts", "equivalent_pitch_counts", "residual_rmse_px", "features"]
    result["calibration"] = dict(roll_counts=counts.tolist(), pitch_counts=pitch_steps,
                                 plateau_side_receipt_s=[.4, .75])
    result["interpretation"] = (
        "Equivalent counts project printed fan features on independent roll and pitch motion fields. "
        "They validate relative fan movement, not absolute local grade under the ball. "
        "Encoder values and the observer both show greater drive travel in the no-launch case. "
        "Placement and pitch holding command differ between trials."
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--movies", nargs=3, type=Path, metavar=("MOVING", "STILL", "ROLL_REFERENCE"))
    parser.add_argument("--empty-pitch-dir", type=Path)
    parser.add_argument("--data", required=True, type=Path)
    args = parser.parse_args()
    if args.movies:
        if not args.empty_pitch_dir:
            parser.error("empty pitch directory required for extraction")
        cv2.setNumThreads(1)
        extract(args.movies, args.empty_pitch_dir, args.data)
    with np.load(args.data) as data:
        print(json.dumps(evaluate(data), indent=2, allow_nan=False, default=float))
