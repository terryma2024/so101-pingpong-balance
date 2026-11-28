"""Replay an early tip lift on the measured left-side roll trajectory up to its stop."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from rolling_bias_transfer import GAIN, track
from servo_brake_transfer import step

ROOT = Path(__file__).resolve().parent
DT = 1 / 30
DEG_PER_COUNT = 360 / 4095


def evaluate():
    with np.load(ROOT / "left-catch-real.npz") as z:
        origin = z["action_start_host_s"]
        times, measured = track(z, "wrist_detection", origin)
        baseline = np.median(measured[(times > -2) & (times < 0)], axis=0)
        end = z["host_s"][z["phase"] == "observe"][0] - origin
        keep = (times >= 0) & (times <= end)
        times, measured = times[keep], measured[keep]
    ticks = np.arange(0., times[-1] + 1e-9, DT)
    original = np.column_stack([np.interp(ticks, times, axis) for axis in measured.T])
    deltas = np.linalg.norm(measured - baseline, axis=1)
    settings = list(itertools.product((32, 36, 40), (.15, .40, .65), (1.15, 1.40, 1.65)))
    depths, begins, returns = np.array(settings).T
    with np.load(ROOT / "left-pitch-empty.npz") as bench:
        bench_paths = []
        for sequence in (1, 2):
            subset = bench["sequence"] == sequence
            stamp = bench["t"][subset]
            stamp = stamp - stamp[bench["phase"][subset] == "hold"][0]
            response = bench["present"][subset] - bench["anchor"]
            bench_paths.append(np.interp(ticks, stamp, response))
    bench_angles = np.array(bench_paths)
    bench_ends = []
    rows = []
    for authority, damping, onset_mm in itertools.product((.7, 1., 1.3), (0., 1.5), (.8, 1.8)):
        moved = deltas > onset_mm
        onset = times[np.flatnonzero(moved[:-1] & moved[1:])[0]] - .04
        measured_position = np.zeros(2)
        measured_velocity = np.zeros(2)
        measured_paths = []
        # Start with a 20-count negative register preload and zero encoder deflection.
        goal = np.full(len(settings), -20.)
        enc = np.zeros_like(goal)
        plateau = enc.copy()
        pos = np.zeros_like(goal)
        vel = np.zeros_like(goal)
        paths = []
        for k, t in enumerate(ticks):
            measured_paths.append(measured_position.copy())
            paths.append(pos.copy())
            target = np.where(t >= returns, 0., np.where(t >= begins, -depths, -20.))
            goal += np.clip(target - goal, -2, 2)
            enc, plateau = step(enc, plateau, goal, DT, (2, 34, 0, 29, .4))
            # Retain the measured lateral path and tip disturbances. Integrate the
            # differential pitch acceleration only after observed breakaway.
            if t >= onset:
                a = authority * GAIN * enc * DEG_PER_COUNT - damping * vel
                pos += DT * vel + .5 * DT**2 * a
                vel += DT * a
                measured_a = authority * GAIN * bench_angles[:, k] * DEG_PER_COUNT - damping * measured_velocity
                measured_position += DT * measured_velocity + .5 * DT**2 * measured_a
                measured_velocity += DT * measured_a
        tips = original[:, 1, None] + np.array(paths)
        radius = np.hypot(original[:, 0, None], tips)
        tail = ticks >= ticks[-1] - .35
        speed = np.polyfit(ticks[tail], tips[tail], 1)[0]
        rows.append((radius.max(axis=0), tips[-1], speed))
        bench_tip = original[:, 1, None] + np.array(measured_paths)
        bench_ends.append((bench_tip[-1], np.polyfit(ticks[tail], bench_tip[tail], 1)[0]))
    peak, tip, speed = np.moveaxis(np.array(rows), 1, 0)
    # Score through the recorded horizon, including adverse coupling and drag.
    cost = np.maximum(peak.max(0) - 20, 0) + np.max(abs(tip), axis=0) + .25*np.max(abs(speed), axis=0)
    index = int(np.argmin(cost))
    def summarize(i):
        return dict(depth_counts=settings[i][0], lower_command_s=settings[i][1],
                    return_command_s=settings[i][2], worst_radius_mm=float(peak[:, i].max()),
                    final_tip_mm=[float(tip[:, i].min()), float(tip[:, i].max())],
                    final_tip_speed_mm_s=[float(speed[:, i].min()), float(speed[:, i].max())])
    final_tip, final_speed = np.moveaxis(np.array(bench_ends), 1, 0)
    return dict(measured_encoder_replay=dict(bench_sequences=2, final_tip_mm=[final_tip.min(), final_tip.max()],
                final_tip_speed_mm_s=[final_speed.min(), final_speed.max()]),
                source="left-catch-real", horizon_s=float(ticks[-1]), cases=len(rows),
                observed_tip_mm=float(original[-1, 1]),
                observed_tip_speed_mm_s=float(np.polyfit(ticks[tail], original[tail, 1], 1)[0]),
                selected=summarize(index),
                best_per_depth=[summarize(int(np.argmin(np.where(depths == d, cost, np.inf)))) for d in np.unique(depths)],
                limits="Local counterfactual truncated at the recorded stop. The lateral path, contact onset and original tip disturbances are held fixed. Preload, pitch response and a change in breakaway require real measurements.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(evaluate(), indent=2, allow_nan=False) + "\n")
