"""Replay earlier contact fits on the measured dual-wrist trajectory up to cutoff."""

import json

import numpy as np

from continuous_catch_screen import fit
from continuous_wrist_catch import settings
from right_return_score import score
from rolling_bias_transfer import ROOT, ball_interval, tray_grade


def compare_roll_brakes(t, encoder, launch, initial, grade, contact, exposure):
    """Join measured descending roll traces at the same encoder angle, leaving pitch fixed to the real record."""
    paths = {"actual": encoder}
    with np.load(ROOT / "nov30-countergrade-empty.npz") as bench:
        for seq in np.unique(bench["sequence"]):
            use = bench["sequence"] == seq
            bt, roll = bench["t"][use], bench["present"][use]
            peak = np.argmax(roll)
            low = peak + np.argmin(roll[peak:])
            for requested in (.70, .80, .93):
                branch = np.searchsorted(t, requested)
                angle = encoder[branch, 0]
                preceding = np.flatnonzero(roll[peak:low] > angle)[-1] + peak
                cross = np.interp(angle, roll[preceding:preceding+2][::-1], bt[preceding:preceding+2][::-1])
                path = encoder.copy().astype(float)
                path[branch:, 0] = np.interp(cross + t[branch:] - t[branch], bt, roll)
                paths[f"empty_{seq}_reverse_at_{t[branch]:.3f}s"] = path
    outcomes = {}
    for name, path in paths.items():
        pos, vel = initial.copy(), np.zeros(2)
        xy = [pos]
        for i, dt in enumerate(np.diff(t)):
            pos, vel = ball_interval(pos, vel, path[i], path[i+1], launch, grade, contact, dt=dt/4)
            xy.append(pos)
        at_guard = [np.interp(exposure, t, axis) for axis in np.array(xy).T]
        outcomes[name] = dict(xy_at_actual_guard_exposure_mm=at_guard,
                              radius_mm=float(np.linalg.norm(at_guard)))
    return outcomes


def evaluate():
    with np.load(ROOT / "nov30-paired-hold-real.npz") as z:
        center = np.array(json.loads((ROOT / "nov30-finish-real.json").read_text())["center_mm"])
        origin = float(z["action_start_host_s"])
        result = score(z, origin, center)
        clock = z["host_s"] - origin
        frame = z["frame_host_s"] - origin
        xy = z["xy_mm"] - center
        active = ~np.isin(z["phase"], ["baseline", "observe"])
        ticks = clock[active]
        encoder = np.column_stack((z["present"], z["pitch_present"]))[active]
        fresh = active & np.r_[True, np.diff(frame) > 0] & np.isfinite(xy).all(axis=1)
        use = fresh & (frame - 0.04 >= ticks[0])
        times, seen = frame[use], xy[use]
        initial = np.array(result["baseline_relative_to_center_mm"])
        config, _ = settings()
        previous = dict(config["fitted"])
        previous["nov30-finish-real"] = json.loads((ROOT / "nov30-handle-transfer.json").read_text())["fitted"]
        contacts = np.array([model["contact"] for model in previous.values()])
        position = np.tile(initial, (len(contacts), 1))
        speed = np.zeros_like(position)
        history = [position]
        grade = tray_grade(z["launch_q_deg"])
        for i, dt in enumerate(np.diff(ticks)):
            position, speed = ball_interval(
                position, speed, encoder[i], encoder[i + 1], z["launch_roll_pitch_counts"],
                grade, contacts, dt=dt / 4,
            )
            history.append(position)
        models = {}
        for name, path in zip(previous, np.stack(history, axis=1), strict=True):
            predicted = np.column_stack([np.interp(times - 0.04, ticks, axis) for axis in path.T])
            models[name] = dict(
                last_xy_mm=predicted[-1].tolist(),
                active_rmse_mm=float(np.sqrt(np.mean(np.sum((predicted - seen)**2, axis=1)))),
            )
        result["fit_on_this_release"] = fit("nov30-paired-hold-real")
        result["roll_brake_comparison"] = compare_roll_brakes(
            ticks, encoder, z["launch_roll_pitch_counts"], initial, grade,
            result["fit_on_this_release"]["contact"], times[-1] - 0.04,
        )
        result.update(
            first_left_1mm_received_s=float(times[seen[:, 0] <= initial[0] - 1][0]),
            closest_received_s=float(times[np.linalg.norm(seen, axis=1).argmin()]),
            first_left_of_center_received_s=float(times[seen[:, 0] < 0][0]),
            launch_counts=encoder[0].tolist(), peak_counts=encoder.max(axis=0).tolist(),
            guard_counts=encoder[-1].tolist(), contact_replay_on_actual_encoders=models,
        )
    with np.load(ROOT / "nov30-paired-hold-real-side.npz") as side:
        t, xy = side["side_s"], side["side_aligned_px"]
        result["side_last_second_displacement_px"] = (
            np.nanmedian(xy[t >= t[-1] - 1], axis=0) - np.nanmedian(xy[t < 0], axis=0)
        ).tolist()
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(), ensure_ascii=False, indent=2, allow_nan=False))
