"""Estimate rightward stopping travel from measured drive and brake acceleration.

This local one-dimensional model ends rolling on the first zero-speed crossing.
It only covers right-moving balls and the observed 2074 to 2089 roll interval.
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def acceleration_fit(t, xy):
    elapsed = t - t[0]
    design = np.column_stack([np.ones_like(elapsed), elapsed, .5 * elapsed**2])
    parameters = np.linalg.lstsq(design, xy, rcond=None)[0]
    residual = design @ parameters - xy
    return dict(n=len(t), first_s=float(t[0]), last_s=float(t[-1]),
                first_mm=xy[0].tolist(), last_mm=xy[-1].tolist(),
                initial_velocity_mm_s=parameters[1].tolist(),
                acceleration_mm_s2=parameters[2].tolist(),
                rmse_mm=float(np.mean(np.sum(residual**2, axis=1))**.5))


def estimate_plateaus():
    with np.load(ROOT / "center-grade-release.npz") as z:
        t, xy = z["wrist_s"], z["wrist_mm"]
        valid = (t > -.149) & (t < .88) & (xy[:, 0] <= 20) & np.isfinite(xy).all(axis=1)
        drive = acceleration_fit(t[valid], xy[valid])
    with np.load(ROOT / "center-early-real.npz") as z:
        origin = z["action_start_host_s"]
        t, xy = z["wrist_host_s"] - origin - .04, z["wrist_silhouette_mm"]
        count = np.interp(t, z["host_s"] - origin, z["present"])
        # End before the first extended loss of the wrist outline near the rim.
        valid = (t > 0) & (t < 1.4) & (abs(count - 2089) < .01) & np.isfinite(xy).all(axis=1)
        if np.diff(t[valid]).max() > .12:
            raise ValueError("Discontinuous brake trajectory")
        brake = acceleration_fit(t[valid], xy[valid])
    # Last clearly separated from the finger by -0.484 s. Match the radial range of the active fit.
    with np.load(ROOT / "center-brake-push.npz") as z:
        t, xy = z["wrist_s"], z["wrist_mm"]
        valid = (t >= -.484) & (t <= .185) & np.isfinite(xy).all(axis=1)
        pushed = acceleration_fit(t[valid], xy[valid])
    return drive, brake, pushed


def replay(t, count, threshold, drive, brake, end):
    dt = .002
    grid = np.arange(0, end + dt, dt)
    encoder = np.interp(grid, t, count)
    if encoder.min() < 2074 or encoder.max() > 2089:
        raise ValueError("Encoder is outside the fitted range")
    acceleration = np.interp(encoder, [2074, 2089], [drive, brake])
    travel = np.zeros_like(grid)
    speed = 0.
    rolling = False
    for i in range(1, len(grid)):
        rolling = rolling or encoder[i] <= threshold
        next_speed = max(0., speed + dt * acceleration[i]) if rolling else 0.
        travel[i] = travel[i-1] + .5 * dt * (speed + next_speed)
        if next_speed == 0 and encoder[i] >= 2080:
            rolling = False
        speed = next_speed
    return grid, travel


def compare(drive, brake):
    accelerations = drive["acceleration_mm_s2"][0], brake["acceleration_mm_s2"][0]
    thresholds = (2075, 2076, 2077, 2078)
    checks = {}
    for name in ("center-step-real", "center-early-real"):
        with np.load(ROOT / f"{name}.npz") as z:
            origin = z["action_start_host_s"]
            motor, frame = z["host_s"] - origin, z["wrist_host_s"] - origin - .04
            x = z["wrist_silhouette_mm"][:, 0]
            stop = motor[z["phase"] == "observe"][0] - .04
            mask = (frame > 0) & (frame <= stop) & np.isfinite(x)
            dx = x[mask] - np.nanmedian(x[(frame < 0) & (frame > -2)])
            cases = []
            for threshold in thresholds:
                grid, path = replay(motor, z["present"], threshold, *accelerations, stop)
                prediction = np.interp(frame[mask], grid, path)
                cases.append(dict(threshold=threshold, predicted_mm=float(prediction[-1]),
                                  rmse_mm=float(np.mean((prediction-dx)**2)**.5)))
            checks[name] = dict(end_s=float(frame[mask][-1]), measured_mm=float(dx[-1]), cases=cases)
    pulses = []
    with np.load(ROOT / "center-short-empty.npz") as z:
        for seq in np.unique(z["sequence"]):
            use = (z["sequence"] == seq) & np.isin(z["phase"], ["drive", "brake"])
            t, counts = z["t"][use], z["present"][use]
            if counts[-1] != 2089:
                raise ValueError("Expected to hold the measured brake angle")
            distances = [float(replay(t-t[0], counts, k, *accelerations, 2.5)[1][-1])
                         for k in thresholds]
            pulses.append(dict(seq=int(seq), min_count=int(counts.min()), travel_mm=distances))
    return dict(thresholds=thresholds, active_comparison=checks, short_pulses_at_held_brake=pulses)


def report():
    drive, active_brake, passive_brake = estimate_plateaus()
    return dict(
        assumptions="Start at rest. Model rightward movement, then sticking as speed reaches zero at the brake angle. Linear acceleration interpolation by measured encoder. Breakaway count is unknown. No leftward reversal, longitudinal motion or tray inertial impulse is modeled. Empty pulse forecasts hold 2089 beyond the recorded brake phase.",
        drive_fit=drive,
        passive_brake_fit=passive_brake,
        active_brake_fit=active_brake,
        passive_only_training=compare(drive, passive_brake),
        active_brake_sensitivity=compare(drive, active_brake),
        validation="Both active pulses are independent of the passive-only fits. The sensitivity check uses the same brake segment from center-early-real, so only center-step-real is independent there.",
    )


if __name__ == "__main__":
    (ROOT / "center-brake-distance.json").write_text(json.dumps(report(), indent=2, allow_nan=False) + "\n")
