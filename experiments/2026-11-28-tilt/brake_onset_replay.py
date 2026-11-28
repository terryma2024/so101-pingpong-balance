"""Compare two rolling-plane origins with the recorded wrist trajectories and image timing."""
import argparse
import json
from pathlib import Path

import numpy as np

from rolling_bias_transfer import GAIN, track
from servo_brake_transfer import BALL_TRIALS

ROOT = Path(__file__).resolve().parent
COUNT = 360 / 4095
DT = 1 / 240


def replay(name, camera_delay, models):
    with np.load(ROOT / f"{name}.npz") as data:
        origin = data["action_start_host_s"]
        frame, xy = track(data, "wrist_detection", origin)
        frame -= camera_delay
        motor = data["host_s"] - origin
        horizon = motor[data["phase"] == "observe"][0]
        start = np.median(xy[(frame < 0) & (frame > -2)], axis=0)
        use = (frame > 0) & (frame < horizon - camera_delay)
        frame, xy = frame[use], xy[use]
        t = np.arange(0, frame[-1] + DT, DT)
        roll = (np.interp(t, motor, data["present"]) - data["launch_raw"]) * COUNT
        pitch = np.zeros_like(t)
        if "pitch_present" in data:
            raw = data["pitch_present"]
            pitch = -(np.interp(t, motor, raw) - raw[0]) * COUNT
        measured = data["launch_q_deg"] - models["common_reference_deg"]
    actual_start_grade = [measured[4], -sum(measured[1:4])]
    result = dict(stop_s=float(horizon), last_comparison_s=float(frame[-1]),
                  measured_change_mm=(xy[-1] - start).tolist(), cases={})
    for contact, case in models["common_encoder_reference"].items():
        static, drag, br, bt, sr, sw = case["parameter"]
        for anchored in (False, True):
            # Anchoring sets zero grade at the verified stable launch. This is an
            # alternative hypothesis, not a measured level or recalibrated mount.
            initial = np.zeros(2) if anchored else np.array(actual_start_grade) + [br, bt]
            position = start.copy()
            velocity = np.zeros(2)
            history = [position.copy()]
            for dr, dp in zip(roll[:-1], pitch[:-1]):
                location = position - start if anchored else position
                grade = initial + [dr, dp] + np.clip(location, -40, 40) * [sr, sw] / 20
                free = velocity - GAIN * DT * grade
                damping = max(0, 1 - GAIN * DT * drag / max(np.linalg.norm(free), 1e-9))
                updated = free * damping
                if np.linalg.norm(velocity) < .02 and np.linalg.norm(grade) <= static:
                    updated[:] = 0
                position += DT * (velocity + updated) / 2
                velocity = updated
                history.append(position.copy())
            prediction = np.column_stack([np.interp(frame, t, axis) for axis in np.array(history).T])
            key = contact + ("_launch_zero" if anchored else "_common")
            result["cases"][key] = dict(last_change_mm=(prediction[-1] - start).tolist(),
                                        path_rmse_mm=float(np.mean(np.sum((prediction - xy)**2, axis=1))**.5))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    models = json.loads((ROOT / "contact-pose-transfer.json").read_text())
    lags = json.loads((ROOT / "camera-motion-lag.json").read_text())
    trials = {}
    for name in (*BALL_TRIALS, "near-threshold-active"):
        delay = lags.get(name + "/wrist", {}).get("apparent_lag_s", .040)
        trials[name] = dict(wrist_delay_s=delay, **replay(name, delay, models))
    args.out.write_text(json.dumps(trials, indent=2, allow_nan=False) + "\n")
