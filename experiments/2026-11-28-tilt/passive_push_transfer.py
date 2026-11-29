"""Test an earlier fixed-wrist rolling acceleration on a new hand-clear trajectory."""

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def extrapolate(time, position, initial_frames, acceleration):
    # Learn the initial position and velocity only from the visible prefix.
    elapsed = time - time[0]
    design = np.column_stack((np.ones(len(time)), elapsed))
    curvature = 0.5 * elapsed[:, None] ** 2 * acceleration
    initial_state = np.linalg.lstsq(
        design[:initial_frames], (position - curvature)[:initial_frames], rcond=None
    )[0]
    predicted = design @ initial_state + curvature
    errors = predicted[initial_frames:] - position[initial_frames:]
    return {
        "held_out_frames": len(errors),
        "horizon_from_last_prefix_frame_s": float(time[-1] - time[initial_frames - 1]),
        "radial_rmse_mm": float(np.sqrt(np.mean(np.sum(errors**2, axis=1)))),
        "endpoint_error_xy_mm": errors[-1].tolist(),
    }


def main():
    previous = json.loads((ROOT / "center-brake-distance.json").read_text())
    acceleration = np.array(previous["drive_fit"]["acceleration_mm_s2"])
    with np.load(ROOT / "advanced-preload-push.npz") as data:
        time, position = data["wrist_s"], data["wrist_mm"]
        # Side-camera review of the final push. Enter is the clock origin.
        valid = (time >= -0.15) & (time <= 0.35) & np.isfinite(position).all(axis=1)
        time, position = time[valid], position[valid]
        wrist_roll = float(data["q"][-1])
    comparisons = {}
    for count in (3, 4):
        comparisons[count] = {
            "previous_drive_acceleration": extrapolate(time, position, count, acceleration),
            "constant_velocity": extrapolate(time, position, count, np.zeros(2)),
        }
    result = {
        "event": "Final rightward manual nudge, read-only hold, operator confirmed rollout. Earlier interrupted nudge excluded.",
        "source": "release-stationary-20261129-105255-305365",
        "prior": "center-brake-distance.json:drive_fit (earlier independent 2074-count release)",
        "prior_acceleration_right_tip_mm_s2": acceleration.tolist(),
        "wrist_roll_deg_at_pose_readback": wrist_roll,
        "hand_clear_window_from_enter_s": [-0.15, 0.35],
        "observed_wrist_frames": len(time),
        "observed_time_from_enter_s": [float(time[0]), float(time[-1])],
        "first_xy_mm": position[0].tolist(),
        "last_xy_mm": position[-1].tolist(),
        "free_displacement_right_tip_mm": (position[-1] - position[0]).tolist(),
        "comparisons_by_prefix_frames": comparisons,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
