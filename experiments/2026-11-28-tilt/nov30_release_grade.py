"""Fit only hand-clear wrist frames, then predict an independent higher-right-edge release."""
import json
from pathlib import Path

import numpy as np

from rolling_bias_transfer import GAIN

ROOT = Path(__file__).resolve().parent


def fit(t, xy, lo, hi):
    valid = (t >= lo) & (t <= hi) & np.isfinite(xy).all(axis=1)
    time, pos = t[valid], xy[valid]
    elapsed = time - time[0]
    design = np.column_stack([np.ones(len(time)), elapsed, .5*elapsed**2])
    state = np.linalg.lstsq(design, pos, rcond=None)[0]
    return dict(first_s=time[0], last_s=time[-1], frames=len(time), first_xy_mm=pos[0].tolist(),
                delta_right_tip_mm=(pos[-1]-pos[0]).tolist(), velocity_mm_s=state[1].tolist(),
                acceleration_mm_s2=state[2].tolist(),
                rmse_mm=float(np.sqrt(np.mean(np.sum((design@state-pos)**2, axis=1)))))


if __name__ == "__main__":
    with np.load(ROOT/"nov30-matched-placement.npz") as z:
        pose, t, xy = z["q"], z["wrist_s"], z["wrist_xy_mm"]
        fits = [fit(t, xy, lo, hi) for lo, hi in ((52.84, 53.40), (52.90, 53.40), (52.86, 53.35))]
    delta_roll = 9*360/4095
    accel = np.array(fits[0]["acceleration_mm_s2"]) - [GAIN*delta_roll, 0.]
    print(json.dumps(dict(
        operator="Could not establish a stable placement; Esc. No closed-loop commands.",
        timestamp="seconds since first saved side frame; wrist/side receipt clocks",
        side_hand_separation_bracket_s=[52.74, 52.84], side_hand_return_bracket_s=[53.39, 53.49],
        measured_preplacement_q_deg=pose.tolist(), hand_clear_fits=fits,
        preregistered_next_roll_change_deg=delta_roll, prior_shell_gain_mm_s2_per_degree=GAIN,
        rolling_prediction=dict(acceleration_mm_s2=accel.tolist(), travel_from_rest_at_half_second_mm=(.125*accel).tolist()),
        hypotheses="If the ball rolls on a locally uniform grade from rest, changing roll by nine counts reduces the lateral acceleration by the shell gain times the roll change. Alternatively this new angle may retain a stationary ball as in the earlier 2089-count hold. Initial spin, exact release speed and local grade are unresolved."
    ), indent=2, allow_nan=False))
