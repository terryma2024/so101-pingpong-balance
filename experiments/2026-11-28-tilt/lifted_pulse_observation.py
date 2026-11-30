"""Score the independent raised-tip release and its subsequent nominal roll pulse."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def evaluate():
    with np.load(ROOT / "nov30-lifted-pulse-real.npz") as z:
        host = z["host_s"] - z["action_start_host_s"]
        ft = z["frame_host_s"] - z["action_start_host_s"]
        seen = np.r_[True, np.diff(ft) > 0] & np.isfinite(z["xy_mm"]).all(axis=1)
        baseline = seen & (z["phase"] == "baseline")
        xy0 = np.median(z["xy_mm"][baseline], axis=0)
        xy = z["xy_mm"] - xy0
        end = np.flatnonzero(z["phase"] == "restore")[-1]
        idx = np.flatnonzero(seen & (ft >= 0) & (ft < 2.70))
        t, ball = ft[idx], xy[idx]
        enc = z["present"]
        first_reverse = np.flatnonzero((host > host[np.flatnonzero(enc == enc.min())[0]]) & (enc > enc.min()))[0]
        recovered = np.flatnonzero((host >= host[first_reverse]) & (enc == 2089))[0]
        first_write_back = np.flatnonzero((host > 0) & (np.diff(z["goal"], prepend=z["goal"][0]) > 0))[0]
        peak = np.argmax(ball[:, 0])
        tail = z["preplacement_tail_xy"]
        def speed(lo, hi):
            use = (t >= lo) & (t <= hi)
            return np.polyfit(t[use], ball[use], 1)[0].tolist()
        return dict(operator="Ball was steady, hands clear; authorized short pulse.", baseline_mm=xy0.tolist(),
                    baseline_unique_frames=int(baseline.sum()), baseline_span_s=float(np.ptp(ft[baseline])),
                    baseline_max_radius_mm=float(np.linalg.norm(xy[baseline], axis=1).max()),
                    placement_tail=dict(frames=len(tail),span_s=float(np.ptp(z["preplacement_tail_s"])),
                                        max_radius_mm=float(np.linalg.norm(tail-np.median(tail,axis=0),axis=1).max())),
                    return_goal_first_observed_s=float(host[first_write_back]), encoder_reversal_s=float(host[first_reverse]),
                    encoder_restored_s=float(host[recovered]), pitch_range_counts=np.ptp(z["pitch_present"]).item(),
                    first_3mm_frame_s=float(t[np.flatnonzero(np.linalg.norm(ball, axis=1)>=3)[0]]),
                    half_second_delta_mm=[np.interp(.5,t,col) for col in ball.T],
                    guard_time_s=float(host[end]), guard_xy_mm=z["xy_mm"][end].tolist(),
                    guard_delta_mm=xy[end].tolist(), roll_extrema=[int(enc.min()), int(enc.max())],
                    goal_range_counts=[int(z["goal"].min()), int(z["goal"].max())],
                    post_guard_lateral_peak=dict(frame_s=float(t[peak]), delta_right_tip_mm=ball[peak].tolist()),
                    fitted_velocity_right_tip_mm_s={".90_to_1.23":speed(.90,1.23),"2.0_to_2.60":speed(2.,2.60)},
                    outcome="Ball visible near the edge at 2.68 s and off the tray by 3.13 s. Later wrist "
                            "positions are post-stop estimates. Motor samples and camera timestamps are host receipt times.")


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2,allow_nan=False))
