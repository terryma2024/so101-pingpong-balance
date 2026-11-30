"""Check the two release hypotheses against the independent 3.65 degree hold."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def observed_window(t, xy, start):
    mask = (t >= start) & (t <= 5)
    valid = mask & np.isfinite(xy).all(axis=1)
    points = xy[valid]
    center = np.median(points, axis=0)
    return dict(frames=int(mask.sum()), detected=len(points),
                span_s=float(np.ptp(t[valid])), median_mm=center.tolist(),
                max_radius_from_median_mm=float(np.linalg.norm(points - center, axis=1).max()))


def previous_encoder_response():
    results = []
    for name in ("center-brake-empty", "center-short-empty"):
        with np.load(ROOT / f"{name}.npz") as trace:
            for seq in np.unique(trace["sequence"]):
                take = (trace["sequence"] == seq) & (trace["phase"] == "return")
                enc, t = trace["present"][take], trace["t"][take]
                goal = trace["goal"][take]
                if not len(t) or (enc[0], goal[0], enc[-1], goal[-1]) != (2089, 2093, 2080, 2073):
                    continue
                t = t - t[0]
                results.append(dict(source=name, sequence=int(seq),
                                    three_counts_s=float(t[np.flatnonzero(enc <= 2086)[0]]),
                                    nine_counts_s=float(t[np.flatnonzero(enc <= 2080)[0]])))
    return results


def evaluate():
    forecast = json.loads((ROOT / "nov30-matched-placement.json").read_text())
    predicted = np.array(forecast["rolling_prediction"]["travel_from_rest_at_half_second_mm"])
    with np.load(ROOT / "nov30-brake-release.npz") as trace:
        t, xy = trace["wrist_s"], trace["wrist_xy_mm"]
        good = np.isfinite(xy).all(axis=1)
        # Nearest frames to 0.5 s apart starting at the first clearly hand-free side frame.
        indices = np.flatnonzero(good)
        pair = [indices[np.argmin(abs(t[good] - at))] for at in (-16.70, -16.20)]
        delta = xy[pair[1]] - xy[pair[0]]
        return dict(time_reference="Host receipt time relative to Enter, without camera lag calibration.",
                    final_separation_side_bracket_s=[-16.85, -16.70],
                    home_deg=trace["home_deg"].tolist(), hold_goal_deg=trace["hold_goal_deg"].tolist(),
                    hand_clear=observed_window(t, xy, -16.60), after_enter=observed_window(t, xy, 0),
                    half_second=dict(frame_s=t[pair].tolist(), displacement_right_tip_mm=delta.tolist(),
                                     measured_distance_mm=float(np.linalg.norm(delta)),
                                     predicted_free_rolling_right_tip_mm=predicted.tolist(),
                                     predicted_distance_mm=float(np.linalg.norm(predicted))),
                    past_empty_departures=previous_encoder_response(),
                    limitation="Different releases, contact points and joint holding goals. "
                               "Zero is from a previous session. This test measures static retention; "
                               "it does not identify a universal angle or stopping distance.")


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, allow_nan=False))
