"""Check the first proposed wrist command against historical hand-clear camera tracks."""

import json

import numpy as np

from retention_screen import ROOT, BALL_STOP_RADIUS_MM, brake_target, read


def replay(name, key, begin, end, start, goal, delay):
    with np.load(ROOT / (name + ".npz")) as z:
        stamps, track = z["wrist_s"], z[key]
    samples = []
    started = False
    for stamp, xy in zip(stamps, track, strict=True):
        if stamp < begin or stamp > end:
            continue
        if not np.isfinite(xy).all():
            samples.clear()
            continue
        if np.linalg.norm(xy) >= BALL_STOP_RADIUS_MM:
            return dict(outcome="position_guard", from_enter_s=float(stamp))
        samples = [s for s in samples if s[0] >= stamp - .24]
        samples.append((stamp, xy))
        if len(samples) < 3 or stamp - samples[0][0] < .12:
            continue
        target, started = brake_target(samples, start, start, goal, started, delay)
        step = np.clip(target - goal, -2, 2)
        if np.any(step):
            return dict(outcome="first_command", from_enter_s=float(stamp),
                        from_hand_clear_bound_s=float(stamp-begin), xy_mm=xy.tolist(),
                        goal_change_roll_pitch_counts=step.astype(int).tolist())
    return dict(outcome="hold_through_reviewed_window")


def main():
    baseline = read("center-brake-release")
    quiet = read("nov30-brake-release")
    pushed = read("center-brake-push")
    diagonal = read("advanced-preload-push")
    tracks = [
        ("center-brake-release", "wrist_mm", baseline["release_bounds_relative_to_enter_s"][-1], 4.9),
        ("nov30-brake-release", "wrist_xy_mm", quiet["final_separation_side_bracket_s"][-1], 4.85),
        ("center-brake-push", "wrist_mm", pushed["conservative_release_bounds_s"][-1],
         pushed["rightward_free_roll_fit"]["last_s"]),
        ("advanced-preload-push", "wrist_mm", *diagonal["hand_clear_window_from_enter_s"]),
    ]
    with np.load(ROOT / "nov30-counter-dwell-hil.npz") as z:
        start, goal = z["hold-repeat_start"], z["hold-repeat_hold"]
    return dict(method="Historical camera receipt times and each recording's center. First command only, using the candidate launch wrist encoder and goal. No feedback trajectory after a hypothetical command is inferred.",
                start_counts=start.tolist(), hold_counts=goal.tolist(),
                recordings={name: dict(window_s=[begin, end],
                    with_delay=replay(name, key, begin, end, start, goal, .37),
                    without_delay=replay(name, key, begin, end, start, goal, 0.))
                    for name, key, begin, end in tracks})


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
