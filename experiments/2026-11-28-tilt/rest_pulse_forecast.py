"""Replay the empty-tray pulse with stationary contact and alternative moving-ball grades."""
from pathlib import Path
import json

import numpy as np

ROOT = Path(__file__).resolve().parent


def integrate(times, enc, threshold, drive, restored):
    step = .002
    grid = np.arange(0, 1.002, step)
    measured = np.interp(grid, times, enc)
    acceleration = restored + ((2089 - measured) / 9)[:, None] * (drive - restored)
    moving = np.maximum.accumulate(measured <= threshold)
    velocity = np.zeros(2)
    pos = np.zeros(2)
    positions = []
    for active, acc in zip(moving, acceleration):
        if active:
            pos += velocity * step + .5 * acc * step**2
            velocity += acc * step
        positions.append(pos.copy())
    return {f"{t:.1f}": positions[round(t / step)].tolist() for t in (.5, .8, 1.)}


def forecast():
    placement = json.loads((ROOT / "nov30-matched-placement.json").read_text())
    push = json.loads((ROOT / "center-brake-push.json").read_text())
    drive = np.array(placement["hand_clear_fits"][0]["acceleration_mm_s2"])
    restored = {"same_day_rolling": placement["rolling_prediction"]["acceleration_mm_s2"],
                "earlier_moving_ball": push["rightward_free_roll_fit"]["acceleration_mm_s2"]}
    predictions = []
    with np.load(ROOT / "nov30-rest-pulse-empty.npz") as trace:
        for seq in (1, 2, 3):
            take = (trace["sequence"] == seq) & np.isin(trace["phase"], ["drive", "restore"])
            t, enc = trace["t"][take], trace["present"][take]
            for threshold in (2086, 2083, 2080):
                for name, moving_accel in restored.items():
                    predictions.append(dict(sequence=seq, breakaway_count=threshold, restored_grade=name,
                                            travel_right_tip_mm=integrate(t, enc, threshold, drive, np.array(moving_accel))))
    return dict(assumptions="From rest. Stick throughout or start rolling when the measured wrist crosses a threshold. "
                "Linear acceleration interpolation between the two wrist angles after onset. No local slope map, "
                "camera lag, rolling-to-stick transition or wrist-induced impulse. An earlier visual reversal "
                "changes the hardware trajectory and invalidates this nominal pulse comparison.",
                stationary_displacement_mm=[0, 0], cases=predictions)


if __name__ == "__main__":
    print(json.dumps(forecast(), indent=2, allow_nan=False))
