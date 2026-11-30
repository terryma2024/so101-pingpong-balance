"""Screen launch-relative roll feedback against the measured local actuator and ball response."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from sim.fan_tray import BALL_STOP_RADIUS_MM

from servo_brake_transfer import step

ROOT = Path(__file__).resolve().parent
DT = 1 / 30
UNIT = 360 / 4095
# Raw operating envelope at the tested 2097 hold register and 2092 launch encoder.
LIMITS = (2077, 2102)
GRID = np.array(list(itertools.product((.13, .24, .40), (.12, .23, .40), (1, 2, 3), (3, 5, 7))))


def requested_goal(encoder, launch, right_mm, right_speed, settings, limits=LIMITS):
    gain, lead, deadband, swing = settings
    desired = launch + np.clip(gain * (right_mm + lead*right_speed), -swing, swing)
    error = desired - encoder
    # Invert the approximate ten-count breakaway and five-count residual independently
    # of the unknown real servo parameters. Relax the register once the encoder arrives.
    request = np.where(error > deadband, np.maximum(desired + 5, encoder + 10),
                       np.where(error < -deadband, np.minimum(desired - 5, encoder - 10), encoder))
    return np.clip(np.rint(request), *limits)


def simulate(dynamics, servo, frame_lag, start_mm=11.2):
    gain, damping, coupling = dynamics
    right = np.full(len(GRID), start_mm)
    tip = np.full_like(right, -.4)
    speed, tip_speed, observed_speed = np.zeros((3, len(GRID)))
    previous = right.copy()
    observed = right.copy()
    encoder = np.full_like(right, 2092)
    plateau = encoder.copy()
    goal = np.full_like(right, 2097)
    images = [right.copy()] * (frame_lag + 1)
    delayed_encoder = [encoder.copy()] * 3
    peak = np.hypot(right, tip)
    tail, terminal_speed = np.zeros((2, len(GRID)))
    threshold, residual, rate = servo
    for tick in range(312):
        if tick % 2 == 0:
            observed = images[0]
            observed_speed = .5*observed_speed + .5*(observed-previous)/(2*DT)
            previous = observed
        request = requested_goal(np.rint(encoder), 2092, observed, observed_speed, GRID.T)
        goal += np.clip(request-goal, -2, 2)
        encoder, plateau = step(encoder, plateau, goal, DT, (threshold, threshold, residual, residual, rate))
        angle = (delayed_encoder[0] - 2092) * UNIT
        acceleration = -gain*angle - damping*speed
        tip_acceleration = coupling*angle - damping*tip_speed
        right += DT*speed + .5*DT**2*acceleration
        tip += DT*tip_speed + .5*DT**2*tip_acceleration
        speed += DT*acceleration
        tip_speed += DT*tip_acceleration
        images = images[1:] + [right.copy()]
        delayed_encoder = delayed_encoder[1:] + [encoder.copy()]
        radius = np.hypot(right, tip)
        peak = np.maximum(peak, radius)
        if tick >= 252:
            tail = np.maximum(tail, radius)
            terminal_speed = np.maximum(terminal_speed, np.hypot(speed, tip_speed))
    return tail, peak, terminal_speed


def evaluate():
    sets = list(itertools.product(((227., 6., 33.), (180., 4., 55.), (270., 7., 20.), (227., 6., 150.)),
                                  ((9, 5, .4), (10, 5, .4), (12, 7, .65)), (1, 2)))
    results = np.array([simulate(*case) for case in sets])
    passed = (results[:, 0] <= 6) & (results[:, 1] < BALL_STOP_RADIUS_MM) & (results[:, 2] < 3)
    selected = np.lexsort((results[:, 0].max(0), results[:, 0].mean(0), -passed.sum(0)))[0]
    return dict(parameters_order=["counts_per_mm", "preview_seconds", "encoder_deadband_counts", "max_desired_counts"],
                candidate=GRID[selected].tolist(), passing=int(passed[:, selected].sum()),
                cases=[dict(ball_dynamics=case[0], servo=case[1], image_lag_ticks=case[2],
                            last_two_seconds_peak_mm=row[0, selected], maximum_radius_mm=row[1, selected],
                            last_two_seconds_max_speed_mm_s=row[2, selected]) for case, row in zip(sets, results)],
                conditions=f"10.4 seconds from right 11.2 mm, handle 0.4 mm at rest. Pass when radius stays below {BALL_STOP_RADIUS_MM:g} mm, last 2 s radius <=6 mm and speed <3 mm/s. Screen varies the moving response and motor breakaway. Ball static friction is omitted and requires a hardware test.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(evaluate(), indent=2, allow_nan=False) + "\n")
