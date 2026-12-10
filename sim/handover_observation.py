"""Additional sensed state for the five-axis loaded handover policy."""
import numpy as np


def update_ball_average(previous, ball_xy):
    # One-second exponential average at the policy's 30 Hz control rate.
    return previous + (1. - np.exp(-1. / 30.)) * (ball_xy - previous)


def tracking_features(ball_average, register_change_deg, measured_change_deg):
    # Subtract the load-bearing register and encoder origins independently.
    # All channels are zero at a centered handover, across different preloads.
    return np.concatenate((ball_average, (register_change_deg-measured_change_deg) / 5.), axis=-1)
