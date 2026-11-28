"""Short-horizon counterfactual: add causal pitch feedback to measured roll-only trajectories.

Retain the recorded lateral trajectory and unmodelled tip acceleration. Integrate only
the change from a pitch actuator, with a bounded register slew and measured deadband.
This is a local perturbation exercise, valid only through each original stop.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from rolling_bias_transfer import GAIN, track

ROOT = Path(__file__).resolve().parent
DT = 1 / 30
COUNT = 360 / 4095
SETTINGS = np.array(list(itertools.product([.15, .30, .45, .60], [1., 2., 4.],
                                          [14, 18, 20], [1., 2.5, 4.])))
SCENARIOS = ((14, .7, 1, 1.), (16, .5, 2, .7), (12, .8, 1, 1.3))


def replay(name, scenario, *, measured_pitch=False):
    with np.load(ROOT / f"{name}.npz") as z:
        anchor = z['action_start_host_s']
        frame, xy = track(z, 'wrist_detection', anchor)
        end = (z['host_s'][z['phase'] == 'observe'][0] - anchor)
    start = np.median(xy[(frame < 0) & (frame > -2)], axis=0)
    selected = (frame >= -.25) & (frame <= end)
    frame, xy = frame[selected], xy[selected]
    t = np.arange(0, frame[-1] + 1e-9, DT)
    n = len(SETTINGS)
    look, dead, magnitude, gain = SETTINGS.T
    threshold, rate, lag, authority = scenario
    desired = np.zeros(n)
    encoder = np.zeros(n)
    initial_gap = 14 if measured_pitch else 0
    correction = np.zeros(n)
    dv = np.zeros(n)
    corrections = [correction.copy()]
    v = np.zeros(n)
    last_y = np.full(n, start[1])
    last_frame = frame[0]
    onset = False
    maximum_tip = np.zeros(n)
    maximum_radius = np.zeros(n)
    max_pitch = np.zeros(n)
    for i, tick in enumerate(t):
        j = np.searchsorted(frame, tick, side='right') - 1
        if j < 0:
            continue
        stamp = frame[j]
        # Reapply exposure and capture lag to the simulated change in the observation.
        k = max(0, min(i, int(np.floor(stamp / DT)) - lag))
        y_obs = xy[j, 1] + corrections[k]
        if stamp > last_frame:
            v = .5 * v + .5 * (y_obs-last_y)/(stamp-last_frame)
            last_y = y_obs
            last_frame = stamp
        onset |= abs(xy[j, 0]-start[0]) > 1.2
        forecast = y_obs + look * v
        request = np.where(onset & (np.abs(forecast) > dead),
                           -np.sign(forecast) * np.minimum(20, magnitude + gain * np.abs(forecast)), 0.)
        desired += np.clip(request - desired, -2, 2)
        gap = desired - (encoder + initial_gap)
        # The measured 20-count flex steps moved -8 to +9 encoder counts.
        if measured_pitch:
            # Actual 2363 goal, 2377 encoder launch. Low register 2343 reached 2373.
            # The positive direction tracked the register during the lower-tip pulse.
            plateau = np.where(gap <= -32, desired + 30 - initial_gap,
                               np.where(gap >= 3, desired - initial_gap, encoder))
        else:
            plateau = np.where(np.abs(gap) >= threshold, desired - np.sign(gap)*(threshold-3), encoder)
        encoder += rate * (plateau - encoder)
        max_pitch = np.maximum(max_pitch, np.abs(encoder * COUNT))
        tip = np.interp(tick, frame, xy[:,1]) + correction
        right = np.interp(tick, frame, xy[:,0])
        maximum_tip = np.maximum(maximum_tip, np.abs(tip))
        maximum_radius = np.maximum(maximum_radius, np.hypot(right, tip))
        # Integrate incremental acceleration only while the baseline ball is rolling.
        accel = authority * GAIN * encoder * COUNT * onset
        correction += DT * dv + .5 * DT**2 * accel
        dv += DT * accel
        corrections.append(correction.copy())
    observed = np.column_stack([np.interp(t, frame, component) for component in xy.T])
    return dict(peak_tip=maximum_tip, peak_radius=maximum_radius, last_tip=tip,
                max_pitch=max_pitch, observed_peak_tip=float(np.max(abs(observed[:,1]))),
                observed_peak_radius=float(np.max(np.linalg.norm(observed,axis=1))),
                horizon_s=float(t[-1]), observed_last_tick_tip=float(np.interp(t[-1],frame,xy[:,1])))


def evaluate():
    train = [replay('right-active-braking', scenario) for scenario in SCENARIOS]
    test = [replay('early-brake-real', scenario) for scenario in SCENARIOS]
    # Metric uses only single-axis tip error because lateral dynamics are fixed.
    cost = np.max([r['peak_tip'] for r in train],axis=0) + .2 * np.mean([abs(r['last_tip']) for r in train],axis=0)
    i = int(np.argmin(cost))
    out = dict(setting=dict(zip(('preview_s','deadband_mm','takeup_counts','counts_per_mm'),SETTINGS[i].tolist())),
               limits=dict(command_counts=20, slew_counts_per_tick=2, loop_hz=30),
               scenarios=[dict(threshold_counts=d, rate=r, frame_lag_ticks=l, acceleration_scale=a)
                          for d,r,l,a in SCENARIOS], runs={})
    for name, runs in [('fit_right_active_braking',train),('heldout_early_brake_real',test)]:
        out['runs'][name] = [{k:float(v[i]) if isinstance(v,np.ndarray) else v for k,v in row.items()} for row in runs]
    measured = replay('early-brake-real', (14, .7, 1, 1.), measured_pitch=True)
    out['measured_asymmetric_pitch_holdout'] = {
        k:float(v[i]) if isinstance(v,np.ndarray) else v for k,v in measured.items()}
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(evaluate(),indent=2,allow_nan=False)+'\n')
