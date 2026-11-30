"""Test intermittent feedback on translated copies of two measured pulse trajectories."""
from pathlib import Path
import json

import numpy as np

from sim.fan_tray import BALL_STOP_RADIUS_MM
from rest_angle_pulse import RightReturn
from left_paired_control import limited_goals

ROOT = Path(__file__).resolve().parent


def replay(filename, offset):
    with np.load(ROOT / filename) as z:
        ts = z["frame_host_s"] - z["action_start_host_s"]
        initial = np.median(z["xy_mm"][z["phase"]=="baseline"], axis=0)
        ok = np.r_[True, np.diff(ts)>0] & np.isfinite(z["xy_mm"]).all(axis=1) & (ts>=0)
        t, movement = ts[ok], z["xy_mm"][ok] - initial
        tick = z["host_s"] - z["action_start_host_s"]
        raw = z["present"]
    center = np.zeros(2)
    position = origin = np.array([float(offset),0.])
    pitch = 2344
    ctl = RightReturn(origin,center,pitch)
    start = 0.
    goals = np.array([2093,pitch])
    positions, times = [], []
    for now in np.arange(0,10.4,1/30):
        local = now-start
        change = np.array([np.interp(local,t,c) for c in movement.T])
        position = origin + change
        positions.append(position)
        times.append(now)
        if np.linalg.norm(position) >= BALL_STOP_RADIUS_MM:
            break
        count = ctl.count
        encoder = int(round(np.interp(local,tick,raw)))
        goals = limited_goals(ctl,now,position,now,[encoder,pitch],goals)
        if ctl.count != count:
            origin = position.copy()
            start = now
    xy = np.array(positions)
    late = xy[np.array(times)>=8.4]
    return dict(offset=offset,pulses=ctl.count,stop_s=times[-1],peak_radius=float(np.linalg.norm(xy,axis=1).max()),
                final_xy=position.tolist(),
                last_2s_max_radius=float(np.linalg.norm(late,axis=1).max()) if len(late) else None)


if __name__ == "__main__":
    names = ["nov30-short-boost-real.npz","nov30-lifted-pulse-real.npz"]
    rows = {n:[replay(n,x) for x in (7,9,11)] for n in names}
    print(json.dumps(dict(assumption="Translate the observed ball displacement from each pulse to the current "
                           "starting point. Subsequent pulses repeat the same displacement. The preceding longer "
                           "pulse is a moving-contact stress case. This ignores spatially varying friction and "
                           "cannot establish that an independent right-side release will settle.",rows=rows),indent=2))
