"""Forecast short hand-free real trajectories from causal ball state and recorded encoders."""
import argparse
import json
from pathlib import Path

import numpy as np

from sim.handover_roll import DT, GRAVITY, TRANSLATION, HandoverRoll


def forecast(env, point, velocity, q, keep_level):
    env.p[:] = point
    env.v[:] = velocity
    env.past_v[:] = env.travel * ((q[1] - q[0]) @ TRANSLATION.T) / DT
    path = []
    for previous, pose in zip(q[1:-1], q[2:]):
        speed_tray = env.travel * ((pose - previous) @ TRANSLATION.T) / DT
        if keep_level:
            speed_tray = env.past_v * 0
        env.v += env.past_v - speed_tray
        env.past_v = speed_tray
        accel = env.base_accel() + (0 if keep_level else env.slope_gain * (pose @ GRAVITY.T))
        free = env.v + DT * accel
        norm = np.linalg.norm(free, axis=1, keepdims=True)
        v = free * np.maximum(0., 1. - DT * env.drag / np.maximum(norm, 1e-9))
        env.p += DT * .5 * (env.v + v)
        env.v = v
        path.append(env.p.copy())
    return np.array(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    result = []
    for recording, start, end in [('145954', 13.05, 14.05), ('145954', 40.97, 41.60),
                                  ('150726', 16.68, 17.38), ('150726', 17.18, 17.87)]:
        with np.load(f'logs/real_{recording}.npz') as z:
            times, idx = np.unique(z['frame_s'], return_index=True)
            times -= .045  # approximate exposure-to-host time in the wrist camera
            xy = z['est'][idx,:2] * 80
            used = (times >= start-.20) & (times <= start)
            # Fit position and velocity only to frames available at forecast start.
            coef = np.polynomial.polynomial.polyfit(times[used]-start, xy[used], 1)
            point, velocity = coef
            query = np.arange(start, end, DT)
            target = np.stack([np.interp(query,times,x) for x in xy.T],axis=1)
            q = np.stack([np.interp(np.r_[start-DT,query],z['t'],v) for v in (z['q']-z['home_deg']).T],axis=1)
        errors = {}
        for label, keep_level in [('loaded',False),('flat',True)]:
            env = HandoverRoll.from_files(256,800,'outputs/real-handover/play-calibration.json','logs/real_145643.npz')
            predictions = forecast(env,point,velocity,q,keep_level)
            pred = np.median(predictions,axis=1)
            err = np.linalg.norm(pred-target[1:],axis=1)
            errors[label] = dict(median_mm=float(np.median(err)), end_mm=float(err[-1]),
                                 end_xy=pred[-1].tolist())
        linear = point + (query-start)[:,None]*velocity
        errors['constant_velocity'] = dict(end_mm=float(np.linalg.norm(linear[-1]-target[-1])))
        result.append(dict(recording=recording,start_s=start,end_s=query[-1],frames=int(used.sum()),
                           initial_speed_mm_s=float(np.linalg.norm(velocity)), true_end_xy=target[-1].tolist(), **errors))
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    for row in result:
        print(row['recording'],row['start_s'],{k:round(row[k]['end_mm'],1) for k in ('loaded','flat','constant_velocity')})

if __name__ == '__main__':
    main()
