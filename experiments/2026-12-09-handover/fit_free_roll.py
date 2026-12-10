"""Fit effective rolling accelerations on hand-free wrist video and encoder intervals."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

from perception.wrist_sphere import project_features, sphere_pixels
from sim.handover_roll import GRAVITY, TRANSLATION


# Side video identified these intervals with the operator's hand clear.
RECORDINGS = {
    "152913": ("152833", [(11.1,22.8),(24.5,35.)]),
    "153621": ("153459", [(9.3,29.6),(32.6,35.2),(37.4,58.3),(66.7,71.3),(73.3,75.6)]),
    "160015": ("155950", [(10.55,15.7),(17.5,20.3)]),
}


def positions(video, log, metric):
    cap = cv2.VideoCapture(str(video))
    times, features = [], []
    try:
        for stamp, detection in zip(log["frame_s"],log["det"],strict=True):
            ok, frame = cap.read()
            if not ok:
                raise OSError(f"short wrist recording: {video}")
            if not times or stamp != times[-1]:
                times.append(stamp)
                features.append(project_features(sphere_pixels(frame,detection)))
    finally:
        cap.release()
    t, features = np.asarray(times), np.asarray(features)
    origin = np.nanmedian(features[(t>.1) & (t<3.)],axis=0)
    good = np.isfinite(features).all(axis=1)
    return t[good]-.045, (features[good]-origin) @ metric


def windows(log, t, xy, intervals):
    for begin,end in intervals:
        time = np.arange(begin,end,1/30)
        position = np.column_stack([np.interp(time,t,axis) for axis in xy.T])
        angles = np.column_stack([np.interp(time,log["t"],axis) for axis in (log["q"]-log["home_deg"]).T])
        def smooth(x, derivative):
            return savgol_filter(x,13,2,deriv=derivative,delta=1/30,axis=0)
        velocity, tray_velocity = smooth(position,1), smooth(angles @ TRANSLATION.T,1)
        position = smooth(position,0)
        for start in range(7,len(time)-19,4):
            finish = start+12
            section = slice(start,finish)
            speed = np.linalg.norm(velocity[section],axis=1)
            if np.min(speed)<4. or np.median(speed)<9.:
                continue
            yield ((velocity[finish]-velocity[start])/.4, (velocity[section]/speed[:,None]).mean(0),
                   velocity[section].mean(0), (angles[section] @ GRAVITY.T).mean(0),
                   (tray_velocity[finish]-tray_velocity[start])/.4, position[section].mean(0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--logs",type=Path,default=Path("logs"))
    a = p.parse_args()
    metric = np.array(json.loads(Path("hardware/my_follower_sphere.json").read_text())["mm_per_feature"])
    data, source = [], []
    for name,(video,sections) in RECORDINGS.items():
        with np.load(a.logs/f"real_{name}.npz") as log:
            t, xy = positions(a.logs/f"real_{video}.mp4", log, metric)
            rows = list(windows(log,t,xy,sections))
            data.extend(rows)
            source.extend([name]*len(rows))
    source = np.array(source)
    accel, direction, velocity, gravity, tray, position = map(np.asarray,zip(*data,strict=True))
    def predict(x):
        return (gravity*x[:2] - x[2]*direction - x[3]*velocity - x[4]*tray + x[5:7]
                + position*x[7:9] + position[:,::-1]*x[9])
    nominal = np.r_[1.,1.,19.5,0.,.58,0.,0.,0.,0.,0.]
    results = {}
    for name in RECORDINGS:
        test = source==name
        fit = least_squares(lambda x:(predict(x)-accel)[~test].ravel(),nominal,
                            bounds=([.25,.25,0,0,0,-80,-80,-8,-8,-5],[1.8,1.8,200,7,1.2,80,80,8,8,5]),
                            loss="soft_l1",f_scale=24.)
        def score(x):
            return float(np.median(np.linalg.norm((predict(x)-accel)[test],axis=1)))
        results[name] = dict(held_windows=int(test.sum()), fitted_mm_s2=score(fit.x),
                             nominal_mm_s2=score(nominal), parameters=fit.x.tolist())
    a.output.write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))


if __name__ == "__main__":
    main()
