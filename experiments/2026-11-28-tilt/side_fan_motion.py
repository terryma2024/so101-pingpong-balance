"""Measure tray rotation and ball displacement in the fixed side view of the left catch."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from rigid_wrist_replay import ROOT, evaluate as replay


def corners(image, mask):
    return cv2.goodFeaturesToTrack(image, 160, .006, 4, mask=mask)


def track(reference, image, points):
    kw = dict(winSize=(15, 15), maxLevel=2)
    current, ok, _ = cv2.calcOpticalFlowPyrLK(reference, image, points, None, **kw)
    back, good, _ = cv2.calcOpticalFlowPyrLK(image, reference, current, None, **kw)
    valid = ok.ravel().astype(bool) & good.ravel().astype(bool)
    valid &= np.linalg.norm((back-points)[:, 0], axis=1) < .45
    return current, valid


class SideView:
    def __init__(self, template, reference, points):
        self.reference = reference
        self.points, self.valid = track(template, reference, points)
        mask = np.zeros_like(reference)
        mask[192:281, 270:460] = 255
        mask[10:67, 375:485] = 255
        self.background = corners(reference, mask)

    def motion(self, image):
        current, valid = track(self.reference, image, self.points)
        background, good = track(self.reference, image, self.background)
        if good.sum() < 8:
            raise ValueError("Insufficient fixed background features")
        drift = np.median((background-self.background)[good, 0], axis=0)
        motion = (current-self.points)[:, 0]-drift
        motion[~(valid & self.valid)] = np.nan
        return motion


def ball_center(frame):
    # Lower outline merges with the shadow. Fit only the upper orange boundary.
    hsv = cv2.cvtColor(frame[60:165, 290:445], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (4, 115, 130), (26, 255, 255))
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    candidates = [c for c in contours if 850 < cv2.contourArea(c) < 2600]
    if len(candidates) != 1:
        raise ValueError("Ambiguous side ball")
    component = cv2.drawContours(np.zeros_like(mask), candidates, 0, 255, -1)
    x = np.where(component.any(axis=0))[0]
    y = np.argmax(component[:, x], axis=0)
    keep = y < y.min()+14
    x, y = x[keep], y[keep]
    for _ in range(2):
        design = np.column_stack([2*x, 2*y, np.ones(len(x))])
        cx, cy, c = np.linalg.lstsq(design, x*x+y*y, rcond=None)[0]
        radius = np.sqrt(c+cx*cx+cy*cy)
        keep = abs(np.hypot(x-cx, y-cy)-radius) < 1.2
        x, y = x[keep], y[keep]
    if len(x) < 16 or not 17 < radius < 30:
        raise ValueError("Insufficient side ball arc")
    return np.array([cx+290, cy+60])


def extract(roll_dir, pitch_dir, movie, times, target):
    cap = cv2.VideoCapture(str(movie))
    indices = np.flatnonzero((times >= -1.8) & (times <= 1.57))
    if not len(indices):
        raise ValueError("Missing side frames before control stop")
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(indices[0]))
    frames = []
    try:
        for _ in indices:
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Side movie shorter than capture timestamps")
            frames.append(frame)
    finally:
        cap.release()
    template = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(template)
    rim = [(232, 124), (248, 110), (281, 104), (354, 103), (405, 114),
           (440, 131), (455, 157), (440, 178), (410, 183), (340, 176),
           (290, 170), (253, 157), (230, 140)]
    cv2.fillPoly(mask, [np.array(rim)], 255)
    mask[65:154, 321:415] = 0
    points = corners(template, mask)
    loaded = SideView(template, template, points)
    data = dict(points=points[:, 0], side_s=times[indices],
                ball_px=np.array([ball_center(frame) for frame in frames]),
                fan_px=np.array([loaded.motion(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)) for frame in frames]))
    for name in ("plus", "minus", "plus-repeat"):
        directory = roll_dir/name
        meta = json.loads((directory/"result.json").read_text())
        with np.load(directory/"side-frames.npz") as trace:
            t, gray = trace["t"], trace["gray"]
        base = gray[(t>-.6) & (t<-.05)]
        view = SideView(template, base[0], points)
        # Use multiple frames on each plateau to suppress codec and tracking jitter.
        field = np.median([view.motion(f) for f in gray[(t>.75) & (t<1.16)]], axis=0)
        data[name] = field - np.median([view.motion(f) for f in base], axis=0)
        data[name+"_deg"] = meta["step_deg"]-meta["initial_deg"]
    with np.load(pitch_dir/"bench.npz") as bench:
        for i in (1, 2):
            name = f"pitch-{i}"
            start, end = [cv2.imread(str(pitch_dir/f"{name}-{phase}.png"), 0) for phase in ("hold", "lift")]
            data[name] = SideView(template, start, points).motion(end)
            selected = (bench["sequence"]==i) & (bench["phase"]=="lift")
            data[name+"_deg"] = (bench["present"][selected][-1]-bench["anchor"])*360/4095
    np.savez_compressed(target, **data)


def evaluate(data, trace):
    roll = sum(data[n]*data[n+"_deg"] for n in ("plus", "minus"))
    roll /= sum(data[n+"_deg"]**2 for n in ("plus", "minus"))
    pitch = data["pitch-1"]/data["pitch-1_deg"]
    use = np.isfinite(np.column_stack([roll, pitch])).all(axis=1)

    def axes(field, subset=use):
        good = subset & np.isfinite(field).all(axis=1)
        design = np.column_stack([roll[good].ravel(), pitch[good].ravel()])
        if good.sum() < 12 or np.linalg.cond(design) > 12:
            raise ValueError("Two rotation fields poorly distinguished")
        return np.linalg.lstsq(design, field[good].ravel(), rcond=None)[0]

    t, fan, ball = data["side_s"], data["fan_px"], data["ball_px"]
    base = t < 0
    center = np.median(ball[base], axis=0)
    displacement = ball-center
    delta = fan-np.median(fan[base], axis=0)
    equivalent = np.array([axes(v) for v in delta])
    feature_motion = np.array([np.nanmedian(np.linalg.norm(v,axis=1)) for v in delta])
    enc_t = trace["host_s"]-trace["action_start_host_s"]
    roll_enc = (np.interp(t-.04, enc_t, trace["present"])-trace["launch_raw"])*360/4095
    roll_enc -= np.median(roll_enc[base])
    active = ~base
    onset = np.flatnonzero(active & (np.linalg.norm(displacement,axis=1)>3.))
    features = data["points"][:, 0]
    bounds = np.linspace(features.min(), features.max()+1, 5)
    omit_band = []
    for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
        keep = use & ((features < lo) | (features >= hi))
        rotations = np.array([axes(v, keep) for v in delta[active]])
        omit_band.append(float(abs(rotations[:, 1]).max()))
    resistance = json.loads((ROOT/"rigid-wrist-replay.json").read_text())["resistance_deg"]["breakaway"]
    optically_driven = replay("left-catch-real", resistance, side_motion=(t-.04, equivalent))
    return dict(axes="Optical displacements projected onto signed empty-tray roll and pitch fields. Degrees are equivalent joint movement, not an absolute surface grade. Side ball displacement is in camera pixels.",
                calibration_features=int(use.sum()),
                checks={n:dict(encoder_deg=float(data[n+"_deg"]), side_roll_pitch_deg=axes(data[n]).tolist())
                        for n in ("plus-repeat", "pitch-2")},
                baseline_peak_ball_px=float(np.linalg.norm(displacement[base],axis=1).max()),
                baseline_peak_equivalent_deg=np.max(abs(equivalent[base]),axis=0).tolist(),
                active_equivalent_min_deg=equivalent[active].min(axis=0).tolist(),
                active_equivalent_max_deg=equivalent[active].max(axis=0).tolist(),
                active_roll_encoder_rmse_deg=float(np.mean((equivalent[active,0]-roll_enc[active])**2)**.5),
                peak_abs_pitch_deg_omitting_each_horizontal_band=omit_band,
                optical_pose_replay_40ms_lag=optically_driven,
                first_ball_excursion_over_3_px_s=float(t[onset[0]]) if len(onset) else None,
                final_side_s=float(t[-1]), final_ball_displacement_px=displacement[-1].tolist(),
                peak_median_fan_feature_displacement_px=float(feature_motion[active].max()),
                trace_columns=["receipt_s", "side_roll_deg", "side_pitch_deg", "encoder_roll_deg_40ms_lag", "ball_dx_px", "ball_dy_px"],
                trace=np.column_stack([t, equivalent, roll_enc, displacement]).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", nargs=3, type=Path, metavar=("EMPTY_ROLL_DIR", "EMPTY_PITCH_DIR", "SIDE_MOVIE"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with np.load(Path(__file__).with_name("left-catch-real.npz")) as trace:
        if args.extract:
            extract(*args.extract, trace["side_host_s"]-trace["action_start_host_s"], args.data)
        with np.load(args.data) as data:
            result = evaluate(data, trace)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
