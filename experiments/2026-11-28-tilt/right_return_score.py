"""Score a right-side return from fresh wrist frames during the 10.4 s control period."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent


def score(z, start, center):
    t = z["frame_host_s"]-start
    new = np.r_[True,np.diff(t)>0]
    valid = np.isfinite(z["xy_mm"]).all(axis=1)
    baseline = new & valid & (z["phase"]=="baseline")
    if not baseline.any():
        return dict(success=False, reason="No valid baseline frames")
    xy0 = np.median(z["xy_mm"][baseline],axis=0)-center
    active = ~np.isin(z["phase"],["baseline","observe"])
    ix = new & valid & active & (t>=0)
    ts, xy = t[ix], z["xy_mm"][ix]-center
    if not ix.any():
        return dict(success=False, reason="No valid active frames")
    stopped = z["host_s"][active][-1]-start
    dt = np.diff(ts)
    tail = ts>=8.4
    speeds = []
    for end in ts[tail]:
        use = (ts>=end-.35) & (ts<=end)
        if np.count_nonzero(use)>=4 and np.ptp(ts[use])>=.20:
            speeds.append(float(np.linalg.norm(np.polyfit(ts[use]-end,xy[use],1)[0])))
    complete = (str(z["reason"])=="time" and stopped>=10.3 and ts[-1]>=10.25 and
                ts[0]<=.15 and len(dt)>0 and dt.max()<=.15 and valid[active].all())
    tail_radius = None if not tail.any() else float(np.linalg.norm(xy[tail],axis=1).max())
    tail_speed = max(speeds) if speeds else None
    corrected = tail.any() and tail_radius < np.linalg.norm(xy0)
    supplemental = bool(z.get("supplemental_placement", False))
    phases = sorted(set(z["phase"][active].tolist()))
    return dict(center_mm=center.tolist(),supplemental_placement=supplemental,baseline_relative_to_center_mm=xy0.tolist(),
                baseline_peak_from_median_mm=float(np.linalg.norm(z["xy_mm"][baseline]-center-xy0,axis=1).max()),
                end_control_s=float(stopped),reason=str(z["reason"]),phases=phases,pose_changed=bool(np.ptp(z["present"][active])>0),
                initial_to_last_mm=(xy[-1]-xy0).tolist(),last_relative_to_center_mm=xy[-1].tolist(),
                closest_mm=float(np.linalg.norm(xy,axis=1).min()),max_radius_mm=float(np.linalg.norm(xy,axis=1).max()),
                largest_frame_gap_s=float(dt.max()) if len(dt) else None,tail_frames=int(tail.sum()),
                tail_peak_radius_mm=tail_radius,tail_peak_speed_mm_s=tail_speed,
                success=bool(not supplemental and complete and np.ptp(z["present"][active])>0 and 7<=xy0[0]<=11 and abs(xy0[1])<=3.5
                             and corrected and tail_radius<=6 and len(speeds)==int(tail.sum()) and tail_speed<3),
                speed_method="Linear regression over up to 0.35 s of received, distinct frames; at least "
                             "0.20 s and four frames. Score final two seconds of active control only.")


if __name__ == "__main__":
    with np.load(ROOT/"nov30-short-boost-real.npz") as c:
        center = np.median(c["xy_mm"][c["phase"]=="baseline"],axis=0)
    with np.load(sys.argv[1]) as z:
        print(json.dumps(score(z,float(z["action_start_host_s"]),center),indent=2,allow_nan=False))
