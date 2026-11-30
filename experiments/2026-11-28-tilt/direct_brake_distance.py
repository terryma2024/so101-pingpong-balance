"""Estimate remaining stopping distance from causal camera velocities in the extended direct trial."""
import json
import numpy as np

from direct_return_screen import ROOT, recorded, hybrid_path


def braking_windows(t, host, xy, unique, receipt):
    rows = []
    for i in receipt:
        window = unique & (t > t[i]-.25) & (t <= t[i])
        if window.sum() < 4 or np.ptp(t[window]) < .15:
            continue
        v = np.polyfit(t[window]-t[i], xy[window], 1)[0]
        speed = np.linalg.norm(v)
        if speed < 1:
            continue
        projection = xy[i] @ (v/speed)
        disc = projection**2 + 6**2 - xy[i] @ xy[i]
        if disc <= 0:
            continue
        distance = -projection + np.sqrt(disc)
        if distance <= 0:
            continue
        rows.append(dict(host_s=float(host[i]), position_mm=xy[i].tolist(), velocity_mm_s=v.tolist(),
                         distance_to_far_boundary_mm=float(distance), available_at_constant_velocity_s=float(distance/speed),
                         immediate_min_deceleration_mm_s2=float(speed**2/(2*distance))))
    return rows


def evaluate():
    name = "nov30-direct-extended-real"
    with np.load(ROOT / "nov30-short-boost-real.npz") as z:
        center = np.median(z["xy_mm"][z["phase"] == "baseline"], axis=0)
    with np.load(ROOT / (name + ".npz")) as z:
        origin = z["action_start_host_s"]
        t = z["frame_host_s"] - origin
        host = z["host_s"] - origin
        xy = z["xy_mm"] - center
        active = ~np.isin(z["phase"], ["observe", "baseline"])
        unique = np.r_[True, np.diff(t)>0] & np.isfinite(xy).all(axis=1)
        q = z["matched_empty_q_deg"]
        after = unique & (t >= 4) & (t <= 6)
        receipt = np.flatnonzero(unique & active & (host >= .50) & (host <= 1.05))
    rows = braking_windows(t, host, xy, unique, receipt)
    pose, ts, raw, initial, ft, obs = recorded(name, q)
    prediction = json.loads((ROOT / "nov30-direct-return-screen.json").read_text())["static_and_rolling"][0]
    clock, path, edge = hybrid_path(pose, np.r_[ts,6.], np.r_[raw,raw[-1]], initial, prediction["model"])
    sim = np.column_stack([np.interp(ft, clock, col) for col in path.T])
    return dict(assumptions="Velocity is a causal fit to at least four distinct camera samples in the past "
                "0.25 s. Straight-line motion followed by constant deceleration opposite to velocity. "
                "Distance is to the far intersection with the 6 mm disk; no allowance for frame age, "
                "actuator lag, cross-slope, or tracking error. It is an optimistic braking requirement.",
                clock="host receipt", causal_braking=rows, post_stop_4_to_6s_median_mm=np.median(xy[after],axis=0).tolist(),
                post_stop_frames=int(after.sum()), active_rmse_measured_grade_model_mm=float(np.sqrt(np.mean(np.sum((sim-obs)**2,axis=1)))),
                model_final_at_guard_relative_to_center_mm=(sim[-1]-center).tolist(),
                actual_final_at_guard_relative_to_center_mm=(obs[-1]-center).tolist())


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, allow_nan=False))
