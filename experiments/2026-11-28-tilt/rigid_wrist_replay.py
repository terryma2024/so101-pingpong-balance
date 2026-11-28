"""Compare rigid-body MuJoCo replay of wrist encoder histories to real ball displacements."""
import argparse
import json
from pathlib import Path

import numpy as np

from contact_pose_transfer import grade
from kinematic_replay import prescribed_motion
from rolling_bias_transfer import track
from sim.env import BalanceEnv, follower_angles

ROOT = Path(__file__).resolve().parent
OUTLINE_TRACES = {"left-catch-real": "moving", "stable-hold-active": "stationary"}


def evaluate(name, resistance_deg=None, grade_reference=None, pitch_bench=None, side_motion=None):
    with np.load(ROOT / (name + ".npz")) as z:
        origin = z["action_start_host_s"]
        motor = z["host_s"] - origin
        stop = motor[z["phase"] == "observe"][0]
        if name in OUTLINE_TRACES:
            key = OUTLINE_TRACES[name]
            with np.load(ROOT / "silhouette-session.npz") as recorded:
                frame, xy = recorded[key+"_t"], recorded[key+"_sphere_mm"]
        elif "wrist_silhouette_mm" in z:
            frame, xy = z["wrist_host_s"] - origin, z["wrist_silhouette_mm"]
        else:
            frame, xy = track(z, "wrist_detection", origin)
        good = np.isfinite(xy).all(axis=1)
        start = np.median(xy[good & (frame < 0) & (frame >= -2)], axis=0)
        keep = good & (frame >= .04) & (frame < min(stop, 2.))
        observed, t = xy[keep], frame[keep] - .04
        first = np.searchsorted(motor, 0.)
        q0 = z["launch_q_deg"].copy()
        q0[4] += (z["present"][first]-z["launch_raw"]) * 360/4095
        # Include the last motor sample bracketing the last camera exposure.
        window = slice(first, np.searchsorted(motor, t[-1]) + 1)
        angles = np.tile(q0, (len(motor[window]), 1))
        for axis, key in ((4, "present"), (3, "pitch_present")):
            if key in z:
                angles[:, axis] += (z[key][window] - z[key][first]) * 360/4095
        if pitch_bench is not None:
            bench_t, delta = pitch_bench
            angles[:, 3] = q0[3] + np.interp(motor[window], bench_t, delta)*360/4095
        if side_motion is not None:
            side_t, rotation = side_motion
            for axis, delta in zip((4, 3), rotation.T, strict=True):
                interp = np.interp(motor[window], side_t, delta)
                angles[:, axis] = q0[axis] + interp - interp[0]
    env = BalanceEnv(tray="fan", wrist_model="my_follower", measured_mount=True)
    try:
        if resistance_deg is not None:
            contacts = [env.ball_geom, *env.contact_geoms]
            env.m.geom_condim[contacts] = 6
            env.m.geom_friction[contacts, 2] = env.ball_radius * np.tan(np.radians(resistance_deg))
        initial_grade = None
        if grade_reference is not None:
            reference_pose, offset = grade_reference
            initial_grade = grade(q0) - grade(reference_pose) + offset
        grid, path, edge = prescribed_motion(env, motor[window], np.stack([follower_angles(q) for q in angles]),
                                             start/1000, initial_grade)
    finally:
        env.close()
    valid = t <= grid[-1]
    pred = 1000 * np.column_stack([np.interp(t[valid], grid, axis) for axis in path.T])
    obs = observed[valid]
    return dict(horizon_s=float(t[valid][-1]), simulated_delta_mm=(pred[-1]-start).tolist(),
                measured_delta_mm=(obs[-1]-start).tolist(), edge_time_s=edge,
                rmse_mm=float(np.mean(np.sum((pred-obs)**2, axis=1))**.5))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads((ROOT / "contact-pose-transfer.json").read_text())
    static, sliding, bias_u, bias_w, _, _ = reference["common_encoder_reference"]["uniform"]["parameter"]
    fitted_grade = np.asarray(reference["common_reference_deg"]), np.array([bias_u, bias_w])
    configs = {
        "published_contact": (None, None),
        "rolling_drag": (sliding, None),
        "breakaway": (static, None),
        "breakaway_with_fitted_grade": (static, fitted_grade),
    }
    report = dict(
        resistance_deg={k: config[0] for k, config in configs.items()},
        assumptions="Measured mount and wrist encoder histories. Other axes fixed, launch stationary. Compare camera positions at receipt time minus 40 ms, through control stop or two seconds. All variants assume an initially level fan except the last, which uses the previously fitted uniform grade at the measured launch pose. The two rolling contact coefficients are effective lengths computed as ball radius times tangent of a previously identified resistance angle.",
        trials={name: {kind: evaluate(name, *config) for kind, config in configs.items()} for name in args.trials},
    )
    # Keep the recorded roll and start position fixed while applying the independent
    # empty-tray pitch histories. This predicts the short-range differential effect.
    if "left-catch-real" in args.trials:
        paired = {}
        with np.load(ROOT/"left-pitch-empty.npz") as bench:
            for seq in (1, 2):
                subset = bench["sequence"] == seq
                stamp = bench["t"][subset]
                t = stamp - stamp[bench["phase"][subset] == "hold"][0]
                counts = bench["present"][subset] - bench["anchor"]
                forecasts = {}
                for kind, config in configs.items():
                    row = evaluate("left-catch-real", *config, pitch_bench=(t, counts))
                    original = report["trials"]["left-catch-real"][kind]
                    delta = np.array(row["simulated_delta_mm"]) - original["simulated_delta_mm"]
                    forecasts[kind] = dict(paired_change_mm=row["simulated_delta_mm"],
                                           incremental_pitch_effect_mm=delta.tolist())
                paired[str(seq)] = forecasts
        report["left_paired_forecast_from_empty_pitch"] = paired
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
