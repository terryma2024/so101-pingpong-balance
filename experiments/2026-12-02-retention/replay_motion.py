"""Validate ball motion using synchronized measured wrist trajectories during three real releases."""

import argparse
import itertools
import json

import numpy as np

from sim.retention_contact import Contact
from sim.retention_env import DATA, RetentionEnv


class RecordedWrists(RetentionEnv):
    def _wrist_motion(self, new_goal):
        # Replay absolute encoder positions. This diagnostic makes no policy decisions.
        return self.next_encoder - self.enc


def contact_bank(easy_start=False):
    if not easy_start:
        return [
            (mu, roll, 0.0008, 0.0)
            for mu, roll in itertools.product(
                (0.04, 0.08, 0.16), (0.0003, 0.00035, 0.0004)
            )
        ]
    return [
        (mu, roll, threshold, tilt)
        for mu in (0.04, 0.08)
        for roll, threshold in (
            (0.00010, 0.00018),
            (0.00015, 0.00024),
            (0.00020, 0.00035),
            (0.00030, 0.00045),
        )
        for tilt in (-0.35, 0.0, 0.35)
    ]


def replay(env, name, easy_start=False):
    with np.load(DATA / (name + ".npz")) as z:
        t = z["host_s"] - z["action_start_host_s"]
        frame = z["frame_host_s"] - z["action_start_host_s"]
        xy = z["xy_mm"]
        enc = np.column_stack([z["present"], z["pitch_present"]])
        goals = np.column_stack([z["goal"], z["pitch_goal"]])
        q = z["launch_q_deg"] if "launch_q_deg" in z else z["matched_empty_q_deg"]
        pose_source = "same release" if "launch_q_deg" in z else "matched empty capture"
        pre = (frame <= 0) & (frame >= -0.5) & np.isfinite(xy).all(axis=1)
        start = np.median(xy[pre], axis=0)
        i = np.flatnonzero(t <= 0)[-1]
        initial, hold = enc[i], goals[i]
        keep = (
            (frame >= 0) & np.isfinite(xy).all(axis=1) & np.r_[True, np.diff(frame) > 0]
        )
        t_obs, xy_obs = frame[keep], xy[keep]
    # Both directions kept in millimetres in the tray coordinates. Compare to the same
    # measured initial centre to remove fixed camera calibration translation.
    end = min(5.0, float(t_obs[-1]))
    n = int(np.floor(end * 30))
    ts = np.arange(n + 1) / 30
    truth = np.column_stack([np.interp(ts, t_obs, xy_obs[:, ax]) for ax in range(2)])
    results = []
    dq = q - env.ref_pose
    base_grade = env.base_grade + [dq[4], -sum(dq[1:4])]
    for mu, rolling, threshold, tilt in contact_bank(easy_start):
        env.reset(
            seed=3,
            options={
                "group": "nominal",
                "start_mm": start,
                "joints_deg": q,
                "start_counts": initial,
                "hold_counts": hold,
                "horizon": ts[-1],
                "velocity_mm_s": [0.0, 0.0],
                "contact": Contact(mu, rolling, threshold),
                "grade_deg": base_grade + [tilt, 0.0],
            },
        )
        track = [start.copy()]
        for tau in ts[1:]:
            env.next_encoder = np.array(
                [np.interp(tau, t, enc[:, j]) for j in range(2)]
            )
            _, _, fall, _, _ = env.step([0.0, 0.0])
            track.append(env.truth[-1].copy())
            if fall:
                break
        pred = np.array(track)
        obs = truth[: len(pred)]
        results.append(
            {
                "mu": mu,
                "rolling_m": rolling,
                "low_speed_rolling_m": threshold,
                "grade_offset_right_deg": tilt,
                "max_displacement_mm": float(
                    np.linalg.norm(pred - start, axis=1).max()
                ),
                "end_xy_mm": pred[-1].tolist(),
                "rmse_xy_mm": float(
                    np.sqrt(np.mean(np.sum((pred - obs) ** 2, axis=1)))
                ),
                "simulated_loss_s": env.fall_s,
                "comparison_s": ts[len(pred) - 1],
            }
        )
    return {
        "recording": name,
        "pose_source": pose_source,
        "start_mm": start.tolist(),
        "span_s": ts[-1],
        "real_max_displacement_mm": float(np.linalg.norm(truth - start, axis=1).max()),
        "real_end_xy_mm": truth[-1].tolist(),
        "models": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--easy-start", action="store_true")
    args = parser.parse_args()
    env = RecordedWrists()
    try:
        rows = [
            replay(env, name, args.easy_start)
            for name in (
                "nov30-direct-right-real",
                "nov30-direct-extended-real",
                "nov30-paired-hold-real",
            )
        ]
        print(json.dumps(rows, indent=2, allow_nan=False))
    finally:
        env.close()
