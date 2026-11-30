"""Compare measured wrist alternatives at the second restart of the adjacent-start trial."""

import json

import numpy as np
from kinematic_replay import prescribed_motion
from rolling_bias_transfer import DEG, ROOT, tray_grade

from sim.env import BalanceEnv, follower_angles


def evaluate():
    score = json.loads((ROOT / "nov30-handle-adjacent-real.json").read_text())
    center = np.array(score["center_mm"])
    with np.load(ROOT / "nov30-handle-adjacent-real.npz") as z:
        t = z["host_s"] - z["action_start_host_s"]
        ft = z["frame_host_s"] - z["action_start_host_s"] - 0.04
        xy = z["xy_mm"] - center
        phase = z["phase"]
        active = ~np.isin(phase, ["baseline", "observe"])
        restart = np.flatnonzero(
            (phase == "restart") & (np.roll(phase, 1) != "restart")
        )
        # Rows record the phase and encoder before computing and writing the next target.
        assert len(restart) == 2
        branch = restart[1] - 1
        fresh = np.r_[True, np.diff(ft) > 0] & np.isfinite(xy).all(axis=1)
        history = fresh & (t <= t[branch]) & (ft >= ft[branch] - 0.40)
        velocity, initial = np.polyfit(ft[history] - t[branch], xy[history], 1)
        observed = fresh & active
        end = ft[observed][-1]
        times = np.r_[np.arange(t[branch], end, 1 / 120), end]
        elapsed = times - t[branch]
        encoder = np.column_stack([z["present"], z["pitch_present"]])
        measured = np.column_stack([np.interp(times, t, col) for col in encoder.T])
        actual_xy = xy[observed][-1]
        launch_raw, pose = z["launch_roll_pitch_counts"], z["launch_q_deg"]

    held = np.broadcast_to(measured[0], measured.shape)
    profiles = {
        "measured": measured,
        "hold_both": held,
        "keep_pitch": np.column_stack([measured[:, 0], held[:, 1]]),
    }
    for filename, index in [
        ("nov30-direct-empty.npz", 1),
        ("nov30-middle-measured.npz", 3),
        ("nov30-middle-measured.npz", 4),
    ]:
        with np.load(ROOT / filename) as bench:
            take = bench["sequence"] == index
            times_bench = bench["t"][take]
            roll = bench["present"][take]
            assert times_bench[-1] >= elapsed[-1]
            offset = np.interp(elapsed, times_bench, roll) - roll[0]
            profiles[f"{filename}:{index}"] = np.column_stack(
                [held[:, 0] + offset, held[:, 1]]
            )

    # The earlier empty returns passed through this branch's pitch angle.
    # Hold that angle until the recorded response catches up rather than adding
    # a fictitious step at t=0 or extrapolating beyond a measured angle.
    with np.load(ROOT / "advanced-pitch-preload.npz") as bench:
        for sequence in (1, 2, 3, 4):
            take = (bench["sequence"] == sequence) & (bench["phase"] == "return")
            clock = bench["t"][take]
            clock = clock - clock[0]
            if clock[-1] < elapsed[-1]:
                raise ValueError("Pitch return ends before comparison frame")
            pitch = np.maximum(
                held[:, 1], np.interp(elapsed, clock, bench["present"][take])
            )
            for roll_name in (
                "measured",
                "nov30-middle-measured.npz:3",
                "nov30-middle-measured.npz:4",
            ):
                profiles[f"{roll_name}/pitch-return-{sequence}"] = np.column_stack(
                    [profiles[roll_name][:, 0], pitch]
                )

    rows = []
    env = BalanceEnv(tray="fan", wrist_model="my_follower", measured_mount=True)
    try:
        for drag in (0.0, 0.6268, 0.9564):
            ids = [env.ball_geom, *env.contact_geoms]
            env.m.geom_condim[ids] = 6
            env.m.geom_friction[ids, 2] = env.ball_radius * np.tan(np.radians(drag))
            for name, raw in profiles.items():
                q = np.tile(pose, (len(raw), 1))
                q[:, [4, 3]] += (raw - launch_raw) * DEG
                ts, path, edge = prescribed_motion(
                    env,
                    elapsed,
                    np.stack([follower_angles(r) for r in q]),
                    (initial + center) / 1000,
                    tray_grade(q[0]),
                    rolling_velocity=velocity / 1000,
                )
                if edge is not None or ts[-1] < elapsed[-1]:
                    raise ValueError("Replay ended before the comparison frame")
                final = (
                    1000 * np.array([np.interp(elapsed[-1], ts, col) for col in path.T])
                    - center
                )
                if name == "measured":
                    reference = final
                paired = actual_xy + final - reference
                rows.append(
                    {
                        "drag_deg": drag,
                        "trajectory": name,
                        "simulated_final_mm": final.tolist(),
                        "paired_final_mm": paired.tolist(),
                        "paired_radius_mm": float(np.linalg.norm(paired)),
                    }
                )
    finally:
        env.close()
    return {
        "branch_s": float(t[branch]),
        "end_exposure_s": float(end),
        "history_frames": int(history.sum()),
        "initial_mm": initial.tolist(),
        "initial_velocity_mm_s": velocity.tolist(),
        "launch_at_branch_counts": measured[0].tolist(),
        "actual_final_mm": actual_xy.tolist(),
        "cases": rows,
        "assumptions": "Same initial state and rolling velocity for all paths. Measured wrist angles are prescribed. "
        "Keep-pitch holds its measured value at restart. Empty roll excursions are translated to this wrist "
        "starting angle. Historical pitch returns start at 2344 with a different preload history. The new curves hold 2346 until the measured pitch exceeds it. Independent wrist curves have not been executed together. Paired endpoints retain the original model residual, which can change if sticking "
        "or contact changes. These are short counterfactuals, not full closed-loop trials.",
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, allow_nan=False))
