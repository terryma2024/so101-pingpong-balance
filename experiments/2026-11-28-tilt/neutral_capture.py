"""Test returning the wrists to the measured level pose at first entry into the target disk."""

import itertools
import json
import numpy as np

from sim.fan_tray import BALL_STOP_RADIUS_MM
from continuous_wrist_catch import RollingState, neutral_target
from intermediate_roll import parameter_grid, simulate_readback
from rolling_bias_transfer import ROOT, ball_interval, tray_grade
from servo_brake_transfer import step


def evaluate():
    labels = ("nov30-continuous-hil", "nov30-continuous-restart-hil")
    motor = json.loads((ROOT / "nov30-rebound-screen.json").read_text())[
        "empty_fit_parameters"
    ]
    pitch = json.loads((ROOT / "servo-brake-transfer.json").read_text())["pitch"][
        "parameter"
    ]
    g = parameter_grid()
    with np.load(ROOT / (labels[0] + ".npz")) as z:
        enc = z["encoder"][:, 0]
        fits = simulate_readback(z["t"], z["goal"][:, 0], enc[0], g)
        errors = np.mean((fits - enc[:, None]) ** 2, axis=0) ** 0.5
        best = g[:, np.argmin(errors)]
    results = []
    for label in labels:
        with np.load(ROOT / (label + ".npz")) as z:
            start, hold = z["start"], z["hold"]
            t = z["t"]
            enc = z["encoder"]
            goal = z["goal"]
            seen = z["seen_mm"]
            grade = tray_grade(z["launch_q_deg"])
            actual = z["true_mm"]
            velocity = z["velocity_mm_s"]
            ft = z["frame_s"]
            contact = z["contact"]
        observer = RollingState(seen[0], start)
        states = [
            observer.update(now, frame - 0.04, xy, raw)
            for now, frame, xy, raw in zip(t, ft, seen, enc, strict=True)
        ]
        # Separate fixed, deployable triggers to assess how much waiting changes the stopping location.
        for threshold in (5.0, 5.5, 6.0, 6.5, 7.0):
            fresh = np.r_[True, np.diff(ft) > 0]
            ids = np.flatnonzero(fresh & (np.linalg.norm(seen, axis=1) <= threshold))
            if not len(ids):
                continue
            i = ids[0]
            for (name, m), offset in itertools.product(
                (("joined", motor), ("first_hil", best)), (0, 1, 2, 3, 4)
            ):
                shift = np.array([offset, 0])
                pos = actual[i].copy()
                v = velocity[i].copy()
                encoder = enc[i].astype(float)
                plateau = encoder.copy()
                cmd = goal[i].copy()
                tail = []
                reason = "time"
                for k in range(int(np.ceil((10.4 - t[i]) * 30))):
                    target = neutral_target(
                        np.rint(encoder), start + shift, hold + shift
                    )
                    cmd = cmd + np.clip(target - cmd, -2, 2)
                    new, plateau = np.array(
                        [
                            step(encoder[j], plateau[j], cmd[j], 1 / 30, pars)
                            for j, pars in enumerate((m, pitch))
                        ]
                    ).T
                    pos, v = ball_interval(pos, v, encoder, new, start, grade, contact)
                    encoder = new
                    if t[i] + (k + 1) / 30 >= 8.4:
                        tail.append([np.linalg.norm(pos), np.linalg.norm(v)])
                    if np.linalg.norm(pos) >= BALL_STOP_RADIUS_MM:
                        reason = "position"
                        break
                results.append(
                    dict(
                        source=label,
                        trigger_radius_mm=threshold,
                        receipt_s=float(t[i]),
                        observed_mm=seen[i].tolist(),
                        estimated_speed_mm_s=float(np.linalg.norm(states[i][1])),
                        true_speed_mm_s=float(np.linalg.norm(velocity[i])),
                        motor=name,
                        roll_offset_counts=offset,
                        reason=reason,
                        tail_max=np.max(tail, axis=0).tolist()
                        if tail and reason == "time"
                        else None,
                        end_xy_mm=pos.tolist(),
                        radius_mm=float(np.linalg.norm(pos)),
                        end_speed_mm_s=float(np.linalg.norm(v)),
                        final_encoder=encoder.tolist(),
                    )
                )
    with np.load(ROOT / (labels[1] + ".npz")) as z:
        y = z["encoder"][:, 0]
        checks = [
            float(
                np.mean(
                    (simulate_readback(z["t"], z["goal"][:, 0], y[0], pars) - y) ** 2
                )
                ** 0.5
            )
            for pars in (motor, best)
        ]
    return dict(
        holdout_motor_rmse_counts=checks,
        first_hil_motor=best.tolist(),
        cases=results,
        assumptions="Start at the first measured disk entry of each HIL replay with that run's virtual true ball "
        "state and real encoder/goal. Predict a bounded two-wrist return to the measured launch pose. "
        "Motor response is simulated after the branch. Endpoints measure capture feasibility and are not real-ball scores.",
    )


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, allow_nan=False))
