"""Check a causal rebound signal and screen one bounded roll correction on the latest real path."""

import itertools
import json

import numpy as np

from direct_return_screen import DEG, ROOT, tray_grade
from intermediate_roll import parameter_grid, simulate_readback
from kinematic_replay import prescribed_motion
from rolling_horizon import forecasts
from sim.env import BalanceEnv, follower_angles

SOURCE = "nov30-middle-visual-real"


def rebound_check(name, env, center, key):
    rows = forecasts(name, env)
    with np.load(ROOT / (name + ".npz")) as z:
        active = ~np.isin(z["phase"], ["baseline", "observe"])
        ticks = z["host_s"][active] - z["action_start_host_s"]
        xy = z["xy_mm"][active] - center
    consecutive = 0
    signal = None
    for row in rows:
        now = row["receipt_s"]
        current = xy[np.argmin(abs(ticks - now))]
        pred = np.asarray(row[key]) - center
        # Check only a right-side ball that has already entered the target disk.
        leaving = (
            np.linalg.norm(current) <= 6 and pred[0] > 6 and pred[0] - current[0] > 1
        )
        consecutive = consecutive + 1 if leaving else 0
        if consecutive == 2:
            signal = dict(
                receipt_s=now,
                current_mm=current.tolist(),
                predicted_mm=pred.tolist(),
                observed_future_mm=(np.asarray(row["observed_mm"]) - center).tolist(),
            )
            break
    errors = [np.asarray(r[key]) - r["observed_mm"] for r in rows]
    return dict(
        signal=signal,
        frames=len(rows),
        rmse_mm=float(np.mean(np.sum(np.square(errors), axis=1)) ** 0.5),
    )


def fit_joined_roll():
    grid = parameter_grid()
    losses = []
    with np.load(ROOT / "nov30-middle-visual-empty.npz") as z:
        for i in np.unique(z["sequence"]):
            take = z["sequence"] == i
            raw = z["present"][take]
            pred = simulate_readback(z["t"][take], z["goal"][take], raw[0], grid)
            losses.append(np.mean((pred - raw[:, None]) ** 2, axis=0))
    mean = np.mean(losses, axis=0)
    best = np.argmin(mean)
    return grid[:, best], float(np.sqrt(mean[best]))


def run():
    with np.load(ROOT / "nov30-short-boost-real.npz") as z:
        center = np.median(z["xy_mm"][z["phase"] == "baseline"], axis=0)
    frozen = json.loads((ROOT / "nov30-rolling-horizon.json").read_text())
    key = "bench_" + str(frozen["selected_resistance_deg"])
    env = BalanceEnv(tray="fan", wrist_model="my_follower", measured_mount=True)
    try:
        checks = {
            name: rebound_check(name, env, center, key)
            for name in (
                "nov30-direct-extended-real",
                "nov30-countergrade-real",
                "nov30-middle-real",
                SOURCE,
            )
        }
        trigger = checks[SOURCE]["signal"]["receipt_s"]
        with np.load(ROOT / (SOURCE + ".npz")) as z:
            active = ~np.isin(z["phase"], ["baseline", "observe"])
            start = z["action_start_host_s"]
            t = z["host_s"][active] - start
            ft = z["frame_host_s"][active] - start - 0.04
            xy = z["xy_mm"][active]
            fresh = np.r_[True, np.diff(ft) > 0] & np.isfinite(xy).all(axis=1)
            past = fresh & (t <= trigger)
            past &= ft >= ft[past][-1] - 0.30
            vel = np.polyfit(ft[past] - ft[past][-1], xy[past], 1)[0]
            initial = xy[past][-1] + vel * (trigger - ft[past][-1])
            grid = np.linspace(
                trigger,
                ft[fresh][-1],
                int(np.ceil((ft[fresh][-1] - trigger) * 120)) + 1,
            )
            observed = (
                np.column_stack(
                    [np.interp(grid, ft[fresh], col[fresh]) for col in xy.T]
                )
                - center
            )
            pose = np.tile(z["launch_q_deg"], (len(grid), 1))
            raw = z["present"][active]
            for axis, field in ((4, "present"), (3, "pitch_present")):
                counts = z[field][active]
                pose[:, axis] += DEG * (np.interp(grid, t, counts) - counts[0])
            original = z["goal"][active]
        motor = np.array(
            json.loads((ROOT / "nov30-intermediate-roll.json").read_text())[
                "best_parameters"
            ]
        )
        previous_reference = simulate_readback(t, original, raw[0], motor)
        motor, empty_rmse = fit_joined_roll()
        reference = simulate_readback(t, original, raw[0], motor)
        profiles = {}
        for cap, duration in itertools.product((2100, 2103, 2106), (0.25, 0.40, 0.55)):
            goals = original.copy()
            for i in np.flatnonzero(t > trigger):
                desired = cap if t[i - 1] - trigger < duration else 2093
                goals[i] = goals[i - 1] + np.clip(desired - goals[i - 1], -2, 2)
            estimate = simulate_readback(t, goals, raw[0], motor)
            profiles[(cap, duration)] = np.interp(grid, t, estimate - reference)
        ids = [env.ball_geom, *env.contact_geoms]
        env.m.geom_condim[ids] = 6
        cases = []
        for drag in (0.0, 0.6268, 0.9564):
            env.m.geom_friction[ids, 2] = env.ball_radius * np.tan(np.radians(drag))
            for (cap, duration), delta in [
                ((0, 0.0), np.zeros_like(grid)),
                *profiles.items(),
            ]:
                angles = pose.copy()
                angles[:, 4] += delta * DEG
                ts, path, edge = prescribed_motion(
                    env,
                    grid - trigger,
                    np.stack([follower_angles(q) for q in angles]),
                    initial / 1000,
                    tray_grade(angles[0]),
                    rolling_velocity=vel / 1000,
                )
                if edge is not None:
                    raise ValueError("Screen crossed fan boundary")
                pred = 1000 * np.column_stack(
                    [np.interp(grid - trigger, ts, col) for col in path.T]
                )
                if not cap:
                    baseline = pred
                    continue
                result = observed + pred - baseline
                tail = grid >= grid[-1] - 0.20
                v = np.polyfit(grid[tail] - grid[-1], result[tail], 1)[0]
                cases.append(
                    dict(
                        cap=cap,
                        duration_s=duration,
                        drag_deg=drag,
                        end_xy_mm=result[-1].tolist(),
                        end_radius_mm=float(np.linalg.norm(result[-1])),
                        end_speed_mm_s=float(np.linalg.norm(v)),
                    )
                )
    finally:
        env.close()
    return dict(
        receipt_checks=checks,
        end_exposure_s=float(grid[-1]),
        actual_end_mm=observed[-1].tolist(),
        empty_fit_parameters=motor.tolist(),
        empty_training_rmse_counts=empty_rmse,
        original_motor_heldout_rmse_counts=float(
            np.mean((previous_reference - raw) ** 2) ** 0.5
        ),
        actuator_reference_rmse_counts=float(np.mean((reference - raw) ** 2) ** 0.5),
        cases=cases,
        assumptions="Post-hoc diagnostic on four independent right releases. Frozen MuJoCo resistance and "
        "empty-tray templates. Two successive forecasts leaving the 6 mm disk to the right while still inside. "
        "On the rebound release, keep the measured ball path and pitch response, and add the simulated "
        "difference from a bounded one-time roll command. Matched initial velocity and 40 ms assumed "
        "camera latency. No feedback after this additional pulse. Scores end at the recorded guard, not 10.4 s.",
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
