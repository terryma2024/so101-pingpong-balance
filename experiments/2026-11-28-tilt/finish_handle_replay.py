"""Replay the handle drift with an earlier within-range pitch response after roll capture."""

import json
import numpy as np

from continuous_wrist_catch import settings
from kinematic_replay import prescribed_motion
from rolling_bias_transfer import DEG, ROOT, tray_grade
from servo_brake_transfer import step
from sim.env import BalanceEnv, follower_angles


def pitch_response(times, hold, initial, command_at, trigger, duration, motor):
    """Take up part of the measured preload and release after a bounded positive pulse."""
    raw = plateau = float(initial)
    goal = int(hold)
    values = []
    moved = False
    returned = False
    for i, now in enumerate(times):
        values.append(raw)
        if now < command_at:
            target = hold
        elif now < trigger:
            target = initial - 5
        elif now < trigger + duration:
            target = initial + 2
        else:
            moved |= raw >= initial + 1
            returned |= raw <= initial + 1
            target = initial - 37 if moved and not returned else hold
        goal += int(np.clip(target - goal, -2, 2))
        if i + 1 < len(times):
            raw, plateau = step(raw, plateau, goal, times[i + 1] - now, motor)
    return np.array(values)


def evaluate(bench=()):
    with np.load(ROOT / "nov30-finish-real.npz") as z:
        origin = z["action_start_host_s"]
        t = z["host_s"] - origin
        ft = z["frame_host_s"] - origin - 0.04
        phase = z["phase"]
        active = ~np.isin(phase, ["baseline", "observe"])
        fresh = np.r_[True, np.diff(ft) > 0] & np.isfinite(z["xy_mm"]).all(axis=1)
        center = np.array(
            json.loads((ROOT / "nov30-finish-real.json").read_text())["center_mm"]
        )
        xy = z["xy_mm"] - center
        ij = np.flatnonzero(active & (phase == "capture"))
        begin = ij[0]
        # Two current, distinct wrist frames toward the handle beyond the center.
        count = 0
        for j in ij[fresh[ij]]:
            count = count + 1 if xy[j, 1] <= -0.5 else 0
            if count >= 2:
                break
        if count < 2:
            raise ValueError("No confirmed handle drift in this release")
        trigger = t[j]
        launch_q = z["launch_q_deg"]
        launch_raw = z["launch_roll_pitch_counts"]
        encoder = np.column_stack((z["present"], z["pitch_present"]))
        base_pitch_goal = z["pitch_goal"][begin]
        live_t = t[active]
        exposure_t = ft[fresh & active]
        observations = xy[fresh & active]
        history = active & fresh & (t <= t[begin]) & (ft > ft[begin] - 0.31)
        v = np.polyfit(ft[history] - ft[begin], xy[history], 1)[0]
        initial = xy[begin] + (t[begin] - ft[begin]) * v
        received = t[begin]
        # Compare only while the recorded roll-capture phase is still active.
        end = t[ij[-1]] + 1 / 120
        times = np.arange(received, end, 1 / 120)
        actual = np.column_stack(
            [np.interp(times, live_t, col[active]) for col in encoder.T]
        )
        truth = np.column_stack(
            [np.interp(times, exposure_t, col) for col in observations.T]
        )
    _, motors = settings()
    profiles = [("original", False, 0.0, actual[:, 0], actual[:, 1])]
    ticks = live_t[(live_t >= received) & (live_t <= end)]
    for preload in (False, True):
        for duration in (0.55, 0.80, 1.05):
            model = pitch_response(
                ticks,
                base_pitch_goal,
                launch_raw[1],
                received if preload else trigger,
                trigger,
                duration,
                motors[1],
            )
            profiles.append(
                (
                    "servo_model",
                    preload,
                    duration,
                    actual[:, 0],
                    np.interp(times, ticks, model),
                )
            )
    for name in bench:
        with np.load(ROOT / name) as z:
            if z["t"][0] > received or z["t"][-1] < end:
                raise ValueError(
                    "Pitch bench does not cover the measured capture interval"
                )
            pitch = launch_raw[1] + np.interp(
                times, z["t"], z["encoder"][:, 1] - z["start"][1]
            )
            roll = actual[:, 0]
            if bool(z.get("paired_roll", False)):
                measured = np.interp(times, z["t"], z["encoder"][:, 0])
                roll = roll[0] + measured - measured[0]
        profiles.append((name, True, 0.55, roll, pitch))
    env = BalanceEnv(tray="fan", wrist_model="my_follower", measured_mount=True)
    rows = []
    try:
        for drag in (0.0, 0.6268, 0.9564):
            ids = [env.ball_geom, *env.contact_geoms]
            env.m.geom_condim[ids] = 6
            env.m.geom_friction[ids, 2] = env.ball_radius * np.tan(np.radians(drag))
            for label, preload, duration, roll, pitch in profiles:
                pose = np.tile(launch_q, (len(times), 1))
                pose[:, 4] += (roll - launch_raw[0]) * DEG
                pose[:, 3] += (pitch - launch_raw[1]) * DEG
                st, path, edge = prescribed_motion(
                    env,
                    times - received,
                    np.stack([follower_angles(q) for q in pose]),
                    (initial + center) / 1000,
                    tray_grade(pose[0]),
                    rolling_velocity=v / 1000,
                )
                if edge is not None:
                    raise ValueError(
                        "Simulation reached the edge in the comparison window"
                    )
                pred = 1000 * np.column_stack(
                    [np.interp(times - received, st, col) for col in path.T]
                )
                if not duration:
                    original = pred
                    continue
                corrected = truth + pred - original
                checks = []
                for stop in (2.80, 3.10, times[-1]):
                    i = np.searchsorted(times, stop)
                    checks.append(
                        dict(
                            time_s=float(times[i]),
                            original_mm=truth[i].tolist(),
                            paired_mm=corrected[i].tolist(),
                            paired_radius_mm=float(np.linalg.norm(corrected[i])),
                        )
                    )
                rows.append(
                    dict(
                        source=label,
                        preload=preload,
                        duration_s=duration,
                        rolling_resistance_deg=drag,
                        max_pitch_delta_counts=float(max(pitch) - launch_raw[1]),
                        checks=checks,
                    )
                )
    finally:
        env.close()
    return dict(
        capture_s=float(received),
        trigger_s=float(trigger),
        initial_velocity_mm_s=v.tolist(),
        cases=rows,
        assumptions="Pair each MuJoCo variant with the measured two-axis trajectory at the same initial state. Keep observed disturbances, retaining recorded roll for pitch-only variants. For the paired empty run replace both encoder excursions, matching the roll at the branch. The higher pitch target is launch +2 counts, within this trial’s existing envelope. Future visual triggers, renewed rolling and settling depend on the changed motion and are not verified by this replay.",
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", nargs="*", default=[])
    print(json.dumps(evaluate(parser.parse_args().bench), indent=2, allow_nan=False))
