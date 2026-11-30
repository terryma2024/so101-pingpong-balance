"""Two-axis reduced hollow-shell simulation for screening the measured wrist commands."""

import json
from pathlib import Path

import numpy as np

from sim.fan_tray import BALL_STOP_RADIUS_MM

root = Path.cwd() / "experiments/2026-11-28-tilt"
unit = 360 / 4095
with np.load(root / "real_193447_dry.npz") as z:
    radius_trace = z["physical_zero_uw_cm"] * 10
    fresh = np.r_[True, np.diff(z["frame_s"]) > 0]
    scatter = radius_trace[fresh] - np.median(radius_trace[fresh], axis=0)
with np.load(root / "real_191859.npz") as z:
    frame = np.r_[True, np.diff(z["frame_s"]) > 0]


def batch(seed, kp, kd, mode, n=64, nominal=False, ki=0.0):
    rng = np.random.default_rng(seed)
    start = rng.uniform(-np.pi, np.pi, (n, 1))
    radius = rng.uniform(6, 15, (n, 1))
    pos = radius * np.concatenate((np.cos(start), np.sin(start)), axis=1)
    vel = rng.uniform(-6, 6, (n, 2))
    grade = rng.uniform(-0.32, 0.32, (n, 2))
    drag = rng.uniform(0.04, 0.30, (n, 1))
    # Launch goal minus measured level angle, in encoder counts.
    hold = np.stack((rng.integers(-7, 7, n), rng.integers(-16, -8, n)), axis=1)
    hi = np.tile([6.0, 27.0], (n, 1)) + rng.integers(-2, 3, (n, 2))
    lo = np.tile([-7.0, -2.0], (n, 1)) + rng.integers(-2, 3, (n, 2))
    if nominal:
        vel *= 0
        grade *= 0
        drag *= 0
        hold[:] = [-5, -11]
        hi[:] = [6, 27]
        lo[:] = [-7, -2]
    p_hist = np.tile(pos, (5, 1, 1))
    meas_age = rng.integers(1, 4, n)
    ids = np.arange(n)
    motor_gain = rng.uniform(0.55, 1.0, (n, 2))
    inertia = rng.uniform(0.65, 1.30, (n, 1))
    # measured motor q and command in counts relative to the initial encoder pose
    q = np.zeros_like(pos)
    goal = hold.copy().astype(float)
    wanted = goal.copy()
    prev_goal = goal.copy()
    estimated_v = np.zeros_like(pos)
    prev_obs = None
    last = 0
    pending = goal.copy()
    settled = q.copy()
    chosen_phase = rng.integers(0, len(scatter), n)
    last2 = []
    max_rad = np.linalg.norm(pos, axis=1)
    min_rad = max_rad.copy()
    avg = np.zeros(n)
    sign = np.array([1, -1])
    integral = np.zeros_like(pos)
    for i in range(312):
        if frame[i % len(frame)]:
            obs = p_hist[-1 - meas_age, ids] + scatter[(chosen_phase + i) % len(scatter)]
            if prev_obs is not None:
                estimated_v = 0.55 * estimated_v + 0.45 * (obs - prev_obs) / ((i - last) / 30)
            prev_obs = obs.copy()
            last = i
        if mode != "passive" and i > 4:
            if ki:
                integral = np.clip(integral + np.degrees(ki * obs / 1000 / 30), -0.45, 0.45)
            desired = (np.rad2deg(kp * obs / 1000 + kd * estimated_v / 1000) + integral) * sign / unit
            error = desired - np.round(q)
            if mode == "direct":
                wanted = hold + desired
            else:
                # Roll uses prior microstep thresholds; pitch uses the loaded play fit.
                roll = np.round(q[:, 0]) + np.sign(error[:, 0]) * np.maximum(
                    np.where(error[:, 0] > 0, 10, 11),
                    np.abs(error[:, 0]) + np.where(error[:, 0] > 0, 6, 8),
                )
                pitch = desired[:, 1] - np.where(error[:, 1] > 0, -2, 27)
                new = np.stack((roll, pitch), axis=1)
                wanted = np.where(np.abs(error) > 1.5, new, wanted)
                if mode == "roll-only":
                    wanted[:, 1] = hold[:, 1]
            wanted = np.clip(wanted, hold - 20, hold + 20)
            goal += np.clip(wanted - goal, -0.18 / unit, 0.18 / unit)
        target = np.floor(prev_goal + 1e-9)
        prev_goal = goal.copy()
        settled = np.where(target != pending, np.clip(q, target + lo, target + hi), settled)
        pending = target
        q += motor_gain * (settled - q)
        slope = np.deg2rad(grade + sign * q * unit)
        acc = -inertia * 5886 * np.sin(slope)
        norm = np.linalg.norm(vel, axis=1, keepdims=True)
        moving = norm > 0.3
        opposed = np.where(
            moving,
            vel / np.maximum(norm, 1e-6),
            acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-6),
        )
        resist = 5886 * np.sin(np.deg2rad(drag))
        acc -= opposed * np.minimum(
            resist, np.where(moving, norm * 30, np.linalg.norm(acc, axis=1, keepdims=True))
        )
        pos += vel / 30 + acc / (2 * 30**2)
        vel += acc / 30
        p_hist = np.roll(p_hist, -1, axis=0)
        p_hist[-1] = pos
        rad = np.linalg.norm(pos, axis=1)
        max_rad = np.maximum(max_rad, rad)
        min_rad = np.minimum(min_rad, rad)
        avg += np.minimum(rad, 50)
        if i >= 252:
            last2.append(rad)
    tail = np.max(last2, axis=0)
    ok = max_rad < BALL_STOP_RADIUS_MM
    return {
        "mode": mode,
        "kp": kp,
        "kd": kd,
        "ki": ki,
        "n": n,
        "inside_20": int(sum(ok)),
        "last2_within_6": int(sum(ok & (tail < 6))),
        "median_clipped_radius_mm": float(np.median(avg / 312)),
    }


if __name__ == "__main__":
    rows = [
        batch(161, kp, kd, "wrist-pair", ki=ki)
        for kp in [0.35, 0.5, 0.7, 1.0]
        for kd in [0.25, 0.40, 0.55, 0.75]
        for ki in [0.0, 0.10, 0.25, 0.5]
    ]
    rows.sort(key=lambda r: (-r["last2_within_6"], -r["inside_20"], r["median_clipped_radius_mm"]))
    print(rows[:3], flush=True)
    kp, kd = rows[0]["kp"], rows[0]["kd"]
    test = [
        batch(9127, kp, kd, m, 96, ki=rows[0]["ki"] if m == "wrist-pair" else 0.0)
        for m in ("passive", "direct", "roll-only", "wrist-pair")
    ]
    print(test)
    (root / "two-wrist-screen.json").write_text(
        json.dumps({"fit_seed": 161, "holdout_seed": 9127, "fit": rows, "holdout": test}, indent=2)
        + "\n"
    )
