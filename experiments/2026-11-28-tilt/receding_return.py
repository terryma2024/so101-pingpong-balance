"""Simulate visual two-wrist braking with measured camera timing and direction-dependent wrist play."""

import itertools
import json

import numpy as np
from direct_return_screen import DEG, ROOT, tray_grade
from intermediate_release import HOLDOUT, load_roll, paths
from right_return_score import score as observed_score
from rolling_bias_transfer import DT, GAIN, score
from servo_brake_transfer import step

HZ = 30
ROLL_GOALS = (2076, 2082, 2093, 2106)
HOLD = np.array([2093, 2319])


def read(name):
    return json.loads((ROOT / name).read_text())


def advance(state, target, start, neutral_grade, contact, motors):
    """One command/read interval, with four 120 Hz contact steps."""
    enc, plateau, last_goal, pos, vel = state
    cmd = last_goal + np.clip(target - last_goal, -2, 2)
    axes = [
        step(enc[..., i], plateau[..., i], cmd[..., i], 1 / HZ, motor)
        for i, motor in enumerate(motors)
    ]
    end, rest = (np.stack(values, axis=-1) for values in zip(*axes, strict=True))
    pos, vel = ball_interval(pos, vel, enc, end, start, neutral_grade, contact)
    return end, rest, cmd, pos, vel


def ball_interval(pos, vel, enc, end, start, neutral_grade, contact):
    threshold, drag, bx, by = np.asarray(contact).T
    for frac in (0.125, 0.375, 0.625, 0.875):
        grade = neutral_grade + DEG * (enc + frac * (end - enc) - start) * [1, -1]
        free = vel - GAIN * DT * (grade + np.stack((bx, by), axis=-1))
        factor = np.maximum(
            0.0, 1 - GAIN * DT * drag / np.maximum(1e-10, np.linalg.norm(free, axis=-1))
        )
        next_v = free * factor[..., None]
        stuck = (np.linalg.norm(vel, axis=-1) < 0.02) & (
            np.linalg.norm(grade, axis=-1) <= threshold
        )
        next_v = np.where(stuck[..., None], 0.0, next_v)
        pos = pos + DT * (vel + next_v) / 2
        vel = next_v
    return pos, vel


def camera_trace(name):
    with np.load(ROOT / (name + ".npz")) as z:
        active = ~np.isin(z["phase"], ["observe", "baseline"])
        noise = z["xy_mm"][active]
        exposure = z["frame_host_s"][active] - z["action_start_host_s"] - 0.04
        return exposure, noise - np.median(noise, axis=0)


def observe(i, actual_history, camera, samples):
    exposure, noise = camera
    stamp = exposure[i]
    if not samples or stamp > samples[-1][0]:
        index = np.clip(stamp * HZ, 0, i)
        left = int(index)
        fraction = index - left
        xy = (
            (1 - fraction) * actual_history[left]
            + fraction * actual_history[min(left + 1, i)]
            + noise[i]
        )
        samples.append((stamp, xy))
        samples[:] = [(t, p) for t, p in samples if t >= stamp - 0.25]
    ts = np.array([t for t, _ in samples])
    points = np.array([p for _, p in samples])
    v = np.zeros(2)
    if len(ts) >= 3 and np.ptp(ts) >= 0.12 and np.ptp(points, axis=0).max() > 0.65:
        v = np.polyfit(ts - ts[-1], points, 1)[0]
    return points[-1] + (i / HZ - stamp) * v, v


def actions(pitch):
    pairs = list(itertools.product(ROLL_GOALS, (pitch - 37, HOLD[1], pitch + 2)))
    profiles = np.array([[*a, *b, k] for a in pairs for b in pairs for k in (4, 8, 12)])
    return profiles


def command(state, pos, vel, start, grade, model, motors, profiles, horizon, damping):
    enc, _, goal, _, _ = state
    # Initialize from only the readback and issued setpoint, without access to
    # the simulator's hidden servo plateau or to its true ball velocity.
    current = tuple(
        np.broadcast_to(v, (len(profiles), 2))
        for v in (np.rint(enc), np.rint(enc), goal, pos, vel)
    )
    peak = np.zeros(len(profiles))
    for k in range(horizon):
        target = np.where(
            (k < profiles[:, 4])[:, None], profiles[:, :2], profiles[:, 2:4]
        )
        current = advance(current, target, start, grade, model, motors)
        peak = np.maximum(peak, np.linalg.norm(current[3], axis=1))
    error = np.sum(current[3] ** 2, axis=1) + damping * np.sum(current[4] ** 2, axis=1)
    error += (
        0.04 * np.sum((current[0] - start) ** 2, axis=1)
        + 3 * np.maximum(peak - 13, 0) ** 2
    )
    error += 0.001 * np.sum((profiles[:, :2] - goal) ** 2, axis=1)
    return profiles[np.argmin(error), :2]


class ContactObserver:
    """Propagate possible ball trajectories using past readbacks and score fresh images."""

    def __init__(self, xy0, start, grade, nominal, fits):
        offsets = (0.0, -2 * DEG, 2 * DEG)
        alternatives = [
            p + [0.0, 0.0, x, y]
            for p in fits
            for x, y in itertools.product(offsets, repeat=2)
        ]
        self.models = np.array([nominal, *alternatives])
        self.start, self.grade = start, grade
        self.pos = np.tile(xy0, (len(self.models), 1))
        self.vel = np.zeros_like(self.pos)
        self.history = [self.pos]
        self.loss = np.zeros(len(self.pos))
        self.last_stamp = -np.inf

    def advance(self, previous, latest):
        self.pos, self.vel = ball_interval(
            self.pos,
            self.vel,
            np.rint(previous),
            np.rint(latest),
            self.start,
            self.grade,
            self.models,
        )
        self.history.append(self.pos)

    def estimate(self, stamp, measured):
        index = np.clip(stamp * HZ, 0, len(self.history) - 1)
        i = int(index)
        predicted = self.history[i] + (index - i) * (
            self.history[min(i + 1, len(self.history) - 1)] - self.history[i]
        )
        residual = measured - predicted
        if stamp > self.last_stamp:
            self.loss = 0.85 * self.loss + np.sum(residual**2, axis=1)
            self.last_stamp = stamp
        best = self.loss.argmin()
        return self.pos[best] + residual[best], self.vel[best], self.models[best]


def rollout(
    start,
    grade,
    xy0,
    plant,
    model,
    motors,
    camera,
    center,
    horizon,
    damping,
    fits=None,
    *,
    true_state=False,
):
    state = (start.copy(), start.copy(), HOLD.copy(), xy0.copy(), np.zeros(2))
    profiles = actions(start[1])
    hist = []
    samples = []
    speeds = []
    observation_log = []
    encoder_log = []
    observer = (
        ContactObserver(xy0, start, grade, model, fits) if fits is not None else None
    )
    first_three = None
    for i in range(312):
        hist.append(state[3].copy())
        xy, v = observe(i, hist, camera, samples)
        observation_log.append(samples[-1][1] + center)
        encoder_log.append(round(state[0][0]))
        if np.linalg.norm(observation_log[-1]) >= 20:
            reason = "camera_position"
            break
        predictive_model = model
        if observer is not None:
            xy, v, predictive_model = observer.estimate(*samples[-1])
        if true_state:
            xy, v = state[3:]
        if i % 3 == 0:
            target = command(
                state,
                xy,
                v,
                start,
                grade,
                predictive_model,
                motors,
                profiles,
                horizon,
                damping,
            )
        old_enc = state[0]
        state = advance(state, target, start, grade, plant, motors)
        enc, _, _, pos, vel = state
        if observer is not None:
            observer.advance(old_enc, enc)
        speeds.append(np.linalg.norm(vel))
        if first_three is None and xy0[0] - pos[0] >= 3:
            first_three = (i + 1) / HZ
        if np.linalg.norm(pos + center) >= 20:
            reason = "position"
            break
        if not 2078 <= enc[0] <= 2104 or abs(enc[1] - start[1]) > 12:
            reason = "encoder"
            break
    else:
        reason = "time"
    trajectory = np.array([*hist, state[3]])
    tail = trajectory[252:]
    full = reason == "time"
    r = float(np.linalg.norm(tail, axis=1).max()) if full else None
    v = float(max(speeds[251:])) if full else None
    monitor = observed_score(
        {
            "frame_host_s": np.r_[-1.0, camera[0][: len(observation_log)] + 0.04],
            "host_s": np.r_[-1.0, np.arange(len(observation_log)) / HZ],
            "xy_mm": np.vstack([xy0 + center, observation_log]),
            "phase": np.array(["baseline"] + ["control"] * len(observation_log)),
            "present": np.r_[start[0], encoder_log],
            "reason": reason,
        },
        0,
        center,
    )
    return {
        "end_s": len(speeds) / HZ,
        "reason": reason,
        "tail_radius_mm": r,
        "tail_speed_mm_s": v,
        "first_left_3mm_s": first_three,
        "last_xy_mm": state[3].tolist(),
        "camera_tail_radius_mm": monitor["tail_peak_radius_mm"],
        "camera_tail_speed_mm_s": monitor["tail_peak_speed_mm_s"],
        "success": bool(
            full and first_three is not None and r <= 6 and v < 3 and monitor["success"]
        ),
    }


def recorded_forecasts(source, nominal, fits, comparisons):
    """Compare on the exact independent camera frames of the earlier horizon check."""
    with np.load(ROOT / (source + ".npz")) as z:
        active = ~np.isin(z["phase"], ["baseline", "observe"])
        t = z["host_s"][active] - z["action_start_host_s"]
        exposure = z["frame_host_s"][active] - z["action_start_host_s"] - 0.04
        enc = np.c_[z["present"][active], z["pitch_present"][active]]
        xy = z["xy_mm"][active]
        baseline = np.median(z["xy_mm"][z["phase"] == "baseline"], axis=0)
        pose = z["launch_q_deg"] if "launch_q_deg" in z else z["matched_empty_q_deg"]
        grade = tray_grade(pose)
    observer = ContactObserver(baseline, enc[0], grade, nominal, fits)
    rows = []
    schedule = {np.argmin(abs(t - r["receipt_s"])): r for r in comparisons}
    for i, tick in enumerate(t):
        if i:
            observer.advance(enc[i - 1], enc[i])
        if not np.isfinite(xy[i]).all():
            continue
        pos, vel, param = observer.estimate(exposure[i], xy[i])
        if i not in schedule:
            continue
        comparison = schedule[i]
        future_time = exposure[i] + comparison["horizon_s"]
        # No future wrist or image samples enter the forecast. Interpolate at
        # the evaluation exposure between the last two predicted motor ticks.
        forecast_times = [i / HZ]
        predicted = [pos.copy()]
        while forecast_times[-1] < future_time:
            pos, vel = ball_interval(pos, vel, enc[i], enc[i], enc[0], grade, param)
            predicted.append(pos.copy())
            forecast_times.append(forecast_times[-1] + 1 / HZ)
        xyhat = [
            np.interp(future_time, forecast_times, axis)
            for axis in np.array(predicted).T
        ]
        rows.append(
            {
                "receipt_s": float(tick),
                "predicted_mm": xyhat,
                "observed_mm": comparison["observed_mm"],
                "selected_contact": param.tolist(),
            }
        )
    errors = np.array([np.array(r["predicted_mm"]) - r["observed_mm"] for r in rows])
    return {
        "frames": len(rows),
        "rmse_mm": float(np.mean(np.sum(errors**2, axis=1)) ** 0.5),
        "forecasts": rows,
    }


def paired_parameters():
    t, a, ft, xy = load_roll(HOLDOUT)
    params = np.array(
        list(
            itertools.product(
                np.arange(0.60, 1.151, 0.05),
                (0.0, 0.15, 0.30, 0.6268, 0.9564),
                np.arange(-6, 7) / 5,
                np.arange(-6, 7) / 5,
            )
        )
    )
    error, _ = score(t, paths(t, a, params), ft, xy)
    i = error.argmin()
    return params[i], float(error[i])


def run():
    fit = read("nov30-intermediate-release.json")
    model = np.array(fit["best_parameters"])
    motors = [
        np.array(read("nov30-intermediate-roll.json")["best_parameters"]),
        np.array(read("servo-brake-transfer.json")["pitch"]["parameter"]),
    ]
    with np.load(ROOT / "nov30-countergrade-empty.npz") as z:
        start = np.array([z["present"][0], z["pitch_present"][0]])
        grade = tray_grade(z["start_pose"][0])
    with np.load(ROOT / "nov30-short-boost-real.npz") as z:
        center = np.median(z["xy_mm"][z["phase"] == "baseline"], axis=0)
    camera = camera_trace("nov30-direct-right-real")
    fit_cases = np.array(fit["near_fit_parameters"])
    right = np.array([9.0, 0.0])
    scored = []
    for horizon, damping, bank in itertools.product(
        (18, 24, 30), (0.06, 0.12, 0.18), (False, True)
    ):
        outcomes = [
            rollout(
                start,
                grade,
                right,
                p,
                model,
                motors,
                camera,
                center,
                horizon,
                damping,
                fit_cases if bank else None,
            )
            for p in fit_cases
        ]
        scored.append(
            {
                "horizon_ticks": horizon,
                "damping": damping,
                "cases": outcomes,
                "contact_observer": bank,
            }
        )

    def rank(row):
        cases = row["cases"]
        return (
            -sum(r["success"] for r in cases),
            -sum(r["reason"] == "time" for r in cases),
            sum(np.linalg.norm(r["last_xy_mm"]) for r in cases),
        )

    chosen = min(scored, key=rank)
    held, error = paired_parameters()
    other_camera = camera_trace("nov30-right-return-real")
    checks = []
    for plant, plant_source in ((model, "single_roll"), (held, "paired")):
        for x, y in ((7.0, -2.0), (9.0, 0.0), (11.0, 2.0)):
            row = rollout(
                start,
                grade,
                np.array([x, y]),
                plant,
                model,
                motors,
                other_camera,
                center,
                chosen["horizon_ticks"],
                chosen["damping"],
                fit_cases if chosen["contact_observer"] else None,
            )
            checks.append({"plant": plant_source, "start_mm": [x, y], **row})
    oracle = []
    for true_state in (False, True):
        for x, y in ((7.0, -2.0), (9.0, 0.0), (11.0, 2.0)):
            result = rollout(
                start,
                grade,
                np.array([x, y]),
                held,
                held,
                motors,
                other_camera,
                center,
                chosen["horizon_ticks"],
                chosen["damping"],
                None if true_state else [],
                true_state=true_state,
            )
            oracle.append({"true_state": true_state, "start_mm": [x, y], **result})
    previous = read("nov30-rolling-horizon.json")
    comparisons = {
        source: recorded_forecasts(source, model, fit_cases, rows)
        for source, rows in previous["trials"].items()
    }
    return {
        "assumptions": "30 Hz motor updates, two encoder counts per command, estimated exposure 40 ms before receipt. Replan every three ticks from observed ball position and velocity. Simulated contact and actuator states use four 120 Hz contact substeps. Forecast uses only a rounded motor readback, the currently applied goal and the single-roll contact fit. Apply both true-state and simulated camera guards and terminal scoring. The transfer panel freezes the observer trained on the single-roll releases. The separate known-contact diagnostic gives the planner the fitted paired contact, then also the true simulated state. Cases are deterministic model checks, not real placements.",
        "camera_fit": "nov30-direct-right-real",
        "camera_check": "nov30-right-return-real",
        "paired_contact": held.tolist(),
        "paired_replay_fit_rmse_mm": error,
        "selected": {
            "horizon_ticks": chosen["horizon_ticks"],
            "damping": chosen["damping"],
            "contact_observer": chosen["contact_observer"],
        },
        "recorded_short_horizon": comparisons,
        "fit_grid": scored,
        "transfer": checks,
        "paired_known_contact": oracle,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
