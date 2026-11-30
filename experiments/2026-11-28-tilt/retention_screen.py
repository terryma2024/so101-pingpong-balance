"""Compare passive hold and velocity feedback on matched ball-retention scenarios."""

import json

import numpy as np

from continuous_wrist_catch import settings
from rolling_bias_transfer import ROOT, tray_grade
from sim.fan_tray import BALL_STOP_RADIUS_MM, edge_radius


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def brake_target(samples, start, enc, goal, started, startup_delay):
    """Compute a braking target for one or more tracks with fresh velocity estimates."""
    ts = np.array([s[0] for s in samples])
    dt = ts - ts.mean()
    speed = np.tensordot(dt, np.stack([s[1] for s in samples]), axes=(0, 0)) / (dt @ dt)
    projected = samples[-1][1] + .40 * speed
    # Use direction-dependent motor take-up only on sustained motion.
    desired = start + np.clip((speed * .18 + projected * .075) * [1, -1], -9, 9)
    error = desired - np.rint(enc)
    up, down = [11, 3], [14, 32]
    moving = (np.linalg.norm(speed, axis=-1) > 5.)[..., None]
    attainable = np.linalg.norm(samples[-1][1] + startup_delay * speed, axis=-1) < BALL_STOP_RADIUS_MM
    started = started | (moving[..., 0] & attainable)
    moving &= started[..., None]
    request = np.where(error >= 1.5, np.rint(enc) + up,
                       np.where(error <= -1.5, np.rint(enc) - down, goal))
    target = np.where(moving, np.clip(request, [2076, 2314], [2106, 2354]), goal)
    return target, started


def contact_fits():
    fits = {name: fit["contact"] for name, fit in read("nov30-continuous-catch")["fitted"].items()}
    fits["nov30-finish-real"] = read("nov30-handle-transfer")["fitted"]["contact"]
    fits["nov30-paired-hold-real"] = read("nov30-paired-hold-real")["fit_on_this_release"]["contact"]
    return fits


def launches():
    first = read("center-brake-push")["rightward_free_roll_fit"]
    other = read("advanced-preload-push")
    faster = np.array(other["free_displacement_right_tip_mm"]) / np.ptp(other["observed_time_from_enter_s"])
    return {
        "rest": ([0., 0.], [0., 0.]),
        "observed_right": (first["first_mm"], first["initial_velocity_mm_s"]),
        "observed_diagonal": (other["first_xy_mm"], faster),
        "mirrored_right": (-np.array(first["first_mm"]), -np.array(first["initial_velocity_mm_s"])),
    }


def evaluate(horizon=60., *, startup_delay=.37):
    from receding_return import advance, camera_trace

    _, motors = settings()
    fits = contact_fits()
    scenarios = launches()
    with np.load(ROOT / "nov30-counter-dwell-hil.npz") as z:
        start, hold = z["hold-repeat_start"], z["hold-repeat_hold"]
        grade = tray_grade(z["hold-repeat_launch_q_deg"])
    cases = [(launch, contact, active) for launch in scenarios for contact in fits for active in (False, True)]
    initial = np.array([scenarios[name][0] for name, _, _ in cases])
    velocity = np.array([scenarios[name][1] for name, _, _ in cases])
    contact = np.array([fits[name] for _, name, _ in cases])
    controlled = np.array([active for _, _, active in cases])
    n = len(cases)
    state = (np.tile(start, (n, 1)).astype(float), np.tile(start, (n, 1)).astype(float),
             np.tile(hold, (n, 1)), initial.copy(), velocity)
    first_guard, first_loss = np.full(n, np.nan), np.full(n, np.nan)
    trace, noise = camera_trace("nov30-right-return-real")
    # Repeat the recorded delays, exposure cadence and stationary-ball noise for all cases.
    with np.load(ROOT / "nov30-right-return-real.npz") as z:
        use = ~np.isin(z["phase"], ["observe", "baseline"])
        receive = z["host_s"][use] - z["action_start_host_s"]
    delay = receive - trace
    changed = np.r_[True, np.diff(trace) > 0]
    history = [initial.copy()]
    samples = []
    writes = np.zeros(n, dtype=int)
    started = np.zeros(n, dtype=bool)
    for tick in range(round(30 * horizon)):
        now = tick / 30
        idx = tick % len(trace)
        enc, _, goal, pos, _ = state
        if changed[idx]:
            exposure = max(0., now - delay[idx])
            j = min(tick, int(exposure * 30))
            xy = history[j] + (exposure*30-j) * (history[min(tick, j+1)] - history[j]) + noise[idx]
            samples.append((exposure, xy))
            samples = [s for s in samples if s[0] >= exposure - .24]
            crossing = (np.linalg.norm(xy, axis=1) >= BALL_STOP_RADIUS_MM) & np.isnan(first_guard)
            first_guard[crossing & np.isnan(first_loss)] = now
        target = goal.copy()
        if len(samples) >= 3 and samples[-1][0] - samples[0][0] >= .12:
            target, started = brake_target(samples, start, enc, goal, started, startup_delay)
        enabled = controlled & np.isnan(first_guard) & np.isnan(first_loss)
        target = np.where(enabled[:, None], target, goal)
        state = advance(state, target, start, grade, contact, motors)
        writes += np.any(state[2] != goal, axis=1)
        xy = state[3]
        history.append(xy.copy())
        radius = np.linalg.norm(xy, axis=1)
        # Same in-plane loss criterion as BalanceEnv for the 40 mm diameter ball.
        limit = np.array([1000*edge_radius(a)-10. for a in np.arctan2(xy[:, 1], xy[:, 0])])
        first_loss[(radius > limit) & np.isnan(first_loss)] = (tick + 1) / 30
    rows = []
    for i, (name, fit, active) in enumerate(cases):
        rows.append(dict(launch=name, contact_fit=fit, mode="velocity_brake" if active else "fixed",
                         first_guard_s=float(first_guard[i]) if np.isfinite(first_guard[i]) else None,
                         retained_s=float(first_loss[i]) if np.isfinite(first_loss[i]) else horizon,
                         censored=bool(np.isnan(first_loss[i])), command_changes=int(writes[i])))
    compared = {}
    for name in scenarios:
        group = [r for r in rows if r["launch"] == name]
        change = np.array([b["retained_s"] - a["retained_s"] for a, b in zip(group[::2], group[1::2], strict=True)])
        compared[name] = dict(longer=int((change > 0).sum()), shorter=int((change < 0).sum()),
                              tied=int((change == 0).sum()), median_capped_difference_s=float(np.median(change)))
    return dict(horizon_s=horizon, startup_delay_s=startup_delay, stop_radius_mm=BALL_STOP_RADIUS_MM, paired_comparison=compared,
                assumptions="Planar rolling approximation. Fall is modeled using the fan outline and the same 10 mm inset as BalanceEnv. At the first observed 40 mm crossing the last motor goals are held and the ball continues. A full window is right-censored. Both modes use identical delayed observations, disturbances, launch pose and contact parameters. Diagonal initial speed uses the mean of the observed free-roll interval. Mirrored release is a sensitivity test.", cases=rows)


if __name__ == "__main__":
    result = evaluate()
    immediate = evaluate(startup_delay=0.)
    result["without_startup_delay_check"] = immediate["paired_comparison"]
    print(json.dumps(result, indent=2, allow_nan=False))
