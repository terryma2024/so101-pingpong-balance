"""Validate short-horizon ball forecasts on a second, unseen two-axis pulse."""

import json

import numpy as np
from direct_return_screen import DEG, ROOT, tray_grade
from kinematic_replay import prescribed_motion

from sim.env import BalanceEnv, follower_angles


def select_template(templates, mt, raw, goals, now):
    history = (mt <= now) & (mt >= now - 0.20)
    best = None
    for seq, (bt, positions, commands) in enumerate(templates):
        for lag in (-0.10, -0.067, -0.033, 0.0, 0.033, 0.067, 0.10):
            at = mt[history] + lag
            position = np.column_stack([np.interp(at, bt, v) for v in positions.T])
            goal = np.column_stack([np.interp(at, bt, v) for v in commands.T])
            loss = (
                np.mean(
                    (position - raw[history]) ** 2 + 0.25 * (goal - goals[history]) ** 2
                )
                + lag**2
            )
            if best is None or loss < best[0]:
                best = loss, seq, lag
    return best[1:]


def forecasts(name, env):
    with np.load(ROOT / (name + ".npz")) as z:
        origin = z["action_start_host_s"]
        active = ~np.isin(z["phase"], ["observe", "baseline"])
        mt = z["host_s"][active] - origin
        fresh = np.r_[True, np.diff(z["frame_host_s"]) > 0] & np.isfinite(
            z["xy_mm"]
        ).all(axis=1)
        frames = z["frame_host_s"][fresh] - origin
        xy = z["xy_mm"][fresh]
        receipt = z["host_s"][fresh] - origin
        pose = z["launch_q_deg"] if "launch_q_deg" in z else z["matched_empty_q_deg"]
        raw = np.c_[z["present"][active], z["pitch_present"][active]]
        goals = np.c_[z["goal"][active], z["pitch_goal"][active]]
    bench = {
        "nov30-direct-extended-real": "nov30-direct-extended-empty",
        "nov30-countergrade-real": "nov30-countergrade-empty",
        "nov30-middle-real": "nov30-middle-measured",
        "nov30-middle-visual-real": "nov30-middle-visual-empty",
    }[name]
    templates = []
    with np.load(ROOT / (bench + ".npz")) as z:
        sequences = np.unique(z["sequence"])
        if "passed" in z:
            sequences = sequences[z["passed"][sequences]]
        for seq in sequences:
            m = z["sequence"] == seq
            pitch = (
                z["pitch_present"][m]
                if "pitch_present" in z
                else np.full(sum(m), raw[0, 1])
            )
            hold = (
                z["pitch_goal"][m]
                if "pitch_goal" in z
                else np.full(sum(m), goals[0, 1])
            )
            templates.append(
                (z["t"][m], np.c_[z["present"][m], pitch], np.c_[z["goal"][m], hold])
            )
    rows = []
    for i in np.flatnonzero((receipt >= 0.40) & (receipt + 0.35 <= mt[-1])):
        now = frames[i]
        past = (frames >= now - 0.30) & (frames <= now)
        if past.sum() < 3 or np.ptp(frames[past]) < 0.16:
            continue
        # Both methods see the same history. Score at a real future frame
        # closest to 0.35 s after the current controller observation.
        j = np.argmin(abs(frames - (receipt[i] + 0.35)))
        if receipt[j] > mt[-1] or abs(frames[j] - receipt[i] - 0.35) > 0.05:
            continue
        horizon = frames[j] - now
        velocity = np.polyfit(frames[past] - now, xy[past], 1)[0]
        cv = xy[i] + horizon * velocity
        row = {
            "receipt_s": float(receipt[i]),
            "horizon_s": float(horizon),
            "observed_mm": xy[j].tolist(),
            "speed_mm_s": float(np.linalg.norm(velocity)),
            "constant_velocity": cv.tolist(),
        }
        # Exposures are approximated as 40 ms before camera receipt. Oracle
        # encoders isolate contact/state errors from actuator forecasting error.
        t0, t1 = now - 0.04, frames[j] - 0.04
        ts = np.r_[t0, mt[(mt > t0) & (mt < t1)], t1]
        angles = np.tile(pose, (len(ts), 1))
        for axis, counts in zip((4, 3), raw.T, strict=True):
            angles[:, axis] += (np.interp(ts, mt, counts) - counts[0]) * DEG
        q = np.stack([follower_angles(p) for p in angles])
        ids = [env.ball_geom, *env.contact_geoms]
        for drag in (0.0, 0.6268, 0.9564):
            env.m.geom_condim[ids] = 6
            env.m.geom_friction[ids, 2] = env.ball_radius * np.tan(np.radians(drag))
            clock, path, edge = prescribed_motion(
                env,
                ts - ts[0],
                q,
                xy[i] / 1000,
                tray_grade(angles[0]),
                rolling_velocity=velocity / 1000,
            )
            if edge is not None:
                raise ValueError("Forecast left fan before comparison")
            row[str(drag)] = [
                float(1000 * np.interp(horizon, clock, v)) for v in path.T
            ]
        # Command and encoder history through this receipt select an empty-tray
        # template. Future motor timestamps and measurements are not inputs here.
        seq, lag = select_template(templates, mt, raw, goals, receipt[i])
        bt, positions, _ = templates[seq]
        known = mt <= receipt[i]
        t_last = mt[known][-1]
        future_t = np.arange(t_last + 1 / 30, t1, 1 / 30)
        causal_t = np.unique(np.r_[t0, mt[known & (mt > t0)], future_t, t1])
        for kind in ("bench", "hold"):
            estimate = np.column_stack(
                [np.interp(causal_t, mt[known], v[known]) for v in raw.T]
            )
            ahead = causal_t > t_last
            if kind == "bench":
                for ax, v in enumerate(positions.T):
                    estimate[ahead, ax] += np.interp(
                        causal_t[ahead] + lag, bt, v
                    ) - np.interp(t_last + lag, bt, v)
            pose_path = np.tile(pose, (len(causal_t), 1))
            pose_path[:, [4, 3]] += DEG * (estimate - raw[0])
            cq = np.stack([follower_angles(p) for p in pose_path])
            for drag in (0.0, 0.6268, 0.9564):
                env.m.geom_friction[ids, 2] = env.ball_radius * np.tan(np.radians(drag))
                clock, path, edge = prescribed_motion(
                    env,
                    causal_t - t0,
                    cq,
                    xy[i] / 1000,
                    tray_grade(pose_path[0]),
                    rolling_velocity=velocity / 1000,
                )
                if edge is not None:
                    raise ValueError("Causal forecast crossed fan edge")
                row[f"{kind}_{drag}"] = [
                    float(1000 * np.interp(horizon, clock, v)) for v in path.T
                ]
        row.update(template_sequence=int(sequences[seq]), template_shift_s=lag)
        rows.append(row)
    return rows


def run():
    env = BalanceEnv(tray="fan", wrist_model="my_follower", measured_mount=True)
    try:
        trials = {
            name: forecasts(name, env)
            for name in ("nov30-direct-extended-real", "nov30-countergrade-real")
        }
    finally:
        env.close()
    rms = {}
    for name, rows in trials.items():
        rms[name] = {
            key: float(
                np.mean(
                    [np.sum((np.array(r[key]) - r["observed_mm"]) ** 2) for r in rows]
                )
                ** 0.5
            )
            for key in (
                "constant_velocity",
                "0.0",
                "0.6268",
                "0.9564",
                *(
                    f"{kind}_{drag}"
                    for kind in ("bench", "hold")
                    for drag in (0.0, 0.6268, 0.9564)
                ),
            )
        }
    train, test = trials
    chosen = min(("0.0", "0.6268", "0.9564"), key=rms[train].get)
    return {
        "fit_episode": train,
        "independent_episode": test,
        "selected_resistance_deg": float(chosen),
        "assumptions": "Overlapping forecasts from fresh camera frames. Each starts with measured position, "
        "a trailing 0.30 s velocity fit and pure rolling spin. MuJoCo receives oracle future wrist "
        "encoders; constant velocity sees no future data. Aim 0.35 s ahead of the controller receipt, "
        "select nearest available wrist frame. Grade from span heights and joint differences. "
        "Bench forecast matches a previously measured empty trajectory to the last 0.20 s of encoder/goal history and splices its future displacement at the most recent read. Hold freezes the current encoder for the future. Frames from one episode are correlated.",
        "rmse_mm": rms,
        "trials": trials,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
