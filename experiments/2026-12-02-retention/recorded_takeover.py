"""Counterfactual closed-loop takeover from measured ball motion and settled real wrists."""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from settled_roll_study import write_rows
from train_camera_feedback import PARENT, save
from train_frame_feedback import SEEDS

from sim.retention_contact import Contact
from sim.retention_edge_pulse import EdgePulseFeedback
from sim.retention_env import COUNT, DATA
from sim.retention_feedback import Feedback
from sim.retention_forecast import ForecastFeedback, fit_velocity
from sim.retention_pulse import PulseEnv

# The retention camera calibration includes 40 ms between exposure and frame host time.
CAMERA_DELAY = 0.04


def stop_time(meta):
    keys = (
        "guard_time_s",
        "active_end_s",
        "stop_s",
        "live_stop_s",
        "control_to_observation_s",
    )
    values = [
        meta[k]
        for k in keys
        if isinstance(meta.get(k), (int, float)) and np.isfinite(meta[k])
    ]
    return min(values, default=float("inf"))


def records(out, *, clips=None, radii=(3.0, 20.0)):
    if clips is None:
        clips = json.loads((out / "recordings.json").read_bytes())
    result = []
    for name, c in clips.items():
        with np.load(DATA / (name + ".npz")) as z:
            t = z["host_s"] - z["action_start_host_s"]
            frame = z["frame_host_s"] - z["action_start_host_s"]
            xy = z["xy_mm"]
            enc = np.column_stack([z["present"], z["pitch_present"]])
            goal = np.column_stack([z["goal"], z["pitch_goal"]])
        meta = json.loads((DATA / (name + ".json")).read_bytes())
        end = meta.get("end_control_s")
        limit = min(5.0, end) if isinstance(end, (int, float)) else 5.0
        stop = stop_time(meta)
        seen = np.flatnonzero(
            np.isfinite(xy).all(axis=1) & np.r_[True, np.diff(frame) > 0]
        )
        initial = np.array(c["enc"][0])
        for radius in radii:
            for j, i in enumerate(seen):
                if (
                    not 0 < frame[i] <= t[i] <= limit
                    or t[i] >= stop
                    or np.linalg.norm(xy[i] - c["start_mm"]) < radius
                ):
                    continue
                recent = (t >= t[i] - 0.12) & (t <= t[i])
                motor = enc[i]
                hold = goal[i]
                if (
                    recent.sum() < 3
                    or np.any(np.ptp(enc[recent], axis=0))
                    or np.any(np.ptp(goal[recent], axis=0))
                    or not (
                        2076 <= hold[0] <= 2106
                        and 2314 <= hold[1] <= 2354
                        and 2078 <= motor[0] <= 2104
                    )
                    or abs(motor[1] - initial[1]) > 12
                    or np.any(abs(motor - hold) > [32, 42])
                ):
                    continue
                prefix = seen[: j + 1]
                # Exclude any takeover past the 40 mm camera guard, even if the ball came back.
                if np.any(np.linalg.norm(xy[prefix[frame[prefix] >= 0]], axis=1) >= 40):
                    continue
                prefix = prefix[frame[prefix] >= t[i] - 1.0]
                if len(prefix) < 6 or np.max(np.diff(frame[prefix])) > 0.15:
                    continue
                v = fit_velocity(frame[prefix[-3:]], xy[prefix[-3:]], 1.0)
                position = xy[i] + (t[i] - frame[i] + CAMERA_DELAY) * v
                # Admission depends only on visible position. The extrapolated physical
                # initial state may be farther out, as on a live delayed camera.
                q = np.array(c["q"])
                q[[4, 3]] += (motor - initial) * 360 / 4095
                history = (t >= t[i] - 1.0) & (t <= t[i])
                future = seen[
                    (frame[seen] - CAMERA_DELAY > t[i])
                    & (frame[seen] - CAMERA_DELAY <= t[i] + 0.45)
                ]
                support = (t >= t[i]) & (t <= t[i] + 3.1)
                result.append(
                    {
                        "name": name,
                        "radius": radius,
                        "time": float(t[i]),
                        "q": q.tolist(),
                        "initial": initial.tolist(),
                        "motor": motor.tolist(),
                        "goal": hold.tolist(),
                        "velocity": v.tolist(),
                        "position": position.tolist(),
                        "seen_t": (frame[prefix] - t[i] - CAMERA_DELAY).tolist(),
                        "received_t": (t[prefix] - t[i]).tolist(),
                        "seen_xy": xy[prefix].tolist(),
                        "motor_t": (t[history] - t[i]).tolist(),
                        "motor_xy": enc[history].tolist(),
                        "goal_xy": goal[history].tolist(),
                        "future_f": (frame[future] - t[i] - CAMERA_DELAY).tolist(),
                        "future_xy": xy[future].tolist(),
                        "future_t": (t[support] - t[i]).tolist(),
                        "future_enc": enc[support].tolist(),
                    }
                )
                break
    return result


def initialize():
    global ENV
    ENV = PulseEnv()


def prepare_takeover(
    task, *, condition_deadband=False, horizon=60, pitch_parameters=None
):
    c, p, _, spin, delay, label, cfg = task
    e = ENV
    q = np.array(c["q"])
    dq = q - e.ref_pose
    grade = e.base_grade + [dq[4], -sum(dq[1:4])] + np.array(p[4:6])
    e.reset(
        seed=c.get("camera_seed", 937051) + delay,
        options={
            "group": "nominal",
            "slip_patch": c.get("slip_patch"),
            "grade_deg": grade,
            "shape": p[6:9],
            "center_offset_m": p[9] if len(p) > 9 else 0.0,
            "interior_tilt_m": p[10:12] if len(p) >= 12 else None,
            "local_relief_m": p[12:] if len(p) > 12 else None,
            "contact": Contact(*p[:4]),
            "horizon": horizon,
            "start_counts": c["motor"],
            "hold_counts": c["goal"],
            "joints_deg": q,
            "start_mm": c["position"],
            "velocity_mm_s": c["velocity"],
            **(
                {"spin_ratio": spin}
                if np.ndim(spin) == 0
                else {"spin_local_rad_s": spin}
            ),
            "pitch_delay_ticks": delay,
            "roll_follow_counts": c.get("roll_follow_counts"),
        },
    )
    if "roll_parameters" in c:
        pars = np.asarray(c["roll_parameters"], dtype=float)
        if (
            pars.shape != (5,)
            or not np.isfinite(pars).all()
            or min(pars[:4]) < 0
            or not 0 < pars[4] <= 1
        ):
            raise ValueError("invalid recorded roll response")
        e.pars[:, 0] = pars
    if pitch_parameters is not None:
        e.pars[:, 1] = pitch_parameters
    if condition_deadband:
        # The anchor was stationary at these integer registers. Use the smallest
        # integer start threshold consistent with that fact on each axis.
        gap = e.goal - e.enc
        axes = slice(1, None) if "moving_roll" in c else slice(None)
        e.pars[0, axes] = np.maximum(e.pars[0, axes], gap[axes] + 1)
        e.pars[1, axes] = np.maximum(e.pars[1, axes], 1 - gap[axes])
    if "moving_roll" in c:
        motor = c["moving_roll"]
        e.plateau[0] = motor["plateau"]
        # The video measures relative velocity. Add the rigid transport velocity
        # of the observed moving tray to the world-space ball velocity.
        arm_speed = float(motor["counts_per_s"]) * COUNT
        linear, angular = np.zeros((3, e.m.nv)), np.zeros((3, e.m.nv))
        mujoco.mj_jacSite(e.m, e.d, linear, angular, e.face_site)
        axis = e.v_adr[4]
        omega = angular[:, axis] * arm_speed
        rel = e.d.xpos[e.ball_body] - e.d.site_xpos[e.face_site]
        b = e.ball_vadr
        e.d.qvel[b : b + 3] += linear[:, axis] * arm_speed + np.cross(omega, rel)
        e.d.qvel[b + 3 : b + 6] += e.d.xmat[e.ball_body].reshape(3, 3).T @ omega
        mujoco.mj_forward(e.m, e.d)
    # Re-express the reset pose against the original release reference for both guards and feedback.
    e.start = np.array(c["initial"])
    e.q0[[4, 3]] -= (e.enc - e.start) * COUNT
    if not np.allclose(
        e.q0[[4, 3]] + (e.enc - e.start) * COUNT,
        e.d.qpos[e.q_adr[[4, 3]]],
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError("takeover changed the starting geometry")
    seen = np.array(c["seen_t"])
    arrival = np.array(c["received_t"])
    xy = np.array(c["seen_xy"])
    motor_t = np.array(c["motor_t"])
    enc = np.array(c["motor_xy"])
    goals = np.array(c["goal_xy"])
    pulse = cfg is not None and cfg["kind"] == "prepared-edge-pulse-v1"
    actor = None
    if cfg is not None:
        actor = EdgePulseFeedback(cfg) if pulse else ForecastFeedback(cfg)
    elif label == "parent":
        actor = Feedback(replay.base)

    def feed(now):
        ids = np.flatnonzero(arrival <= now + 1e-9)
        ids = ids[seen[ids] >= seen[ids[-1]] - 0.24]
        e.samples.clear()
        e.samples.extend((seen[k] - now, xy[k]) for k in ids)
        e.est_v = (
            fit_velocity(seen[ids], xy[ids], 1.0)
            if len(ids) >= 3 and np.ptp(seen[ids]) >= 0.12
            else np.zeros(2)
        )
        obs = e.obs()
        j = np.searchsorted(motor_t, now + 1e-9, side="right") - 1
        obs[4:6] = (enc[j] - e.start) / 12
        obs[6:8] = (goals[j] - e.start) / 32
        return obs

    for tick in range(-c.get("warm_ticks", 18), 0):
        obs = feed(tick / 30)
        if pulse:
            actor.warm(obs)
        elif actor:
            actor.step(obs)
    obs = feed(0)
    # All new synthetic frames must follow the real causal prefix. Restore
    # camera prehistory from the same recent positions for delayed interpolation.
    trail = seen.tolist() + [0.0]
    pos = np.vstack((xy, c["position"]))
    for i in range(len(e.truth)):
        e.truth[i] = np.array(
            [np.interp((i - len(e.truth) + 1) / 30, trail, axis) for axis in pos.T]
        )
    return e, actor, obs, pulse


def replay(
    task,
    *,
    condition_deadband=False,
    register_target=None,
    horizon=60,
    pitch_parameters=None,
):
    c, _, model, spin, delay, label, cfg = task
    e, actor, obs, pulse = prepare_takeover(
        task,
        condition_deadband=condition_deadband,
        horizon=horizon,
        pitch_parameters=pitch_parameters,
    )
    recorded = label in ("recorded", "recorded-drop")
    frozen = label == "encoder-fixed" or recorded
    if frozen:
        e._wrist_motion = lambda goal: e.next_encoder - e.enc
    try:
        track = [np.array(c["position"])]
        while True:
            if frozen:
                tau = (e.tick + 1) / 30
                e.next_encoder = (
                    np.array(
                        [
                            np.interp(tau, c["future_t"], axis)
                            for axis in np.array(c["future_enc"]).T
                        ]
                    )
                    if recorded
                    else np.array(c["motor"])
                )
            action = actor.step(obs) if actor and e.hold_reason is None else (0.0, 0.0)
            if register_target is not None and e.hold_reason is None:
                action = np.clip(np.rint(register_target - e.goal), -2, 2) / 2
            obs, _, fell, timeout, _ = e.step(
                action, start_pulse=pulse and actor.started == e.tick
            )
            if label == "recorded":
                track.append(e.truth[-1].copy())
                if e.tick / 30 >= max(c["future_f"]):
                    break
            if label == "recorded-drop" and e.tick >= 90:
                break
            if fell or timeout:
                break
        if not pulse and (e.low_ticks or e.latched_low):
            raise ValueError("loaded low register")
        row = {
            "name": c["name"],
            "radius": c["radius"],
            "model": model,
            "spin": spin,
            "delay": delay,
            "policy": label,
        }
        if label == "recorded":
            f = np.array(c["future_f"])
            if len(f) < 4 or f[-1] > e.tick / 30 or fell:
                raise ValueError("incomplete future trajectory")
            pred = np.stack(
                [
                    np.interp(f, np.arange(len(track)) / 30, col)
                    for col in np.array(track).T
                ],
                axis=1,
            )
            row["forecast_mm"] = float(
                np.sqrt(np.mean(np.sum((pred - c["future_xy"]) ** 2, axis=1)))
            )
        elif label == "recorded-drop":
            row.update(
                fall_s=float(e.fall_s) if fell else None,
                through_s=e.tick / 30,
                observed_remaining_s=[2.68 - c["time"], 3.13 - c["time"]],
            )
        else:
            row.update(
                time_s=float(e.fall_s) if fell else float(horizon),
                held=not fell,
                stop=e.hold_reason,
            )
            if condition_deadband:
                row["last_encoder"] = np.rint(e.enc).astype(int).tolist()
            if pulse:
                row.update(
                    pulse_tick=e.pulse_start,
                    low_ticks=e.low_ticks,
                    latched_low=e.latched_low,
                )
        if getattr(actor, "wrist_response", None) is not None:
            row["response_views"] = actor.wrist_response.readings
        if getattr(actor, "prefer_ready_pulse", False):
            row["pulse_entry"] = actor.pulse_entry
        if getattr(actor, "guard_approach", None) is not None:
            row.update(actor.guard_approach.report())
        if cfg and cfg.get("report_lateral"):
            row["lateral_tick"] = actor.lateral.started
        if cfg and cfg.get("lateral_decision") is not None:
            row["decision"] = actor.lateral.decision_values
        return row
    finally:
        if frozen:
            del e._wrist_motion


def init_worker():
    initialize()
    replay.base = np.array(json.loads(PARENT.read_bytes())["parameters"])


def observed_drop(out, anchors, ensemble):
    # The logged outcome for this release brackets loss between 2.68 and 3.13 s
    # from wrist-action start. Include the intact original motor trajectory through both bounds.
    (case,) = [
        c
        for c in anchors
        if c["name"] == "nov30-lifted-pulse-real" and c["radius"] == 3.0
    ]
    if case["future_t"][-1] < 3.0:
        raise ValueError("insufficient motor coverage for the observed fall")
    init_worker()
    try:
        rows = [
            replay((case, p, i, spin, 0, "recorded-drop", None))
            for i, p in enumerate(ensemble)
            for spin in (0.0, 1.0)
        ]
    finally:
        ENV.close()
    save(out / "observed-drop.json", rows)


def main(out, workers):
    anchors = records(out)
    save(out / "takeover-states.json", anchors)
    ensemble = json.loads((out / "qualified.json").read_bytes())["ensemble"]
    models = [
        (str(seed), json.loads((out / f"qualified-forecast-{seed}.json").read_bytes()))
        for seed in SEEDS
    ]
    tasks = [
        (c, p, i, spin, lag, label, cfg)
        for c in anchors
        for i, p in enumerate(ensemble)
        for spin, lag in itertools.product((0.0, 1.0), (0, 1, 2))
        for label, cfg in [
            ("hold-register", None),
            ("encoder-fixed", None),
            ("parent", None),
            *models,
            ("recorded", None),
        ]
        if label != "recorded" or lag == 0
    ]
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        rows = list(pool.map(replay, tasks, chunksize=2))
    write_rows(out / "takeover.jsonl.gz", rows)
    observed_drop(out, anchors, ensemble)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    main(args.out, args.workers)
