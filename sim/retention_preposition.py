"""Empty-tray preparation before a matched release in the retention simulator."""

import mujoco
import numpy as np

from sim.retention_env import RetentionEnv


def prepare_release(
    env,
    directions,
    pulse,
    pitch_fit=None,
    pitch_retained=1.0,
    release_roll=None,
    align_high_pitch=False,
    release_pitch=None,
    stepped_pitch=False,
    pitch_waypoint=None,
    pitch_ready_gap=None,
    pitch_lift_offset=None,
    roll_waypoint=None,
):
    """Move from the original hold, preserve its guards, and release in tray coordinates."""
    if len(directions) != 2 or any(x not in (-1, 0, 1) for x in directions):
        raise ValueError("expected two directions from -1, 0, 1")
    if not 0 <= pitch_retained <= 1:
        raise ValueError("settled pitch fraction must lie between zero and one")
    roll, pitch = directions
    if roll_waypoint is not None and (
        roll != 0
        or not isinstance(roll_waypoint, (int, np.integer))
        or not env.goal_low[0] <= roll_waypoint <= env.goal_high[0]
    ):
        raise ValueError(
            "expected an ordinary roll waypoint without a directional roll request"
        )
    if pitch_ready_gap is not None and (
        not isinstance(pitch_ready_gap, (int, np.integer))
        or not 0 <= pitch_ready_gap <= 16
    ):
        raise ValueError("pitch readiness gap must be zero to sixteen counts")
    if pitch_waypoint is not None and (
        not isinstance(pitch_waypoint, (int, np.integer))
        or not RetentionEnv.goal_low[1] <= pitch_waypoint <= env.goal_high[1]
    ):
        raise ValueError("pitch waypoint must be an ordinary register count")
    hold = env.goal.copy()
    release_hold = hold.copy()
    if release_roll is not None:
        if (
            not isinstance(release_roll, (int, np.integer))
            or not env.goal_low[0] <= release_roll <= env.goal_high[0]
        ):
            raise ValueError("release roll target must be an ordinary register count")
        release_hold[0] = release_roll
    if release_pitch is not None:
        if (
            not isinstance(release_pitch, (int, np.integer))
            or not RetentionEnv.goal_low[1] <= release_pitch <= env.goal_high[1]
        ):
            raise ValueError("release pitch target must be an ordinary register count")
        release_hold[1] = release_pitch
    before = env.enc.copy()
    if stepped_pitch and (pitch or before[1] < 2351):
        raise ValueError("stepped pitch requires an initially high ordinary hold")
    if env.tick or env.hold_reason or env.pulse_start is not None:
        raise ValueError("preparation requires a fresh admissible release")
    if (
        roll_waypoint is None
        and pitch_ready_gap is None
        and pitch_waypoint is None
        and pitch_lift_offset is None
        and not (roll or pitch or align_high_pitch or stepped_pitch)
        and np.array_equal(release_hold, hold)
    ):
        return {"encoder": before.tolist(), "initial": before.tolist(), "ticks": 0}

    def frame():
        c, n, u, w = env.blade_frame()
        return c, np.column_stack((u, w, n))

    c0, basis0 = frame()
    count = 0

    def command(target):
        nonlocal count
        delta = np.clip(target - env.goal, -2, 2)
        env.enc += env._command_wrist(delta / 2)
        count += 1
        if env.hold_reason:
            raise ValueError(f"pre-release wrist protection: {env.hold_reason}")

    # Empty-tray records cover the endpoints. Keep the low pitch excursion short.
    r = (
        roll_waypoint
        if roll_waypoint is not None
        else {-1: 2076, 0: hold[0], 1: 2106}[roll]
    )
    p = {-1: 2315, 0: hold[1], 1: 2352}[pitch]
    if align_high_pitch or pitch_lift_offset is not None:
        available = int(env.start[1]) - 2344
        offset = available if align_high_pitch else pitch_lift_offset
        if (
            pitch != -1
            or available <= 0
            or (align_high_pitch and pitch_lift_offset is not None)
            or not isinstance(offset, (int, np.integer))
            or not 0 <= offset <= available
            or (align_high_pitch and min(pulse) + offset < RetentionEnv.goal_low[1])
            or p + offset > env.goal_high[1]
        ):
            if align_high_pitch:
                raise ValueError(
                    "shifted empty lift must stay in the ordinary pitch range"
                )
            raise ValueError("invalid shifted empty lift for this starting pitch")
        pulse = tuple(level + offset for level in pulse)
        p += offset
    target = np.array([r, p])
    loaded = env.pars
    try:
        if pitch_fit is not None:
            fit = np.asarray(pitch_fit, dtype=float)
            if fit.shape != (5,) or not np.isfinite(fit).all() or not 0 < fit[4] <= 1:
                raise ValueError("invalid empty-tray pitch response")
            env.pars = loaded.copy()
            env.pars[:4, 1] += fit[:4] - env.motor[:4, 1]
            env.pars[4, 1] *= fit[4] / env.motor[4, 1]
        for _ in range(28):
            command(target)
        if pitch < 0:
            for level in pulse:
                command(np.array([r, level]))
        if stepped_pitch:
            # The intermediate odd register changes where the downward deadband is
            # crossed. Issue two ticks at 2314 before the final hold begins.
            for level, dwell in ((2319, 6), (2314, 2)):
                while env.goal[1] != level:
                    command(np.array([r, level]))
                for _ in range(dwell - 1):
                    command(np.array([r, level]))
        if pitch_waypoint is not None:
            waypoint = np.array([r, pitch_waypoint])
            while env.goal[1] != pitch_waypoint:
                command(waypoint)
            # Let even a two-tick-delayed pitch command reach the motor before reversing.
            for _ in range(2):
                command(waypoint)
        # Settle at the release registers, retaining the original guard references.
        for _ in range(80):
            command(release_hold)
        if pitch_ready_gap is not None:
            # The final target uses only the settled readback of the empty wrist.
            release_hold[1] = np.clip(
                round(env.enc[1]) - pitch_ready_gap,
                RetentionEnv.goal_low[1],
                env.goal_high[1],
            )
            while env.goal[1] != release_hold[1]:
                command(release_hold)
            for _ in range(8):
                command(release_hold)
    finally:
        env.pars = loaded
    if (
        not np.array_equal(env.goal, release_hold)
        or np.max(np.abs(env.enc - env.plateau)) > 1e-5
    ):
        raise RuntimeError(
            "pre-release posture did not settle at the ordinary registers"
        )
    # Counterfactual fraction of tilt remaining after the unobserved empty hold.
    if pitch_retained != 1.0:
        for state in (env.enc, env.plateau):
            state[1] = before[1] + pitch_retained * (state[1] - before[1])
    result = {"encoder": env.enc.tolist(), "initial": before.tolist(), "ticks": count}
    if pitch_retained == 0 and np.array_equal(env.enc, before):
        return result
    d, m = env.d, env.m
    q = slice(env.ball_qadr, env.ball_qadr + 3)
    v = slice(env.ball_vadr, env.ball_vadr + 3)
    spin = slice(env.ball_vadr + 3, env.ball_vadr + 6)
    local_ball = basis0.T @ (d.qpos[q] - c0)
    d.qpos[env.q_adr[[4, 3]]] += env.wrist_radians_per_count * (env.enc - before)
    mujoco.mj_forward(m, d)
    c1, basis1 = frame()
    rotation = basis1 @ basis0.T
    d.qpos[q] = c1 + basis1 @ local_ball
    d.qvel[v] = rotation @ d.qvel[v]
    # Reset initialized the spherical free joint with identity world orientation.
    d.qvel[spin] = rotation @ d.qvel[spin]
    mujoco.mj_forward(m, d)
    return result
