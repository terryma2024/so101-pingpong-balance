"""Empty-tray preparation before a matched release in the retention simulator."""

import mujoco
import numpy as np

from sim.retention_env import COUNT


def prepare_release(env, directions, pulse, pitch_fit=None, pitch_retained=1.0):
    """Move from the original hold, preserve its guards, and release in tray coordinates."""
    if len(directions) != 2 or any(x not in (-1, 0, 1) for x in directions):
        raise ValueError("expected two directions from -1, 0, 1")
    if not 0 <= pitch_retained <= 1:
        raise ValueError("settled pitch fraction must lie between zero and one")
    roll, pitch = directions
    hold = env.goal.copy()
    before = env.enc.copy()
    if env.tick or env.hold_reason or env.pulse_start is not None:
        raise ValueError("preparation requires a fresh admissible release")
    if not (roll or pitch):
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
    r = {-1: 2076, 0: hold[0], 1: 2106}[roll]
    p = {-1: 2315, 0: hold[1], 1: 2352}[pitch]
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
        # Return to identical ordinary registers. The settled encoder and the
        # direction-dependent plateau retain the mechanical effect of the excursion.
        for _ in range(80):
            command(hold)
    finally:
        env.pars = loaded
    if (
        not np.array_equal(env.goal, hold)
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
    d.qpos[env.q_adr[[4, 3]]] += COUNT * (env.enc - before)
    mujoco.mj_forward(m, d)
    c1, basis1 = frame()
    rotation = basis1 @ basis0.T
    d.qpos[q] = c1 + basis1 @ local_ball
    d.qvel[v] = rotation @ d.qvel[v]
    # Reset initialized the spherical free joint with identity world orientation.
    d.qvel[spin] = rotation @ d.qvel[spin]
    mujoco.mj_forward(m, d)
    return result
