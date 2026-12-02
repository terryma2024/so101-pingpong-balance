"""Choose empty-wrist holds using measured joint posture and a frozen servo calibration."""

from functools import lru_cache

import numpy as np

from sim.retention_pulse import LOADED_PULSE

# Registers inside the previously used ordinary ranges. The current hold is always a candidate.
ROLL = (2076, 2078, 2083, 2089, 2093, 2097, 2102, 2106)
PITCH = (2314, 2316, 2319, 2324, 2354)
DEG_PER_COUNT = 360 / 4095


@lru_cache(maxsize=256)
def axis_options(axis, start, initial_goal, calibration):
    targets = (
        initial_goal,
        *(v for v in (ROLL if axis == 0 else PITCH) if v != initial_goal),
    )
    # A high initial pitch permits the translated waveform entirely within the ordinary band.
    shift = start - 2344 if axis == 1 and start >= 2351 else 0
    modes = (True, False) if axis == 1 and (start <= 2348 or shift) else (False,)
    specs = [(lift, target) for lift in modes for target in targets]
    goal = np.full(len(specs), initial_goal, dtype=int)
    enc = np.full(len(specs), float(start))
    plateau = enc.copy()
    valid = np.ones(len(specs), bool)
    pos, neg, sp, sn, rate = calibration
    lift = np.array([s[0] for s in specs])
    target = np.array([s[1] for s in specs])

    def tick(request):
        nonlocal goal, enc, plateau, valid
        goal = goal + np.clip(request - goal, -2, 2)
        valid &= np.abs(goal - np.rint(enc)) <= (32 if axis == 0 else 42)
        gap = goal - plateau
        plateau = np.where(
            gap >= pos, goal - sp, np.where(gap <= -neg, goal + sn, plateau)
        )
        enc = enc + rate * (plateau - enc)
        read = np.rint(enc)
        valid &= (
            ((read >= 2078) & (read <= 2104))
            if axis == 0
            else np.abs(read - start) <= 12
        )

    before = np.where(lift, 2315 + shift, initial_goal)
    for _ in range(28):
        tick(before)
    # For a direct move the initial hold is already stationary at the archived starts.
    if axis == 1:
        for level in LOADED_PULSE:
            tick(np.where(lift, level + shift, initial_goal))
    for _ in range(80):
        tick(target)
    return [
        (bool(l), int(t), float(e))
        for (l, t), e, ok in zip(specs, enc, valid, strict=True)
        if ok
    ]


def choose_level(grade, start, hold, motor, policy):
    """Project desired roll and pitch readings onto reachable ordinary release holds."""
    policy = np.asarray(policy, dtype=float)
    if policy.shape != (6,) or not np.isfinite(policy).all() or policy[-1] < 0:
        raise ValueError(
            "expected six finite wrist preparation parameters and nonnegative weight"
        )
    scale, roll_bias, pitch_bias, roll_gap, pitch_gap, weight = policy
    desired = (
        np.asarray(start)
        + scale * np.array([-grade[0], grade[1]]) / DEG_PER_COUNT
        + [roll_bias, pitch_bias]
    )
    selected = []
    for axis, gap in enumerate((roll_gap, pitch_gap)):
        choices = axis_options(
            axis, int(start[axis]), int(hold[axis]), tuple(motor[:, axis])
        )
        if not choices:
            raise ValueError("no admissible empty wrist hold")
        selected.append(
            min(
                choices,
                key=lambda c: (
                    (c[2] - desired[axis]) ** 2 + weight * (c[1] - c[2] - gap) ** 2
                ),
            )
        )
    (_, roll, _), (lift, pitch, _) = selected
    return {
        "empty_wrist_directions": [0, -int(lift)],
        "empty_release_roll": roll,
        "empty_release_pitch": pitch,
        "align_high_empty_pitch": bool(lift and start[1] >= 2351),
    }
