"""Fit the static release at roll 2074 and test its inferred grade against two independent pulses."""

import json

import numpy as np

from contact_pose_transfer import grade
from kinematic_replay import prescribed_motion
from rigid_wrist_replay import ROOT, evaluate
from sim.env import BalanceEnv, follower_angles


def simulate(env, pose, initial, slope, seconds, times):
    q = np.tile(follower_angles(pose), (2, 1))
    grid, path, _ = prescribed_motion(env, np.array([0., seconds]), q, initial / 1000, slope)
    if times[-1] > grid[-1]:
        raise ValueError("Requested a position beyond the simulated tray")
    return 1000 * np.column_stack([np.interp(times, grid, coord) for coord in path.T])


def release_case(env, pose, home, release, wt, xy):
    # Wrist and side timestamps are both receipt times. Alignment assumes equal camera latency.
    times = np.r_[0., np.arange(.05, 1.001, .05)]
    observed = np.column_stack([np.interp(times + release, wt, col) for col in xy.T])
    change = observed - observed[0]
    relative = grade(pose) - grade(home)

    def residual(bias):
        positions = simulate(env, pose, observed[0], relative + bias, 1., times)
        return (positions - observed)[1:17].ravel()

    bias = np.zeros(2)
    directions = np.array([(x, y) for x in (-1., 0., 1.) for y in (-1., 0., 1.)])
    for step in (.16, .08, .04, .02, .01):
        for _ in range(3):
            candidates = np.clip(bias + step * directions, -1.5, 1.5)
            next_bias = min(candidates, key=lambda candidate: np.linalg.norm(residual(candidate)))
            if np.array_equal(next_bias, bias):
                break
            bias = next_bias
    prior = simulate(env, pose, observed[0], relative, 1., times)
    fitted = simulate(env, pose, observed[0], relative + bias, 1., times)
    neutral = simulate(env, home, observed[0], bias, 1., times)
    tested = {name: evaluate(name, grade_reference=(home, bias)) for name in ("center-step-real", "center-early-real")}
    crossing = np.flatnonzero((wt >= release) & (xy[:, 0] - observed[0, 0] >= 3))[0]
    return dict(release_relative_to_enter_s=release, start_mm=observed[0].tolist(),
                first_frame_over_3mm_s=float(wt[crossing] - release),
                travel_at_half_second_mm=change[10].tolist(), travel_at_one_second_mm=change[-1].tolist(),
                prior_at_one_second_mm=(prior[-1] - observed[0]).tolist(),
                inferred_bias_deg=bias.tolist(), train_rmse_mm=float(np.linalg.norm(residual(bias)) / 4),
                last_02s_rmse_mm=float(np.mean(np.sum((fitted[17:] - observed[17:])**2, axis=1))**.5),
                neutral_pose_predicted_1s_change_mm=(neutral[-1] - observed[0]).tolist(),
                independent_encoder_replays=tested)


def run():
    with np.load(ROOT / "center-grade-release.npz") as z:
        wt, xy, pose, st = (z[k] for k in ("wrist_s", "wrist_mm", "q", "side_s"))
    # Image review of the last placement shows contact, then separation, in these two frames.
    bracket = st[(st > -.26) & (st < -.14)]
    if len(bracket) != 2:
        raise ValueError("Unrecognized release bracket")
    good = np.isfinite(xy).all(axis=1) & (wt > -.36) & (wt < .95)
    wt, xy = wt[good], xy[good]
    if wt[0] > bracket[0] or wt[-1] < bracket[-1] + 1 or np.diff(wt).max() > .1:
        raise ValueError("Insufficient wrist coverage during free release")
    with np.load(ROOT / "center-early-real.npz") as z:
        home = z["launch_q_deg"]
    env = BalanceEnv(tray="fan", wrist_model="my_follower", measured_mount=True)
    try:
        cases = [release_case(env, pose, home, t, wt, xy) for t in np.linspace(*bracket, 3)]
    finally:
        env.close()
    return dict(assumptions="Standard MuJoCo contact, zero initial ball velocity. Fit only the two effective grade offsets on the first 0.8 s of this static release. Estimate an independent offset for each endpoint/midpoint of the observed hand-separation interval. Wrist/side relative latency and release velocity were not independently measured.",
                relative_grade_at_enter_deg=(grade(pose)-grade(home)).tolist(),
                measured_roll_deg=float(pose[4]), cases=cases)


if __name__ == "__main__":
    (ROOT / "center-grade-transfer.json").write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n")
