"""Compare counterfactual five-axis rollouts from an observed off-center rest."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from sim.handover_roll import DT, GRAVITY, HandoverRoll
from sim.fan_tray import RETURN_RADIUS_MM
from sim.policies import load_controller


INTERVALS = ((13., 15.), (18.4, 20.))


def measured_rest(log, interval):
    selected = (log["t"] >= interval[0]) & (log["t"] <= interval[1])
    if not selected.any():
        raise ValueError(f"no recorded ticks in {interval}")
    return (np.median(log["est"][selected, :2], axis=0) * 80.,
            np.median(log["q"][selected], axis=0) - log["home_deg"],
            np.median(log["register_goal_deg"][selected], axis=0) - log["home_deg"],
            np.median(log["tgt"][selected], axis=0))


def allows_rest(env, position, angles):
    env.p[:] = position
    slope = env.base_accel() + env.slope_gain * env.gravity_axes * (angles @ GRAVITY.T)
    return np.linalg.norm(slope, axis=1) <= env.stiction[:, 0]


@torch.no_grad()
def run(model, log, interval, plant, *, horizon=10., seed=9241, require_both=False):
    env = HandoverRoll.from_files(384, seed, "hardware/my_follower_loaded_play.json", "logs/real_145643.npz",
                                  register_limit=5., tracking_plant=plant, loaded_variation=True,
                                  tracking_obs=model.train_args.get("tracking_obs", False), measured_roll=True)
    position, angles, registers, targets = measured_rest(log, interval)
    admissible = allows_rest(env, position, angles)
    if require_both:
        for other in INTERVALS:
            point, joints, _, _ = measured_rest(log, other)
            admissible &= allows_rest(env, point, joints)
    env.p[:] = env.camera[:] = position
    env.camhist[:] = position
    env.ball_average[:] = position/80.
    env.q[:] = angles
    env.reg[:] = registers
    env.hold[:] = log["hold_goal_deg"] - log["home_deg"]
    env.cmd_hist[:] = env.reg[:,None]
    env.want[:] = targets
    env.lo = np.minimum(env.lo, env.q-env.reg)
    env.hi = np.maximum(env.hi, env.q-env.reg)
    alive = admissible.copy()
    initial_radius = np.linalg.norm(position)
    min_radius = np.full(env.count,initial_radius)
    dwell = np.zeros(env.count,int)
    best_dwell = np.zeros(env.count,int)
    for tick in range(1, round(horizon / DT) + 1):
        action = model.dist(torch.from_numpy(env.observation())).mean.numpy()
        _, stop = env.step(action)
        alive &= ~stop
        r = np.linalg.norm(env.p,axis=1)
        min_radius = np.where(alive,np.minimum(min_radius,r),min_radius)
        dwell = np.where(alive & (r <= RETURN_RADIUS_MM),dwell+1,0)
        best_dwell = np.maximum(best_dwell,dwell)
        if tick == round(10. / DT):
            alive_ten_seconds = int(alive.sum())
        if stop.any():
            env.reset(np.flatnonzero(stop))
    strict = (best_dwell - 1) > round(60. / DT)
    return dict(interval_s=interval, start_xy_mm=position.tolist(), consistent_worlds=int(admissible.sum()),
                inward_5mm=int((min_radius <= initial_radius-5.).sum()),
                centered_one_second=int((best_dwell >= 30).sum()), alive_ten_seconds=alive_ten_seconds,
                alive_at_end=int(alive.sum()), strict_over_60s=int(strict.sum()),
                strict_world_ids=np.flatnonzero(strict).tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--log",type=Path,default=Path("logs/real_160015.npz"))
    p.add_argument("--plant",type=Path,default=Path("outputs/real-handover/tracking-plant.json"))
    p.add_argument("--seed", type=int, default=9241)
    p.add_argument("--horizon", type=float, default=10.)
    p.add_argument("--require-both-rests", action="store_true",
                   help="keep the same contact models compatible with both rests from this physical trial")
    a = p.parse_args()
    if not np.isfinite(a.horizon) or a.horizon < 10.:
        p.error("horizon must be at least 10 seconds")
    torch.set_num_threads(1)
    model = load_controller(a.model)
    with np.load(a.log) as z:
        plant = json.loads(a.plant.read_text())
        results = [run(model, z, window, plant, horizon=a.horizon, seed=a.seed, require_both=a.require_both_rests)
                   for window in INTERVALS]
    a.output.write_text(json.dumps(dict(model=str(a.model), log=str(a.log), horizon_s=a.horizon,
                                       seed=a.seed, require_both_rests=a.require_both_rests, trials=results),indent=2)+'\n')
    print(results)


if __name__ == "__main__":
    main()
