"""Initialize five-axis PPO from the measured MuJoCo tray's local gravity response."""
import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch

from sim.fan_recovery import FanRecoveryEnv
from sim.ppo import ActorCritic


def gravity_jacobian(env):
    q = env.d.qpos.copy()
    columns = []
    for joint in env.q_adr:
        samples = []
        for sign in (-1, 1):
            env.d.qpos[:] = q
            env.d.qpos[joint] += sign * .001
            mujoco.mj_forward(env.m, env.d)
            _, _, u, w = env.blade_frame()
            samples.append(env.m.opt.gravity @ np.stack([u, w]).T)
        columns.append((samples[1] - samples[0]) / .002)
    env.d.qpos[:] = q
    mujoco.mj_forward(env.m, env.d)
    return np.stack(columns, axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--span-deg", type=float, default=2.5)
    parser.add_argument("--step-rad", type=float, default=.006)
    args = parser.parse_args()
    torch.manual_seed(6219)
    torch.set_num_threads(2)
    source = torch.load(args.source, map_location="cpu", weights_only=True)
    env = FanRecoveryEnv(ball_noise=0)
    env.reset(seed=28)
    # A hollow ball accelerates at 3/5 of the downslope gravity. Weight joint
    # travel so that the wrists contribute most of the change in tray angle.
    jac = .6 * gravity_jacobian(env)
    mobility = np.diag([.15, .18, .28, 1., 1.])
    inverse = mobility @ jac.T @ np.linalg.inv(jac @ mobility @ jac.T)
    env.close()
    inverse = torch.as_tensor(inverse.T / np.radians(args.span_deg), dtype=torch.float32)
    model = ActorCritic(34, balanced_commands=True)
    opt = torch.optim.Adam(model.actor.parameters(), lr=.001)
    for _ in range(420):
        state = torch.randn(512, 29) * .2
        state[:, :2] *= .8
        state[:, 2:4] *= .5
        acceleration = -(24 * .08 * state[:, :2] + 7 * .5 * state[:, 2:4])
        wanted = torch.tanh(acceleration @ inverse)
        mean = torch.tanh(model.actor(state) - model.actor(torch.zeros(29)))
        loss = (mean - wanted).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    source["model"] = model.state_dict()
    source["args"] = dict(source["args"], command_span_deg=args.span_deg, action_scale=args.step_rad)
    source.update(iter=0, steps=0)
    torch.save(source, args.output)
    print(f"five-axis initialization MSE {loss.item():.6f}")


if __name__ == "__main__":
    main()
