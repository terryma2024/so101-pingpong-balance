"""Initialize a two-wrist actor by distilling the existing speed brake; PPO then updates all weights."""

import sys

import numpy as np
import torch

from sim.retention_env import DATA, HISTORY


def initialize(actor, seed, device):
    sys.path.insert(0, str(DATA))
    from retention_screen import brake_target

    rng = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(actor.parameters(), lr=0.001)
    for _ in range(700):
        n = 512
        pos = rng.uniform(-35, 35, (n, 2))
        vel = rng.normal(0, 34, (n, 2))
        quiet = rng.random(n) < 0.35
        vel[quiet] *= 0.04
        start = np.column_stack([rng.integers(2089, 2091, n), np.full(n, 2344)])
        enc = start + rng.integers(-9, 10, (n, 2))
        goal = np.clip(
            enc + rng.integers([-12, -34], [14, 5], (n, 2)), [2076, 2314], [2106, 2354]
        )
        samples = [(t, pos + t * vel) for t in (-0.2, -0.1, 0.0)]
        target, _ = brake_target(samples, start, enc, goal, rng.random(n) < 0.65, 0.37)
        action = np.clip(target - goal, -2, 2) / 2
        obs = np.column_stack(
            [
                pos / 40,
                vel / 80,
                (enc - start) / 12,
                (goal - start) / 32,
                rng.uniform(0.04, 0.15, n),
                np.ones(n),
                (start - [2089, 2344]) / 3,
                rng.integers(-2, 3, (n, HISTORY * 2)) / 2,
            ]
        )
        x = torch.as_tensor(obs, device=device, dtype=torch.float32)
        y = torch.as_tensor(action, device=device, dtype=torch.float32)
        loss = (actor(x) - y).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return float(loss.detach())
