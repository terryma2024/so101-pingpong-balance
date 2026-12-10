"""Load the PPO controller and query its action. Shared by the viewer, the evals and hardware/run_real.py."""
from __future__ import annotations

import numpy as np
import torch

from sim.ppo import ActorCritic


def load_controller(path) -> ActorCritic:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    obs_dim = next(v for k, v in ck["model"].items() if k.startswith("actor") and k.endswith("weight")).shape[1]
    args = ck.get("args", {})
    span = args.get("command_span_deg", 0)
    if span and not (args.get("fan_recovery") and np.isfinite(span)
                     and 0 < args["action_scale"] <= np.radians(span)):
        raise ValueError("invalid five-axis handover command range")
    raw_increment = args.get("raw_increment", False)
    if raw_increment and not span:
        raise ValueError("raw handover increments require a command span")
    ratio = float(np.radians(span)/args["action_scale"]) if raw_increment else 0.
    if raw_increment:
        obs_dim -= 5
    ac = ActorCritic(obs_dim + (5 if span else 0), balanced_commands=bool(span), increment_ratio=ratio)
    ac.load_state_dict(ck["model"])
    extra = 7 if args.get("tracking_obs") else 0
    ac.act_hist, remainder = divmod(obs_dim - 14 - extra, 5)
    if remainder or ac.act_hist < 0 or (extra and not span):
        raise ValueError("controller observation size does not match the checkpoint settings")
    ac.train_args = ck.get("args", {})  # the env settings it was trained with (latency, servo randomization, ball noise, grip)
    if ac.train_args.get("fan_recovery"):
        scale = ac.train_args.get("action_scale", float("nan"))
        if not isinstance(scale, (int, float)) or not 0 < scale <= 0.04:
            raise ValueError("invalid five-axis recovery action scale in checkpoint")
    return ac.eval()


@torch.no_grad()
def controller_action(ac: ActorCritic, tobs: np.ndarray) -> np.ndarray:
    """The controller's mean action (no exploration noise), clipped to the env's range."""
    return np.clip(ac.dist(torch.as_tensor(tobs[None], dtype=torch.float32)).mean[0].numpy(), -1, 1)
