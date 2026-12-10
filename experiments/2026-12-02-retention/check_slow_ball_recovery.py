"""Fit a bounded change in wrist target when a displaced ball slows down."""

import argparse
import gzip
import json
from itertools import product

import numpy as np
from check_gpu_rolling_models import MOTION, PRIOR, STUDY
from check_recorded_push_feedback import evaluate, quiet_prefix_poses
from historical_releases import launches

from sim.retention_rolling_window import MotionGainController

FOLDER = STUDY / "evaluation/center-recovery/rolling-window"
MOVES = [(0, 0), *[p for p in product((-1, 0, 1), repeat=2) if any(p)]]


class SlowBallController(MotionGainController):
    def __init__(self, config):
        super().__init__(config)
        self.feature = None
        self.fast = False
        self.slow_ticks = 0
        self.first_tick = None
        self.mode = config["mode"]
        self.bank = config.get("bank")
        self.target = None

    def step(self, obs):
        t = self.tick
        action = super().step(obs)
        if t < 24 or obs[8] > 0.15:
            return action
        xy = obs[:2] * 40
        v = obs[2:4] * 80
        speed = np.linalg.norm(v)
        goal = np.rint(obs[6:8] * 32)
        if self.first_tick is None:
            self.fast |= speed > 12
            slow = self.fast and 11 <= np.linalg.norm(xy) <= 48 and speed < 9
            self.slow_ticks = self.slow_ticks + 1 if slow else 0
            if self.slow_ticks >= 3:
                self.first_tick = t
                self.feature = np.r_[xy / 18, v / 20, obs[4:8], obs[11] / 3].tolist()
                if self.bank is not None:
                    self.mode = select(self.feature, self.bank)
                self.target = goal + 18 * np.asarray(MOVES[self.mode])
        if self.first_tick is not None and self.mode and t - self.first_tick < 45:
            move = MOVES[self.mode]
            return np.where(
                np.asarray(move) != 0, np.clip(self.target - goal, -2, 2) / 2, action
            )
        return action


def score(r):
    result = r["result"]
    return (
        50 * (r["retained"] and not r["hold"])
        + 35 * result["resting_at_center"]
        - min(result["end_mm"], 65)
    )


def select(feature, bank):
    distances = np.linalg.norm(np.asarray(bank["features"]) - feature, axis=1)
    nearest = np.argsort(distances)[:5]
    weights = 1 / (0.2 + distances[nearest]) ** 2
    gains = np.average(np.asarray(bank["gains"])[nearest], axis=0, weights=weights)
    choice = int(np.argmax(gains))
    return choice if gains[choice] > 3 and distances[nearest[0]] < 1.5 else 0


def key(r):
    return tuple(r[k] for k in ("seed", "model", "pose", "spin", "recording"))


def fit(rows):
    grouped = {}
    for r in rows:
        if r["feature"] is not None:
            grouped.setdefault(key(r), {})[r["mode"]] = r
    features, gains = [], []
    for modes in grouped.values():
        if len(modes) != len(MOVES):
            continue
        base = modes[0]
        features.append(base["feature"])
        gains.append([score(modes[i]) - score(base) for i in range(len(MOVES))])
    return {"features": features, "gains": gains}


def run(stage):
    config = json.loads((FOLDER / "motion-gain-candidate.json").read_text())
    records = json.loads((PRIOR / "refined/recordings.json").read_text())
    vectors = {name: records[name]["v"] for name in MOTION}
    poses = {
        r["recording"]: r["options"]
        for r in launches()
        if r["within_controller_window"] and not r["moving"]
    }
    poses.update(quiet_prefix_poses())
    with gzip.open(PRIOR / "refined/sweep.json.gz") as f:
        models = {r["id"]: r["physics"] for r in json.load(f)["candidates"]}
    modes = range(len(MOVES)) if stage == "fit" else (0, -1)
    bank = None
    if stage != "fit":
        with gzip.open(FOLDER / "slow-recovery-fit.json.gz") as f:
            bank = fit(json.load(f))
    splits = (
        ((1317, 773), (1318, 1553)) if stage == "fit" else ((1318, 773), (1317, 1553))
    )
    horizon, roll_gain = 15, 1.0
    if stage == "directions":
        # Select from the independent late wrist replay. Challenge the policy on all bearings.
        splits = ((151, 2011),)
        vectors = {
            f"{speed}-{angle}": (
                speed * np.cos(angle * np.pi / 4),
                speed * np.sin(angle * np.pi / 4),
            )
            for speed in (20, 35)
            for angle in range(8)
        }
        horizon, roll_gain = 30, 0.92
    rows = []
    for model, seed in splits:
        for mode in modes:
            actors = []

            def factory(cfg, actors=actors):
                actor = SlowBallController(cfg)
                actors.append(actor)
                return actor

            results = list(
                evaluate(
                    model,
                    models[model],
                    poses,
                    vectors,
                    dict(config, mode=mode, bank=bank if mode == -1 else None),
                    horizon,
                    seed,
                    controller=factory,
                    roll_angle_gain=roll_gain,
                )
            )
            for r, a in zip(results, actors, strict=True):
                if r["active"]:
                    rows.append(
                        dict(
                            r,
                            mode=mode,
                            selected=a.mode,
                            feature=a.feature,
                            triggered=a.first_tick,
                        )
                    )
            print(stage, model, mode, flush=True)
    (FOLDER / f"slow-recovery-{stage}.json.gz").write_bytes(
        gzip.compress(json.dumps(rows).encode(), mtime=0)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "transfer", "directions"))
    run(parser.parse_args().stage)
