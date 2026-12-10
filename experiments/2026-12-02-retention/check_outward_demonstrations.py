"""Train a motion-triggered wrist response from two measured return trajectories."""

import argparse
import gzip
import json

import numpy as np
from check_gpu_rolling_models import MOTION, PRIOR
from check_recorded_push_feedback import evaluate, quiet_prefix_poses
from check_slow_ball_recovery import FOLDER, key, score, select
from current_motion_fit import DATA
from fit_outward_choice import choose
from historical_releases import launches

from sim.retention_rolling_window import MotionGainController


def demonstrations():
    signals = []
    for name, phase, after in (
        ("nov30-finish-real", "restart", 1),
        ("nov30-continuous-right-real", "feedback", 1.5),
    ):
        with np.load(DATA / (name + ".npz")) as tape:
            t = tape["host_s"] - tape["action_start_host_s"]
            phases = tape["phase"]
            begins = np.r_[True, phases[1:] != phases[:-1]]
            start = np.flatnonzero((t > after) & begins & (phases == phase))[0]
            goals = np.column_stack([tape["goal"], tape["pitch_goal"]])
            ticks = t[start] + np.arange(30) / 30
            indices = np.searchsorted(t, ticks, side="right") - 1
            signals.append((goals[start - 1], goals[indices]))
    return signals


class DemonstrationController(MotionGainController):
    def __init__(self, config):
        super().__init__(config)
        self.signals = config["signals"]
        self.bank = config.get("bank")
        self.mode = config["mode"]
        self.first_tick = None
        self.trigger = None
        self.feature = None
        self.selections = []
        self.quiet = 0
        self.armed = True

    def step(self, obs):
        tick = self.tick
        action = super().step(obs)
        xy = obs[:2] * 40
        velocity = obs[2:4] * 80
        radius = np.linalg.norm(xy)
        fresh = obs[8] < 0.15
        self.quiet = self.quiet + 1 if fresh and np.linalg.norm(velocity) < 3 else 0
        if not self.armed and tick - self.trigger >= 45 and self.quiet >= 25:
            self.armed = True
        counts = np.rint([2089 + 3 * obs[10], 2344 + 3 * obs[11]]) + np.rint(
            32 * obs[6:8]
        )
        if (
            self.armed
            and fresh
            and tick >= 24
            and radius < 35
            and xy @ velocity > 8 * max(1, radius)
        ):
            self.armed = False
            self.trigger = tick
            feature = np.r_[xy / 18, velocity / 30, obs[4:8], obs[11] / 3].tolist()
            if self.first_tick is None:
                self.first_tick = tick
                self.feature = feature
            if self.bank is not None:
                if "rule" in self.bank:
                    self.mode = choose(feature, self.bank)
                else:
                    self.mode = select(feature, self.bank)
            self.selections.append([tick, self.mode])
            self.initial = counts
        if (
            self.trigger is not None
            and tick - self.trigger < 30
            and self.mode
            and fresh
        ):
            reference, path = self.signals[(self.mode - 1) // 2]
            target = path[tick - self.trigger]
            if self.mode % 2:
                target = self.initial + target - reference
            return np.clip(target - counts, -2, 2) / 2
        return action


def fit(rows):
    groups = {}
    for row in rows:
        if row["feature"] is not None:
            groups.setdefault(key(row), {})[row["mode"]] = row
    groups = [g for g in groups.values() if len(g) == 5]
    return {
        "features": [g[0]["feature"] for g in groups],
        "gains": [[score(g[i]) - score(g[0]) for i in range(5)] for g in groups],
    }


def run(stage, choice=False):
    config = json.loads((FOLDER / "motion-gain-candidate.json").read_text())
    config["signals"] = demonstrations()
    models = {
        r["id"]: r["physics"]
        for r in json.loads(
            gzip.decompress((PRIOR / "refined/sweep.json.gz").read_bytes())
        )["candidates"]
    }
    records = json.loads((PRIOR / "refined/recordings.json").read_text())
    vectors = {n: records[n]["v"] for n in MOTION}
    poses = {
        r["recording"]: r["options"]
        for r in launches()
        if r["within_controller_window"] and not r["moving"]
    }
    poses.update(quiet_prefix_poses())
    modes = range(5) if stage == "fit" else (0, -1)
    bank = None
    splits = [(1317, 773), (1318, 1553)]
    horizon, gain = 15, 1.0
    if stage != "fit":
        bank = fit(
            json.loads(
                gzip.decompress((FOLDER / "outward-demo-fit.json.gz").read_bytes())
            )
        )
        splits = [(1318, 773), (1317, 1553)]
    if stage == "directions":
        splits = [(151, 2011)]
        vectors = {
            f"{s}-{a}": (s * np.cos(a * np.pi / 4), s * np.sin(a * np.pi / 4))
            for s in (20, 35)
            for a in range(8)
        }
        horizon, gain = 30, 0.92
    if choice:
        bank = json.loads((FOLDER / "outward-choice.json").read_text())
    rows = []
    for model, seed in splits:
        for mode in modes:
            actors = []

            def factory(cfg, actors=actors):
                p = DemonstrationController(cfg)
                actors.append(p)
                return p

            rs = list(
                evaluate(
                    model,
                    models[model],
                    poses,
                    vectors,
                    dict(config, mode=mode, bank=bank if mode == -1 else None),
                    horizon,
                    seed,
                    controller=factory,
                    roll_angle_gain=gain,
                )
            )
            rows.extend(
                dict(r, mode=mode, feature=a.feature, selections=a.selections)
                for r, a in zip(rs, actors, strict=True)
                if r["active"]
            )
            print(stage, model, mode, flush=True)
    (FOLDER / f"outward-{'choice' if choice else 'demo'}-{stage}.json.gz").write_bytes(
        gzip.compress(json.dumps(rows).encode(), mtime=0)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "transfer", "directions"))
    parser.add_argument("--choice", action="store_true")
    args = parser.parse_args()
    run(args.stage, args.choice)
