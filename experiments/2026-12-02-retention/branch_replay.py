"""Evaluate measured-camera feedback followed by one of the successful dev4 wrist sequences."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sim.retention_contact import Contact
from sim.retention_pulse import LaunchPulseController, PulseEnv

ROOT = Path(__file__).resolve().parent


class BranchController(LaunchPulseController):
    def __init__(self, gains, seq, decision_tick, selector=None):
        super().__init__(gains)
        self.decision = decision_tick
        self.features = None
        self.initial_pos = None
        self.selector = selector
        self.set_sequence(seq)

    def set_sequence(self, seq):
        self.seq = seq
        if seq is not None:
            self.deadlines = np.cumsum(np.array(seq[1:7]).reshape(2, 3), axis=1)
            self.targets = np.array(seq[7:]).reshape(2, 4)

    def step(self, obs):
        tick = self.tick
        pos = obs[:2] * 40.0
        if self.initial_pos is None:
            self.initial_pos = pos.copy()
        if tick == self.decision:
            self.features = np.r_[
                obs[:12],
                (pos - self.initial_pos) / 10.0,
                float(self.started is not None),
            ].tolist()
            if self.selector is not None:
                self.set_sequence(self.selector(self.features))
        action = super().step(obs)
        if tick < self.decision or self.seq is None:
            return action
        target = self.targets[np.arange(2), (tick >= self.deadlines).sum(axis=1)]
        start = np.rint(obs[10:12] * 3 + [2089, 2344])
        goal = start + np.rint(obs[6:8] * 32)
        action[0] = np.clip(target[0] - goal[0], -2, 2) / 2
        # The camera feedback owns pulse admission and its recorded return to 2315.
        if self.started is not None and tick >= self.started + 10:
            action[1] = np.clip(target[1] - goal[1], -2, 2) / 2
        return action


def init(model_path=None):
    global env, gains, bank, model
    model = json.loads(model_path.read_text()) if model_path else None
    env = PulseEnv()
    gains = json.loads((ROOT / "launch-pulse-policy/s1-12.json").read_text())["gains"]
    bank = {
        r["id"]: r["sequence"]
        for r in json.loads(
            (ROOT / "evaluation/loaded-pulse-feasibility.json").read_text()
        )
        if r["seconds"] == 60 and not r["latched_low"]
    }


def replay(job):
    case, option, at = job
    selected = None

    def select(features):
        nonlocal selected
        node = model["tree"]
        while "action" not in node:
            node = (
                node["left"]
                if features[node["feature"]] <= node["threshold"]
                else node["right"]
            )
        selected = model["options"][node["action"]]
        return bank[selected] if selected is not None else None

    ctrl = BranchController(gains, bank.get(option), at, select if model else None)
    env.reset(
        seed=case["seed"],
        options=dict(case["options"], contact=Contact(*case["contact"])),
    )
    while True:
        action = (0, 0) if env.hold_reason else ctrl.step(env.obs())
        _, _, fall, timeout, _ = env.step(action, start_pulse=ctrl.started == env.tick)
        if fall or timeout:
            return {
                "case": case["id"],
                "at": at,
                "option": selected if model else option,
                "time_s": env.horizon_s if timeout else env.fall_s,
                "full60": bool(timeout and not env.latched_low),
                "latched_low": bool(env.latched_low),
                "features": ctrl.features,
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--model",
        type=Path,
        help="evaluate one frozen causal selector on all dev5 releases",
    )
    args = parser.parse_args()
    init(args.model)
    cases = json.loads(
        gzip.decompress(
            (ROOT / "launch-pulse-policy/dev.manifest.json.gz").read_bytes()
        )
    )["cases"]
    jobs = (
        (c, opt, at)
        for c in cases
        if c["group"] == "combined"
        for at in (6, 12)
        for opt in bank
    )
    if model:
        if model["options"] != [None, *bank]:
            raise ValueError("option bank differs from training")
        jobs = ((c, None, model["decision_tick"]) for c in cases)
    with (
        args.out.open("x") as f,
        ProcessPoolExecutor(20, initializer=init, initargs=(args.model,)) as pool,
    ):
        for r in pool.map(replay, jobs, chunksize=2):
            print(json.dumps(r, allow_nan=False), file=f, flush=True)
