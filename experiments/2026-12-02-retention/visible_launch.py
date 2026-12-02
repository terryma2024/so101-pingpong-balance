"""Paired replay of a pulse veto based on the timestamp of the first visible motion."""

import argparse
import gzip
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from preload_release import preload
from roll_authority_policy import ROOT
from train_endpoint import Choice, run

from sim.retention_pulse import PulseEnv
from sim.retention_sequence import SequencePolicy


class ObservedLaunch:
    def __init__(self, actor):
        self.actor = actor
        self.frames = deque(maxlen=2)
        self.first = None
        self.vetoes = 0

    @property
    def started(self):
        return self.actor.started

    @property
    def option(self):
        return getattr(self.actor, "option", None)

    @property
    def options(self):
        return getattr(self.actor, "options", [None])

    def step(self, obs):
        tick = self.actor.tick
        xy = obs[:2] * 40
        stamp = tick / 30 - float(obs[8])
        if self.first is None:
            self.first = xy.copy()
        if stamp > 0 and (not self.frames or stamp > self.frames[-1][0] + 1.0e-5):
            self.frames.append((stamp, xy.copy()))
        action = self.actor.step(obs)
        if self.actor.started != tick or np.linalg.norm(self.first) <= 10:
            return action
        allowed = False
        if len(self.frames) == 2:
            (t0, x0), (t1, x1) = self.frames
            # Check both the motion since release and the latest inter-frame motion.
            horizon = 0.30 + max(0, obs[8])
            speeds = [(x1 - self.first) / t1, (x1 - x0) / (t1 - t0)]
            allowed = all(np.linalg.norm(x1 + horizon * v) < 36 for v in speeds)
        if not allowed:
            self.actor.started = None
            action[1] = 0.0  # the waveform can only be requested from 2315
            self.vetoes += 1
        return action


def init(checkpoint, mode):
    global env, config, admission
    admission = mode
    env = PulseEnv()
    config = json.loads(checkpoint.read_text())


def replay(case):
    actor = (
        SequencePolicy(config)
        if config.get("kind") == "sequence-pulse-v1"
        else Choice(tree=config["tree"])
    )
    guarded = ObservedLaunch(actor) if admission == "visible" else actor
    prepare = (lambda env: preload(env, "pitch")) if admission == "preload" else None
    row = run(env, case, guarded, prepare=prepare)
    return dict(
        row,
        vetoes=getattr(guarded, "vetoes", 0),
        stop=env.hold_reason,
        pulse=env.pulse_start,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "launch-pulse-policy/dev.manifest.json.gz",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--mode", choices=("visible", "preload"), default="visible")
    args = p.parse_args()
    cases = json.loads(gzip.decompress(args.manifest.read_bytes()))["cases"]
    with (
        args.out.open("x") as f,
        ProcessPoolExecutor(
            args.workers, initializer=init, initargs=(args.checkpoint, args.mode)
        ) as pool,
    ):
        for row in pool.map(replay, cases, chunksize=2):
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
