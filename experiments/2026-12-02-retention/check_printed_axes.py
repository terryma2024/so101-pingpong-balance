"""Mask each wrist in turn on the same camera and angular states as the closest-track comparison."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path

import numpy as np
from recorded_takeover import init_worker, prepare_takeover
from settled_roll_study import write_rows
from train_empty_level import EDGE

from sim.retention_mjwarp import WarpRelease
from sim.train_retention_pulse import finish_batch, outcome


class MaskedWrist:
    def __init__(self, actor, mask, frames=1):
        self.actor = actor
        self.mask = np.asarray(mask)
        self.remaining = frames if frames > 1 else 0
        self.waited = 0
        self.latest = -np.inf

    @property
    def started(self):
        if not self.mask[1] or self.actor.started is None:
            return None
        return self.waited + self.actor.started

    def step(self, obs):
        if self.remaining:
            stamp = self.waited / 30 - float(obs[8])
            if stamp > self.latest + 1e-5:
                self.remaining -= 1
                self.latest = stamp
            if self.remaining:
                self.actor.warm(obs)
                self.waited += 1
                return np.zeros(2)
        return np.asarray(self.actor.step(obs)) * self.mask


def prepare(job):
    task, mask = job
    e, actor, obs, _ = prepare_takeover(task, condition_deadband=True, horizon=300)
    return e, MaskedWrist(actor, mask[:2], mask[2] if len(mask) > 2 else 1), obs


def cpu(job):
    e, actor, obs = prepare(job)
    while True:
        action = actor.step(obs) if not e.hold_reason else (0, 0)
        obs, _, fell, end, _ = e.step(action, start_pulse=actor.started == e.tick)
        if fell or end:
            return outcome(e)


def paired_axes(cases, cfg, workers, reference=None, *, wait_frames=None):
    masks = {"fixed": (0, 0), "roll": (1, 0), "pitch": (0, 1), "both": (1, 1)}
    if reference is not None:
        masks["reference"] = (1, 1)
    if wait_frames:
        masks["wait"] = (1, 1, wait_frames)
    jobs = [
        (
            (
                c,
                physics,
                model,
                spin,
                delay,
                "base",
                reference if name == "reference" else cfg,
            ),
            mask,
        )
        for c, physics, model, spin, delay in cases
        for name, mask in masks.items()
    ]
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        a = list(pool.map(cpu, jobs))
    init_worker()
    sources, actors = [], []
    for j, job in enumerate(jobs):
        e, actor, _ = prepare(job)
        actors.append(actor)
        if j % len(masks) == 0:
            src = copy(e)
            src.m, src.d = copy(e.m), copy(e.d)
            sources.append(src)
    batch = WarpRelease(sources[0], len(masks), sources[1:])
    finish_batch(batch, actors)
    b = [outcome(w) for w in batch.worlds]
    rows = [
        {
            "draw": i // len(masks),
            "axes": list(masks)[i % len(masks)],
            "cpu": x,
            "gpu": y,
        }
        for i, (x, y) in enumerate(zip(a, b, strict=True))
    ]
    return rows


def main(out, workers):
    cohort = json.loads((out / "closest-holdout.json").read_bytes())
    model = cohort["model"]
    physics = json.loads((out / "refinement.json").read_bytes())["models"][model]
    cfg = json.loads(EDGE.read_bytes())
    cases = [
        (c["anchor"], physics, model, c["spin"], c["delay"]) for c in cohort["cases"]
    ]
    rows = paired_axes(cases, cfg, workers)
    with gzip.open(out / "closest-long.jsonl.gz") as f:
        orig = [r for r in map(json.loads, f) if r["cpu"]["policy"] == "base"]
    for old, both in zip(orig, [r for r in rows if r["axes"] == "both"], strict=True):
        for key in ("cpu", "gpu"):
            assert abs(old[key]["time_s"] - both[key]["time_s"]) < 1e-6
            assert old[key]["pulse_tick"] == both[key]["pulse_tick"]
    write_rows(out / "closest-axes.jsonl.gz", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    main(a.out, a.workers)
