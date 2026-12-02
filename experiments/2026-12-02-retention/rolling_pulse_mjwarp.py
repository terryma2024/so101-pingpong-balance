"""Replay a measured moving-ball state and its camera history on paired CPU and MJWarp lanes."""

import argparse
import gzip
import itertools
import json
from copy import copy
from pathlib import Path

import numpy as np
from fit_rolling_paths import LIFTED, PREVIOUS
from recorded_takeover import init_worker, prepare_takeover, replay
from train_camera_feedback import save
from train_rolling_feedback import SEEDS

from sim.retention_mjwarp import WarpRelease
from sim.train_retention_pulse import finish_batch, outcome


def main(out):
    init_worker()
    ranks = {}
    for s in SEEDS:
        selection = json.loads((out / f"selection-{s}.json").read_bytes())
        ranks[s] = selection["scores"][selection["selected"]]
    primary = min(ranks, key=ranks.get)
    config = json.loads((out / f"guarded-{primary}.json").read_bytes())
    choices = [("parent", dict(config, enabled=False)), (str(primary), config)]
    with gzip.open(out / "refined/sweep.json.gz") as f:
        rows = json.load(f)["candidates"]
    models = {
        r["id"]: r["physics"] for r in rows if r["id"] in selection["reserved_physics"]
    }
    (anchor,) = [
        c
        for c in json.loads((PREVIOUS / "takeover-states.json").read_bytes())
        if c["name"] == LIFTED
    ]
    sources, actors, cpu = [], [], []
    for m, p in models.items():
        for spin, delay in itertools.product((0.0, 1.0), (0, 1, 2)):
            for j, (label, cfg) in enumerate(choices):
                task = (anchor, p, m, spin, delay, label, cfg)
                cpu.append(replay(task, condition_deadband=True))
                env, actor, obs, _ = prepare_takeover(task, condition_deadband=True)
                np.testing.assert_allclose(env.obs(), obs, atol=1e-6)
                actors.append(actor)
                if j == 0:
                    src = copy(env)
                    src.m, src.d = copy(env.m), copy(env.d)
                    sources.append(src)
    batch = WarpRelease(sources[0], len(choices), sources[1:])
    finish_batch(batch, actors)
    data = [
        {"cpu": row, "gpu": outcome(w)}
        for row, w in zip(cpu, batch.worlds, strict=True)
    ]
    save(out / "mjwarp.json", {"horizon_s": 60, "primary": primary, "rows": data})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
