"""Separate the two loaded wrist axes on the same sixteen five-minute tipward launches."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path

from check_printed_axes import MaskedWrist
from fit_wrist_response import load
from settled_roll_study import write_rows
from train_return_axis import read

from sim.retention_contact import Contact
from sim.retention_edge_pulse import EdgePulseFeedback
from sim.retention_mjwarp import WarpRelease
from sim.retention_pulse import PulseEnv
from sim.train_retention_pulse import finish_batch, outcome

MASKS = {"fixed": (0, 0), "roll": (1, 0), "pitch": (0, 1), "both": (1, 1)}


def initialize(config):
    global env, base
    env = PulseEnv()
    base = config


def cpu(job):
    c, options, label = job
    obs, _ = env.reset(seed=c["seed"], options=options)
    actor = MaskedWrist(EdgePulseFeedback(base), MASKS[label])
    while True:
        action = actor.step(obs) if not env.hold_reason else (0, 0)
        obs, _, term, trunc, _ = env.step(action, start_pulse=actor.started == env.tick)
        if term or trunc:
            return outcome(env)


def main(out, workers):
    cfg = read(out / "base-policy.json")
    cs = {c["id"]: c for c in load(out / "loaded-cases.jsonl.gz")}
    selected = read(out / "pretilt-selection.json")
    fit = read(out.parent / "preposition/empty-pitch-fit.json")["parameters"]
    jobs = []
    row_ids = []
    initialize(cfg)
    worlds = []
    reference = {}
    for r in load(out / "pretilt-long-cpu.jsonl.gz"):
        if r["recipe"] != "trained":
            continue
        reference[r["id"], r["policy"]] = r
        if r["policy"] != "active":
            continue
        name, retained = r["id"].rsplit("/", 1)
        c = cs[name]
        fold = selected[str(3 - int(name.split("/")[1]))]
        opt = dict(
            c["options"] | fold["target"],
            empty_pitch_fit=fit,
            empty_pitch_retained=float(retained),
            contact=Contact(*c["contact"]),
            horizon=300,
        )
        env.reset(seed=c["seed"], options=opt)
        w = copy(env)
        w.m, w.d = copy(env.m), copy(env.d)
        worlds.append(w)
        for label in MASKS:
            jobs.append((c, opt, label))
            row_ids.append(r["id"])
    assert len(worlds) == 16
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(cfg,)) as pool:
        results = list(pool.map(cpu, jobs))
    actors = [MaskedWrist(EdgePulseFeedback(cfg), MASKS[label]) for _, _, label in jobs]
    batch = WarpRelease(worlds[0], len(MASKS), worlds[1:])
    finish_batch(batch, actors)
    rows = []
    for (_, _, label), i, a, b in zip(
        jobs, row_ids, results, batch.worlds, strict=True
    ):
        if label in ("fixed", "both"):
            assert (
                abs(
                    a["time_s"]
                    - reference[i, "fixed" if label == "fixed" else "active"]["time_s"]
                )
                < 1e-7
            )
        rows.append({"id": i, "policy": label, "cpu": a, "gpu": outcome(b)})
    write_rows(out / "pretilt-axes.jsonl.gz", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    main(a.out, a.workers)
