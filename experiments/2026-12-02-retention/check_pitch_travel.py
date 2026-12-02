"""Measure upward register travel in recorded staircases and at matched simulated release encoders."""

import argparse
from pathlib import Path

import numpy as np
from fit_loaded_response import HELD, TRAIN, data
from preposition_pitch_fit import traces
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_projected_roll import init_generic
from train_return_axis import hard
from train_wrist_response import base

from sim import eval_retention as ev
from sim.retention_contact import Contact


def staircases():
    rows = []
    files = [(name, "loaded", *data(name)) for name in (*TRAIN, *HELD)]
    files.extend(traces())
    for name, sequence, t, g, y in files:
        changes = np.flatnonzero(np.diff(g) != 0) + 1
        if not len(changes):
            continue
        sign = np.sign(np.diff(g)[changes - 1])
        splits = (np.diff(sign) != 0) | (np.diff(t[changes]) > 0.12)
        for part in np.split(changes, np.flatnonzero(splits) + 1):
            a, b = part[0] - 1, part[-1]
            if g[b] - g[a] < 6:
                continue
            end = b
            while end + 1 < len(g) and g[end + 1] == g[b] and t[end + 1] - t[b] <= 0.2:
                end += 1
            windows = {}
            for gap in (10, 4, 0):
                ix = np.flatnonzero(g[a : b + 1] >= y[a] - gap)
                if len(ix) and g[a] <= y[a] - gap:
                    j = a + ix[0]
                    up = np.flatnonzero(y[j : end + 1] >= y[j] + 2)
                    windows[gap] = {
                        "seconds": float(t[j]),
                        "goal": int(g[j]),
                        "encoder": int(y[j]),
                        "to_two": float(t[j + up[0]] - t[j]) if len(up) else None,
                    }
            if windows:
                rows.append(
                    {
                        "name": name,
                        "sequence": sequence,
                        "start_s": float(t[a]),
                        "start_goal": int(g[a]),
                        "end_goal": int(g[b]),
                        "initial": int(y[a]),
                        "end": int(y[end]),
                        "gaps": windows,
                    }
                )
    return rows


def travel(c, recipe):
    env = ev.ENV
    cfg = dict(
        c["options"],
        contact=Contact(*c["contact"]),
        empty_wrist_directions=[0, -1],
        **recipe,
    )
    env.reset(seed=c["seed"], options=cfg)
    initial = round(env.enc[1])
    goal = int(env.goal[1])
    reads = []
    for _ in range(24):
        env.enc += env._command_wrist([0, 1])
        reads.append(round(env.enc[1]) - initial)
    changed = np.flatnonzero(np.array(reads) >= 2)
    return {
        "initial": initial,
        "goal": goal,
        "rise_tick": int(changed[0] + 1) if len(changed) else None,
        "delta_at_6": reads[5],
        "stop": env.hold_reason,
    }


def main(out):
    save(out / "recorded-staircases.json", staircases())
    init_generic([("base", base())])
    rows = []
    for c in hard(652939, 72, 60):
        options = {
            "base": {},
            **{str(g): {"empty_pitch_ready_gap": g} for g in (0, 4, 10)},
        }
        rows.append(
            {
                "id": c["id"],
                "delay": c["options"]["pitch_delay_ticks"],
                "travel": {k: travel(c, spec) for k, spec in options.items()},
            }
        )
    write_rows(out / "rise-time.jsonl.gz", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
