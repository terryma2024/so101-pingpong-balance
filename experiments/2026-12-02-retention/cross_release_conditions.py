"""Cross the two archived resting ball placements, wrist waveforms and measured grade offsets in passive replay."""

import argparse
import itertools
import json
from copy import copy
from pathlib import Path

import check_moving_paths as replay
import check_return_corridors as prev
import numpy as np
from check_return_momentum import init
from fit_rest_return import EARLY, MOVING, STEP, prepare
from settled_roll_study import write_rows

from sim.retention_mjwarp import WarpRelease
from sim.train_retention_pulse import outcome


def curve(world, path, duration, fell):
    return {
        "after_command_s": duration + world.capture_start,
        "fell": bool(fell),
        "xy_mm": path,
    }


def main(out, prior, surface):
    prefix = "crossed" if surface == "central" else surface + "-crossed"
    core = init(out, prior, surface)
    side = json.loads((MOVING / "moving-side.json").read_bytes())
    jobs = []
    meta = []
    for origin, motion, grade in itertools.product((EARLY, STEP), repeat=3):
        a, r = prev.TRACK[motion]
        o, p = prev.TRACK[origin]
        _, g = prev.TRACK[grade]
        frame_xy = {v["frame"]: v["xy"] for v in side[origin]["rows"]}
        for k, xy in [
            ("median", o["position"]),
            *[(str(i), frame_xy[i]) for i in p["prefix_frames"]],
        ]:
            c = dict(a, position=xy)
            ref = dict(
                r,
                pos=xy,
                observed_grade_delta=g["observed_grade_delta"],
                slip_patch=prev.PATCH,
                horizon=6.0 - r["start_s"],
            )
            jobs.append((c, core, 0, 0, ref))
            meta.append(
                {
                    "origin": origin,
                    "motion": motion,
                    "grade": grade,
                    "placement": k,
                    "xy": xy,
                }
            )
    result = []
    for begin in range(0, len(jobs), 12):
        subs = jobs[begin : begin + 12]
        cpu = []
        sources = []
        for j in subs:
            e = prepare(j)
            replay.impose(e)
            path = [j[0]["position"]]
            try:
                while True:
                    _, _, fell, end, _ = e.step((0, 0))
                    path.append(e.truth[-1].tolist())
                    if fell or end:
                        break
                cpu.append(curve(e, path, e.fall_s if fell else e.horizon_s, fell))
            finally:
                del e._wrist_motion
            e = prepare(j)
            s = copy(e)
            s.m, s.d = copy(e.m), copy(e.d)
            sources.append(s)
        batch = WarpRelease(sources[0], 1, sources[1:])
        for w in batch.worlds:
            replay.impose(w)
        paths = [[j[0]["position"]] for j in subs]
        while not batch.done.all():
            live = np.flatnonzero(~batch.done)
            batch.step([(0, 0)] * len(subs), [False] * len(subs))
            for i in live:
                paths[i].append(batch.worlds[i].truth[-1].tolist())
        for i, w in enumerate(batch.worlds):
            res = outcome(w)
            result.append(
                dict(
                    meta[begin + i],
                    cpu=cpu[i],
                    gpu=curve(w, paths[i], res["time_s"], not res["censored"]),
                )
            )
    write_rows(out / f"{prefix}-releases.jsonl.gz", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--prior", type=Path, default=MOVING.parent / "entry-motion6")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--distal", dest="surface", action="store_const", const="tip")
    group.add_argument(
        "--contact", dest="surface", action="store_const", const="contact"
    )
    group.add_argument(
        "--refined", dest="surface", action="store_const", const="refined-contact"
    )
    group.add_argument(
        "--terminal", dest="surface", action="store_const", const="terminal"
    )
    p.set_defaults(surface="central")
    a = p.parse_args()
    main(a.out, a.prior, a.surface)
