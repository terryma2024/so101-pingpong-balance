"""Replay the two recorded wrist waveforms from each stationary optical centre on the frozen surface."""

import argparse
from pathlib import Path

import check_moving_paths as replay
import check_return_corridors as prev
from check_return_momentum import init
from fit_rest_return import metrics, prepare
from settled_roll_study import write_rows
from train_guard_approach import CROSS, PRIOR
from train_return_axis import read


def jobs(out, core, methods=None):
    measurements = read(out / "rest-centres.json")
    work = []
    for n, (c, r) in prev.TRACK.items():
        centres = measurements[n]["centres"]
        for key in methods or centres:
            xy = centres[key]
            work.append(
                (
                    dict(c, position=xy),
                    core,
                    key,
                    0,
                    dict(r, pos=xy, slip_patch=prev.PATCH),
                )
            )
    return work


def main(out):
    core = init(CROSS, PRIOR, "terminal")
    work = jobs(out, core)
    result = []
    for j, b in zip(work, replay.gpu(work, prepare), strict=True):
        a = replay.cpu(j, prepare)
        for v in (a, b):
            v["segments"] = metrics(v, j[-1])
        result.append(
            {
                "method": j[2],
                "name": j[0]["name"],
                "position": j[0]["position"],
                "cpu": a,
                "gpu": b,
            }
        )
    write_rows(out / "centre-paths.jsonl.gz", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
