"""Replay measured wrist motion at three integration rates with an unchanged 30 Hz encoder clock."""

import argparse
from pathlib import Path

import check_moving_paths as replay
import fit_interior_tilt as still
import numpy as np
from fit_rest_return import prepare
from fit_rest_uncertainty import compact, init, jobs
from settled_roll_study import write_rows
from train_return_axis import read


def configure(out, hz, fixed):
    init(out)
    e = still.ENV
    e.m.opt.timestep = 1 / hz
    e.n_substeps = hz // 30
    if fixed:
        # At 480 Hz MuJoCo clamps positive contact time constants to at least two substeps.
        tc = e.m.geom_solref[:, 0]
        np.copyto(tc, 2 / 480, where=(0 < tc) & (tc < 2 / 480))


def main(out):
    fit = read(out / "uncertainty-fit.json")
    result = []
    for hz in (480, 960, 1920):
        for fixed in [False] if hz == 480 else [False, True]:
            configure(out, hz, fixed)
            work = [
                (i, j)
                for i in dict.fromkeys([0, fit["selected"]])
                for j in jobs(
                    fit["params"][i], ("old-early", "wrist-early", "physical-late")
                )
            ]
            for (i, j), b in zip(
                work, replay.gpu([j for _, j in work], prepare), strict=True
            ):
                a = replay.cpu(j, prepare)
                result.append(
                    {
                        "id": i,
                        "hz": hz,
                        "fixed_time_constant": fixed,
                        "start_s": j[-1]["start_s"],
                        "cpu": compact(a, j),
                        "gpu": compact(b, j),
                    }
                )
    write_rows(out / "timestep.jsonl.gz", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
