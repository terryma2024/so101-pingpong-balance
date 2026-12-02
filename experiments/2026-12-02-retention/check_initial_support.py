"""Measure the launch contact gap and test support projection and longer observed pre-command rest."""

import argparse
from pathlib import Path

import check_moving_paths as replay
import mujoco
import numpy as np
from check_guard_centres import jobs
from check_return_momentum import init
from fit_rest_return import metrics, prepare
from settled_roll_study import write_rows
from train_guard_approach import CROSS, PRIOR


def contacts(e):
    return [
        float(c.dist)
        for c in e.d.contact
        if e.ball_geom in c.geom and any(g in e.support_ids for g in c.geom)
    ]


def set_contact(e):
    normal = e.blade_frame()[1]
    p = e.d.qpos[e.ball_qadr : e.ball_qadr + 3]
    origin = p.copy()

    def penetration(z):
        p[:] = origin + z * normal
        mujoco.mj_forward(e.m, e.d)
        ds = contacts(e)
        return bool(ds and min(ds) <= 0)

    lo, hi = -0.002, 0.002
    if not penetration(lo) or penetration(hi):
        raise ValueError("support bracket does not straddle the ball")
    for _ in range(18):
        mid = (lo + hi) / 2
        if penetration(mid):
            lo = mid
        else:
            hi = mid
    penetration(lo)
    return lo


def setup(job):
    e = prepare(job)
    if job[-1]["exact_support"]:
        set_contact(e)
    return e


def main(out):
    core = init(CROSS, PRIOR, "terminal")
    inputs = jobs(out, core, ("old-early", "wrist-early", "physical-early"))
    work = []
    meta = []
    for c, p, key, spin, r in inputs:
        env = prepare((c, p, key, spin, r))
        penetration = contacts(env)
        lift = set_contact(env) * 1000
        for start in (-0.4, -0.9):
            t = r["start_s"] - start
            bounds = (
                None if r["bounds"] is None else (np.array(r["bounds"]) + t).tolist()
            )
            for project in (False, True):
                ref = dict(
                    r,
                    start_s=start,
                    times=(np.array(r["times"]) + t).tolist(),
                    bounds=bounds,
                    horizon=r["horizon"] + t,
                    exact_support=project,
                )
                work.append((dict(c, receipt_s=start), p, key, spin, ref))
                meta.append(
                    {
                        "name": c["name"],
                        "method": key,
                        "start_s": start,
                        "projected": project,
                        "original_distances_mm": (
                            np.array(penetration) * 1000
                        ).tolist(),
                        "motion_to_contact_mm": lift,
                    }
                )
    result = []
    for i in range(0, len(work), 12):
        part = work[i : i + 12]
        for j, b, m in zip(
            part, replay.gpu(part, setup), meta[i : i + 12], strict=True
        ):
            a = replay.cpu(j, setup)
            for v in (a, b):
                t = np.array(j[-1]["times"]) + j[-1]["start_s"]
                v["precommand_max_motion_mm"] = float(
                    np.linalg.norm(
                        np.array(v["prediction"][1:])[t <= 0] - j[0]["position"], axis=1
                    ).max()
                )
                v["segments"] = metrics(v, j[-1])
            result.append(dict(m, cpu=a, gpu=b))
    write_rows(out / "rest-support.jsonl.gz", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
