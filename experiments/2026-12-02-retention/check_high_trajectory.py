"""Score both backends against the original fixed-wrist video at its exposure times."""

import argparse
import json
from copy import copy
from pathlib import Path

import numpy as np
from fit_high_release import task
from train_camera_feedback import save
from train_empty_level import PRIOR, init, measured_models

from sim import eval_retention as ev
from sim.retention_contact import Contact
from sim.retention_mjwarp import WarpRelease


def main(out):
    init()
    rec = json.loads((PRIOR / "independent-release.json").read_bytes())[
        "physics_record"
    ]
    ts, xy = np.array(rec["times"]), np.array(rec["xy"])
    trace, sources, records = [], [], []
    for m, phys in measured_models().items():
        for spin in (0, 1):
            c = task(m, phys, spin, 0, 3, {}, window=4)[0]
            opt = dict(
                c["options"],
                empty_wrist_directions=[0, 0],
                contact=Contact(*c["contact"]),
            )
            e = ev.ENV
            e.reset(seed=c["seed"], options=opt)
            src = copy(e)
            src.m, src.d = copy(e.m), copy(e.d)
            sources.append(src)
            path = [opt["start_mm"]]
            while True:
                _, _, fell, timeout, _ = e.step((0, 0))
                path.append(e.truth[-1].tolist())
                if fell or timeout:
                    break
            records.append(
                {"model": m, "spin": spin, "cpu_fall": e.fall_s, "cpu_path": path}
            )
            trace.append([opt["start_mm"]])
    batch = WarpRelease(sources[0], 1, sources[1:])
    while not batch.done.all():
        live = ~batch.done.copy()
        batch.step([(0, 0)] * len(records), [False] * len(records))
        for i in np.flatnonzero(live):
            trace[i].append(batch.worlds[i].truth[-1].tolist())
    for i, r in enumerate(records):
        r["gpu_fall"] = batch.worlds[i].fall_s
        r["gpu_path"] = trace[i]
        for b in ("cpu", "gpu"):
            path = np.array(r[b + "_path"])
            t = np.arange(len(path)) / 30
            pred = np.stack([np.interp(ts, t, v) for v in path.T], axis=1)
            errors = np.linalg.norm(pred - xy, axis=1)
            errors[ts > r[b + "_fall"]] = 120
            r[b + "_rmse_mm"] = float(np.sqrt(np.mean(errors**2)))
    save(out / "fixed-video.json", {"record": rec, "rate_hz": 30, "rows": records})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
